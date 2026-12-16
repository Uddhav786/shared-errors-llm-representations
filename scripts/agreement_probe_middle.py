"""Compare middle-layer answer-agreement predictions with a saved early-layer run.

The early run supplies the exact question-level answers, labels, eligible rows,
cross-validation folds, and baseline predictions. This script only makes new
model forward passes to capture Gemma block 17 and Qwen block 14, then applies
the same classifier and fold-local preprocessing as agreement_probe.py.

Usage:
    python scripts/agreement_probe_middle.py \
        --early-run-dir results/agreement_probe/high_school_biology/20261216T175320+0000
"""

import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement_probe as ap  # noqa: E402
from score_mmlu import format_question, load_subject, pick_device, rotate  # noqa: E402

MIDDLE_LAYERS = {"gemma": 17, "qwen": 14}
EXPECTED_BLOCKS = {"gemma": 34, "qwen": 28}
N_ROTATIONS = 4
N_FOLDS = 5
PCA_COMPONENTS = 50
BOOTSTRAP_SAMPLES = 1000


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_early_run(early_run_dir, questions):
    """Load and validate labels, question order, out-of-fold predictions, and folds."""
    early_run_dir = Path(early_run_dir)
    with (early_run_dir / "metrics.json").open(encoding="utf-8") as file:
        report = json.load(file)
    expected_models = list(ap.MODELS)
    if report["dataset"] != "cais/mmlu" or report["subject"] != ap.SUBJECT:
        raise ValueError("early results do not describe the expected MMLU subject")
    if report["split"] != "test" or report["models"] != expected_models:
        raise ValueError("early results use a different split or model pair")
    if len(questions) != report["n_questions"]:
        raise ValueError("current MMLU test split length differs from the early run")

    question_rows = _read_csv(early_run_dir / "question_predictions.csv")
    if len(question_rows) != len(questions):
        raise ValueError("early question table does not contain every test question")
    final_answers = [np.full(len(questions), ap.UNSTABLE, dtype=np.int64) for _ in ap.MODEL_KEYS]
    labels = np.full(len(questions), ap.UNSTABLE, dtype=np.int64)
    for q, (saved, current) in enumerate(zip(question_rows, questions)):
        if int(saved["question_index"]) != q or saved["question"] != current["question"]:
            raise ValueError(f"question order or text differs at question {q}")
        if int(saved["correct_answer_index"]) != int(current["answer"]):
            raise ValueError(f"ground-truth option differs at question {q}")
        if any(saved[f"choice_{letter}"] != current["choices"][i]
               for i, letter in enumerate("ABCD")):
            raise ValueError(f"answer-choice order differs at question {q}")
        labels[q] = int(saved["agreement_label"])
        for model_index, key in enumerate(ap.MODEL_KEYS):
            value = saved[f"{key}_final_answer_index"]
            if value != "":
                final_answers[model_index][q] = int(value)

    computed_labels = ap.build_agreement_labels(final_answers[0], final_answers[1])
    if not np.array_equal(labels, computed_labels):
        raise ValueError("saved agreement labels do not match the saved semantic answers")
    eligible_indices = np.flatnonzero(labels != ap.UNSTABLE)
    if len(eligible_indices) != report["n_eligible"]:
        raise ValueError("early eligible-question count does not match the labels")

    folds_by_question = np.full(len(questions), -1, dtype=np.int64)
    for row in _read_csv(early_run_dir / "fold_assignments.csv"):
        q = int(row["question_index"])
        if q < 0 or q >= len(questions) or folds_by_question[q] != -1:
            raise ValueError("early fold assignments contain an invalid or duplicate question")
        folds_by_question[q] = int(row["fold"])
        if int(row["label"]) != labels[q]:
            raise ValueError(f"saved fold label differs at question {q}")
    if not np.array_equal(np.flatnonzero(folds_by_question >= 0), eligible_indices):
        raise ValueError("early folds do not cover exactly the eligible questions")
    folds = folds_by_question[eligible_indices]

    prediction_rows = _read_csv(early_run_dir / "classifier_predictions.csv")
    if [int(row["question_index"]) for row in prediction_rows] != eligible_indices.tolist():
        raise ValueError("early classifier predictions are not aligned to eligible questions")
    early_predictions = np.array([int(row["prediction"]) for row in prediction_rows])
    early_scores = np.array([float(row["probability_agreement"]) for row in prediction_rows])
    early_labels = np.array([int(row["label"]) for row in prediction_rows])
    early_folds = np.array([int(row["fold"]) for row in prediction_rows])
    if not np.array_equal(early_labels, labels[eligible_indices]):
        raise ValueError("early classifier predictions contain different labels")
    if not np.array_equal(early_folds, folds):
        raise ValueError("early prediction folds differ from the saved fold assignments")

    evaluation_config = report["evaluation"]
    if evaluation_config["n_folds"] != N_FOLDS:
        raise ValueError("early results do not use the expected number of folds")
    if report["evaluation"]["classifier"]["pca_requested_components"] != PCA_COMPONENTS:
        raise ValueError("early results do not use 50 PCA components")
    if report["evaluation"]["classifier"]["bootstrap_samples"] != BOOTSTRAP_SAMPLES:
        raise ValueError("early results do not use the expected bootstrap count")

    return {
        "report": report,
        "labels": labels,
        "eligible_indices": eligible_indices,
        "folds": folds,
        "early_predictions": early_predictions,
        "early_scores": early_scores,
        "early_labels": early_labels,
    }


@torch.inference_mode()
def extract_middle_states(model_name, model_key, questions, prefix, device):
    """Capture only the requested block's final-prompt-token state for each rotation."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16
    ).to(device).eval()
    n_blocks = len(model.get_decoder().layers)
    if n_blocks != EXPECTED_BLOCKS[model_key]:
        raise ValueError(
            f"{model_name} has {n_blocks} blocks; expected {EXPECTED_BLOCKS[model_key]}"
        )
    layer = MIDDLE_LAYERS[model_key]
    if not 1 <= layer < n_blocks:
        raise ValueError(f"layer {layer} is outside the block range for {model_name}")

    states = None
    print(f"{model_name}: extracting block {layer} for {len(questions)} questions", flush=True)
    start = time.time()
    for q, row in enumerate(questions):
        for rotation in range(N_ROTATIONS):
            prompt = prefix + format_question(
                row["question"], rotate(row["choices"], rotation)
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            output = model(**inputs, output_hidden_states=True)
            if len(output.hidden_states) != n_blocks + 1:
                raise RuntimeError(f"{model_name} returned an unexpected hidden-state count")
            if states is None:
                width = output.hidden_states[layer].shape[-1]
                states = np.empty(
                    (len(questions), N_ROTATIONS, width), dtype=np.float32
                )
            states[q, rotation] = (
                output.hidden_states[layer][0, -1].detach().float().cpu().numpy()
            )
            del output, inputs
        if (q + 1) % 25 == 0 or q + 1 == len(questions):
            print(f"{model_name}: {q + 1}/{len(questions)} questions", flush=True)

    if states is None:
        raise ValueError(f"no questions provided for {model_name}")
    del model, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"{model_name}: finished in {time.time() - start:.0f}s", flush=True)
    return states


def summarize_predictions(labels, predictions, scores, ci95):
    """Metrics, per-class scores, and confusion matrix for OOF predictions."""
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "metrics": ap._metric_values(labels, predictions, scores),
        "ci95": ci95,
        "per_class": {
            "disagreement_0": {
                "precision": float(precision[0]),
                "recall": float(recall[0]),
                "f1": float(f1[0]),
                "support": int(support[0]),
            },
            "agreement_1": {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1": float(f1[1]),
                "support": int(support[1]),
            },
        },
        "confusion_matrix": {
            "labels": ["disagreement_0", "agreement_1"],
            "rows_true_columns_predicted": matrix.tolist(),
        },
    }


def _new_run_directory(out_root):
    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    path = Path(out_root) / ap.SUBJECT / timestamp
    path.mkdir(parents=True, exist_ok=False)
    return path


def run_middle_experiment(early_run_dir, out_root, device=None):
    """Reuse the early run's targets and folds, extract middle states, and compare."""
    questions, prefix = load_subject(ap.SUBJECT)
    early = load_early_run(early_run_dir, questions)
    eligible_indices = early["eligible_indices"]
    eligible_questions = [questions[int(q)] for q in eligible_indices]
    device = device or pick_device()

    middle_rotation_states = []
    for model_key, model_name in zip(ap.MODEL_KEYS, ap.MODELS):
        middle_rotation_states.append(
            extract_middle_states(model_name, model_key, eligible_questions, prefix, device)
        )
    middle_averaged = [
        ap.average_rotation_states(states) for states in middle_rotation_states
    ]
    features = ap.combine_representations(middle_averaged[0], middle_averaged[1])
    labels = early["labels"][eligible_indices]

    early_report = early["report"]
    seed = int(early_report["seed"])
    pca_components = int(
        early_report["evaluation"]["classifier"]["pca_requested_components"]
    )
    bootstrap_samples = int(
        early_report["evaluation"]["classifier"]["bootstrap_samples"]
    )
    evaluation = ap.cross_validated_classifier(
        features, labels, seed=seed, pca_components=pca_components,
        bootstrap_samples=bootstrap_samples
    )
    if not np.array_equal(evaluation["fold"], early["folds"]):
        raise RuntimeError(
            "recreated cross-validation folds differ from the saved early-layer folds"
        )

    early_ci95 = early_report["evaluation"]["classifier"]["ci95"]
    early_summary = summarize_predictions(
        early["early_labels"], early["early_predictions"], early["early_scores"], early_ci95
    )
    saved_early_metrics = early_report["evaluation"]["classifier"]["metrics"]
    for key, value in saved_early_metrics.items():
        if not np.isclose(early_summary["metrics"][key], value, atol=1e-12):
            raise ValueError(f"recomputed early metric {key} differs from metrics.json")
    middle_summary = summarize_predictions(
        labels, evaluation["prediction"], evaluation["probability_agreement"],
        evaluation["report"]["classifier"]["ci95"]
    )

    run_dir = _new_run_directory(out_root)
    np.savez_compressed(
        run_dir / "representations.npz",
        question_index=eligible_indices,
        gemma_hidden_rotations=middle_rotation_states[0],
        qwen_hidden_rotations=middle_rotation_states[1],
        gemma_hidden=middle_averaged[0],
        qwen_hidden=middle_averaged[1],
        combined_representation=features,
        labels=labels,
        fold=evaluation["fold"],
    )

    with (run_dir / "classifier_predictions.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "question_index", "fold", "label", "prediction",
            "probability_agreement", "majority_baseline_prediction",
        ])
        writer.writerows(
            (
                int(q), int(evaluation["fold"][i]), int(labels[i]),
                int(evaluation["prediction"][i]),
                float(evaluation["probability_agreement"][i]),
                int(evaluation["majority_baseline_prediction"][i]),
            )
            for i, q in enumerate(eligible_indices)
        )
    with (run_dir / "fold_assignments.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["question_index", "fold", "label"])
        writer.writerows(
            (int(q), int(evaluation["fold"][i]), int(labels[i]))
            for i, q in enumerate(eligible_indices)
        )
    with (run_dir / "confusion_matrix.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_label", "predicted_disagreement_0", "predicted_agreement_1"])
        matrix = middle_summary["confusion_matrix"]["rows_true_columns_predicted"]
        writer.writerow(["disagreement_0", *matrix[0]])
        writer.writerow(["agreement_1", *matrix[1]])

    excluded = int((early["labels"] == ap.UNSTABLE).sum())
    counts = {
        "n_questions": len(questions),
        "n_eligible": len(eligible_indices),
        "n_excluded_no_majority": excluded,
        "n_disagreement_0": int((labels == 0).sum()),
        "n_agreement_1": int((labels == 1).sum()),
    }
    comparison = {
        "early_run_dir": str(Path(early_run_dir)),
        "early_layers": early_report["layers"],
        "middle_layers": {
            key: {
                "blocks": EXPECTED_BLOCKS[key],
                "layer": MIDDLE_LAYERS[key],
                "width": middle_averaged[i].shape[1],
                "relative_depth": MIDDLE_LAYERS[key] / EXPECTED_BLOCKS[key],
            }
            for i, key in enumerate(ap.MODEL_KEYS)
        },
        "question_ids_labels_and_folds_identical": True,
        "early": early_summary,
        "middle": middle_summary,
    }
    (run_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    with (run_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "early", "early_ci95", "middle", "middle_ci95"])
        for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"):
            writer.writerow([
                metric,
                early_summary["metrics"][metric],
                early_summary["ci95"].get(metric),
                middle_summary["metrics"][metric],
                middle_summary["ci95"].get(metric),
            ])
    report = {
        "dataset": "cais/mmlu",
        "subject": ap.SUBJECT,
        "split": "test",
        "models": list(ap.MODELS),
        "early_run_dir": str(Path(early_run_dir)),
        "layers": comparison["middle_layers"],
        "configuration": {
            "rotations": N_ROTATIONS,
            "stable_rule": "strict majority of at least 3 out of 4",
            "token_position": "final prompt token after 'Answer:'",
            "states_averaged_over_rotations": True,
            "combined_feature_order": ["gemma_hidden", "qwen_hidden"],
            "label_definition": "same semantic answer is 1; different is 0",
            "correctness_used_for_labels": False,
            "scaler": "StandardScaler fit on training fold",
            "pca_components": pca_components,
            "classifier": {
                "class_weight": "balanced",
                "C": 1.0,
                "solver": "liblinear",
                "max_iter": 2000,
            },
            "n_folds": N_FOLDS,
            "seed": seed,
            "bootstrap_samples": bootstrap_samples,
            "fold_local_preprocessing": True,
        },
        "question_counts": counts,
        "evaluation": {
            "n_folds": N_FOLDS,
            "class_distribution": {
                "disagreement_0": counts["n_disagreement_0"],
                "agreement_1": counts["n_agreement_1"],
            },
            "classifier": middle_summary,
            "majority_class_baseline": evaluation["report"]["majority_class_baseline"],
        },
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output": str(run_dir),
        "question_counts": counts,
        "middle_metrics": middle_summary["metrics"],
        "comparison": str(run_dir / "comparison.json"),
    }, indent=2), flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--early-run-dir", type=Path, required=True,
                        help="saved early-layer run with metrics and prediction CSVs")
    parser.add_argument("--out", type=Path,
                        default=Path("results/agreement_probe/middle_layer"))
    parser.add_argument("--device", help="inference device; defaults to CUDA, MPS, or CPU")
    args = parser.parse_args()
    run_middle_experiment(args.early_run_dir, args.out, args.device)


if __name__ == "__main__":
    main()
