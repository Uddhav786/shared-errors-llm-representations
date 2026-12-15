"""Predict whether Gemma 3 4B and Qwen2.5 1.5B choose the same MMLU answer.

Each high-school biology test question is scored under the four cyclic option
rotations used by score_mmlu.py. The model's selected letter is mapped back to
the original option index before voting, so the final answers are independent of
the displayed letters. A strict majority (at least three of four votes) is
required; questions without one are excluded.

For each question, the four early-layer, final-prompt-token states are averaged
per model, then concatenated in Gemma/Qwen order. A stratified five-fold
cross-validation evaluates a class-weighted logistic regression. Scaling and PCA
are fitted separately on each training fold only, and every question is held out
exactly once.

Outputs are written to a new timestamped folder under results/agreement_probe.
Usage:
    python scripts/agreement_probe.py
    python scripts/agreement_probe.py --out results/agreement_probe --seed 23
"""

import argparse
import csv
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stitch_lib as sl  # noqa: E402
from score_mmlu import (LETTERS, UNSTABLE, format_question, letter_token_ids,
                        load_subject, per_question_answers, pick_device,
                        rotate)  # noqa: E402

SUBJECT = "high_school_biology"
MODELS = ("google/gemma-3-4b-pt", "Qwen/Qwen2.5-1.5B")
MODEL_KEYS = ("gemma", "qwen")
N_ROTATIONS = 4
N_FOLDS = 5
PCA_COMPONENTS = 50
BOOTSTRAP_SAMPLES = 1000


def aggregate_predictions(rotation_predictions):
    """Return each question's strict-majority original-option index, or UNSTABLE."""
    predictions = _validate_rotation_predictions(rotation_predictions)

    question = np.repeat(np.arange(len(predictions)), N_ROTATIONS)
    majority, _ = per_question_answers(
        predictions.reshape(-1), question, len(predictions)
    )
    return majority


def _validate_rotation_predictions(rotation_predictions):
    predictions = np.asarray(rotation_predictions, dtype=np.int64)
    if predictions.ndim != 2 or predictions.shape[1] != N_ROTATIONS:
        raise ValueError(f"expected predictions with shape (questions, {N_ROTATIONS})")
    if ((predictions < 0) | (predictions >= len(LETTERS))).any():
        raise ValueError("predictions must be original-option indices in the range 0..3")
    return predictions


def two_two_tie_mask(rotation_predictions):
    """Mark questions split 2-2, distinguishing ties from other no-majority votes."""
    predictions = _validate_rotation_predictions(rotation_predictions)
    if len(predictions) == 0:
        return np.zeros(0, dtype=bool)
    counts = np.stack([np.bincount(row, minlength=len(LETTERS)) for row in predictions])
    return (counts == 2).sum(axis=1) == 2


def build_agreement_labels(gemma_answers, qwen_answers):
    """Label stable answer pairs by semantic option identity, without using correctness."""
    gemma = np.asarray(gemma_answers, dtype=np.int64)
    qwen = np.asarray(qwen_answers, dtype=np.int64)
    if gemma.ndim != 1 or qwen.ndim != 1 or gemma.shape != qwen.shape:
        raise ValueError("aggregated answer arrays must be one-dimensional and aligned")
    stable = (gemma != UNSTABLE) & (qwen != UNSTABLE)
    labels = np.full(len(gemma), UNSTABLE, dtype=np.int64)
    labels[stable] = (gemma[stable] == qwen[stable]).astype(np.int64)
    return labels


def average_rotation_states(states):
    """Average four per-rotation states into one order-robust vector per question."""
    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 3 or states.shape[1] != N_ROTATIONS:
        raise ValueError(f"expected states with shape (questions, {N_ROTATIONS}, width)")
    return states.mean(axis=1, dtype=np.float64).astype(np.float32)


def combine_representations(gemma_states, qwen_states):
    """Concatenate aligned per-question states in Gemma-then-Qwen order."""
    gemma = np.asarray(gemma_states, dtype=np.float32)
    qwen = np.asarray(qwen_states, dtype=np.float32)
    if gemma.ndim != 2 or qwen.ndim != 2 or gemma.shape[0] != qwen.shape[0]:
        raise ValueError("Gemma and Qwen representations must be 2-D and row-aligned")
    if not np.isfinite(gemma).all() or not np.isfinite(qwen).all():
        raise ValueError("hidden-state representations contain non-finite values")
    return np.concatenate((gemma, qwen), axis=1)


def _metric_values(labels, predictions, scores):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
    }


def _bootstrap_intervals(labels, predictions, scores, samples, seed):
    """Stratified question bootstrap intervals for already out-of-fold predictions."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(labels == label) for label in (0, 1)]
    draws = {name: [] for name in
             ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc")}
    for _ in range(samples):
        indices = np.concatenate([
            rng.choice(rows, size=len(rows), replace=True) for rows in by_class
        ])
        values = _metric_values(labels[indices], predictions[indices], scores[indices])
        for name, value in values.items():
            if value is not None:
                draws[name].append(value)
    return {
        name: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
        for name, values in draws.items() if values
    }


def cross_validated_classifier(features, labels, seed=0, pca_components=PCA_COMPONENTS,
                               bootstrap_samples=BOOTSTRAP_SAMPLES):
    """Fit fold-local scaler/PCA/logistic models and return out-of-fold predictions."""
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("features and labels must be row-aligned 2-D/1-D arrays")
    if not np.isfinite(x).all():
        raise ValueError("features contain non-finite values")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("classifier labels must contain only 0 and 1")
    class_counts = np.bincount(y, minlength=2)
    n_splits = min(N_FOLDS, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("stratified cross-validation needs at least two examples per class")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(y), -1, dtype=np.int64)
    predictions = np.full(len(y), -1, dtype=np.int64)
    scores = np.full(len(y), np.nan, dtype=np.float64)
    baseline_predictions = np.full(len(y), -1, dtype=np.int64)
    baseline_scores = np.full(len(y), np.nan, dtype=np.float64)
    components_by_fold = []

    for fold_id, (train, test) in enumerate(splitter.split(x, y)):
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(x[train])
        test_scaled = scaler.transform(x[test])
        n_components = min(int(pca_components), len(train) - 1, train_scaled.shape[1])
        if n_components < 1:
            raise ValueError("PCA needs at least one component and two training examples")
        pca = PCA(n_components=n_components, svd_solver="randomized",
                  random_state=seed + fold_id)
        train_reduced = pca.fit_transform(train_scaled)
        test_reduced = pca.transform(test_scaled)
        classifier = LogisticRegression(class_weight="balanced", max_iter=2000,
                                        random_state=seed, solver="liblinear")
        classifier.fit(train_reduced, y[train])
        predictions[test] = classifier.predict(test_reduced)
        positive_column = int(np.flatnonzero(classifier.classes_ == 1)[0])
        scores[test] = classifier.predict_proba(test_reduced)[:, positive_column]

        majority = int(np.bincount(y[train], minlength=2).argmax())
        baseline_predictions[test] = majority
        baseline_scores[test] = float(majority)
        fold[test] = fold_id
        components_by_fold.append(n_components)

    if (fold < 0).any() or (predictions < 0).any() or not np.isfinite(scores).all():
        raise RuntimeError("cross-validation did not produce one held-out prediction per example")
    model_metrics = _metric_values(y, predictions, scores)
    baseline_metrics = _metric_values(y, baseline_predictions, baseline_scores)
    result = {
        "fold": fold,
        "prediction": predictions,
        "probability_agreement": scores,
        "majority_baseline_prediction": baseline_predictions,
        "majority_baseline_score": baseline_scores,
        "report": {
            "n_examples": int(len(y)),
            "n_folds": n_splits,
            "class_distribution": {"disagreement_0": int(class_counts[0]),
                                   "agreement_1": int(class_counts[1])},
            "pca_components_by_fold": components_by_fold,
            "classifier": {
                "metrics": model_metrics,
                "ci95": _bootstrap_intervals(y, predictions, scores, bootstrap_samples, seed),
                "ci_method": "stratified question bootstrap over out-of-fold predictions",
                "class_weight": "balanced",
                "C": 1.0,
                "solver": "liblinear",
                "max_iter": 2000,
                "scaler": "StandardScaler fitted per training fold",
                "pca_solver": "randomized, fitted per training fold",
                "pca_requested_components": int(pca_components),
                "bootstrap_samples": int(bootstrap_samples),
            },
            "majority_class_baseline": {
                "metrics": baseline_metrics,
                "ci95": _bootstrap_intervals(
                    y, baseline_predictions, baseline_scores, bootstrap_samples, seed + 1
                ),
            },
        },
    }
    return result


@torch.inference_mode()
def score_model(model_name, questions, prefix, device):
    """Score each question's four rotations and retain the early-layer state."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
    decoder = model.get_decoder()
    n_blocks = len(decoder.layers)
    layer = sl.band_layers(n_blocks)["early"]
    letter_ids = letter_token_ids(tokenizer)
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is None:
        raise RuntimeError(f"{model_name} does not expose output embeddings")
    unembedding = (output_embeddings.weight[letter_ids].detach().float().cpu().numpy()
                   .astype(np.float64))

    hidden = None
    predictions = np.empty((len(questions), N_ROTATIONS), dtype=np.int64)
    print(f"{model_name}: {n_blocks} blocks; early layer {layer}; scoring "
          f"{len(questions)} questions on {device}", flush=True)
    start = time.time()
    for q, row in enumerate(questions):
        for rotation in range(N_ROTATIONS):
            prompt = prefix + format_question(
                row["question"], rotate(row["choices"], rotation)
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            output = model(**inputs, output_hidden_states=True)
            if len(output.hidden_states) != n_blocks + 1:
                raise RuntimeError(
                    f"{model_name} returned {len(output.hidden_states)} states for {n_blocks} blocks"
                )
            early_state = (output.hidden_states[layer][0, -1].detach().float()
                           .cpu().numpy())
            if hidden is None:
                hidden = np.empty(
                    (len(questions), N_ROTATIONS, len(early_state)), dtype=np.float32
                )
            hidden[q, rotation] = early_state

            final_state = (output.hidden_states[-1][0, -1].detach().float()
                           .cpu().numpy().astype(np.float64))
            letter_logits = final_state @ unembedding.T
            selected_letter = int(np.argmax(letter_logits))
            predictions[q, rotation] = (selected_letter + rotation) % len(LETTERS)
            del output, inputs
        if (q + 1) % 25 == 0 or q + 1 == len(questions):
            print(f"{model_name}: {q + 1}/{len(questions)} questions", flush=True)

    if hidden is None:
        raise ValueError("MMLU test split is empty")
    del model, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"{model_name}: finished in {time.time() - start:.0f}s", flush=True)
    return hidden, predictions, {"blocks": n_blocks, "layer": layer, "width": hidden.shape[2]}


def _new_run_directory(root):
    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    path = root / SUBJECT / timestamp
    path.mkdir(parents=True, exist_ok=False)
    return path


def _write_question_metadata(path, questions, rotation_predictions, final_answers, labels):
    tie_masks = [two_two_tie_mask(predictions) for predictions in rotation_predictions]
    header = ["question_index", "question", "correct_answer_index",
              "correct_answer_text", *[f"choice_{letter}" for letter in LETTERS]]
    for key in MODEL_KEYS:
        header += [f"{key}_rotation_{r}_answer_index" for r in range(N_ROTATIONS)]
        header += [f"{key}_rotation_{r}_answer_text" for r in range(N_ROTATIONS)]
        header += [f"{key}_final_answer_index", f"{key}_final_answer_text",
                   f"{key}_has_strict_majority", f"{key}_is_2_2_tie"]
    header += ["agreement_label", "excluded_reason"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        for q, question in enumerate(questions):
            choices = question["choices"]
            row = {
                "question_index": q,
                "question": question["question"],
                "correct_answer_index": int(question["answer"]),
                "correct_answer_text": choices[int(question["answer"])],
                **{f"choice_{letter}": choices[i] for i, letter in enumerate(LETTERS)},
                "agreement_label": int(labels[q]),
            }
            no_majority = []
            for model_index, key in enumerate(MODEL_KEYS):
                for rotation in range(N_ROTATIONS):
                    choice_index = int(rotation_predictions[model_index][q, rotation])
                    row[f"{key}_rotation_{rotation}_answer_index"] = choice_index
                    row[f"{key}_rotation_{rotation}_answer_text"] = choices[choice_index]
                final = int(final_answers[model_index][q])
                row[f"{key}_final_answer_index"] = "" if final == UNSTABLE else final
                row[f"{key}_final_answer_text"] = "" if final == UNSTABLE else choices[final]
                row[f"{key}_has_strict_majority"] = int(final != UNSTABLE)
                row[f"{key}_is_2_2_tie"] = int(tie_masks[model_index][q])
                if final == UNSTABLE:
                    no_majority.append(key)
            row["excluded_reason"] = (
                "no_strict_majority:" + ",".join(no_majority) if no_majority else ""
            )
            writer.writerow(row)


def run_experiment(out_root, seed=0, device=None, pca_components=PCA_COMPONENTS,
                   bootstrap_samples=BOOTSTRAP_SAMPLES):
    """Run inference, construct question-level features, cross-validate, and save outputs."""
    questions, prefix = load_subject(SUBJECT)
    if len(questions) == 0:
        raise ValueError(f"MMLU subject {SUBJECT!r} has no test questions")
    device = device or pick_device()
    run_dir = _new_run_directory(Path(out_root))

    model_states, rotation_predictions, layer_info = [], [], []
    for model_name in MODELS:
        states, predictions, info = score_model(model_name, questions, prefix, device)
        model_states.append(states)
        rotation_predictions.append(predictions)
        layer_info.append(info)

    final_answers = [aggregate_predictions(predictions) for predictions in rotation_predictions]
    labels = build_agreement_labels(final_answers[0], final_answers[1])
    averaged_states = [average_rotation_states(states) for states in model_states]
    combined = combine_representations(averaged_states[0], averaged_states[1])
    eligible = labels != UNSTABLE
    if not eligible.any():
        raise ValueError("no questions have stable majority answers from both models")
    evaluation = cross_validated_classifier(
        combined[eligible], labels[eligible], seed=seed,
        pca_components=pca_components, bootstrap_samples=bootstrap_samples
    )

    _write_question_metadata(
        run_dir / "question_predictions.csv", questions, rotation_predictions,
        final_answers, labels
    )

    np.savez_compressed(
        run_dir / "representations.npz",
        question_index=np.arange(len(questions), dtype=np.int64),
        gemma_hidden_rotations=model_states[0],
        qwen_hidden_rotations=model_states[1],
        gemma_hidden=averaged_states[0],
        qwen_hidden=averaged_states[1],
        combined_representation=combined,
        gemma_rotation_predictions=rotation_predictions[0],
        qwen_rotation_predictions=rotation_predictions[1],
        gemma_final_prediction=final_answers[0],
        qwen_final_prediction=final_answers[1],
        labels=labels,
        eligible=eligible,
    )

    eligible_indices = np.flatnonzero(eligible)
    fold = evaluation["fold"]
    with (run_dir / "fold_assignments.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["question_index", "fold", "label"])
        writer.writerows(
            (int(question_index), int(fold[i]), int(labels[question_index]))
            for i, question_index in enumerate(eligible_indices)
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
                int(question_index), int(fold[i]), int(labels[question_index]),
                int(evaluation["prediction"][i]),
                float(evaluation["probability_agreement"][i]),
                int(evaluation["majority_baseline_prediction"][i]),
            )
            for i, question_index in enumerate(eligible_indices)
        )

    model_no_majority = {
        key: int((answers_for_model == UNSTABLE).sum())
        for key, answers_for_model in zip(MODEL_KEYS, final_answers)
    }
    model_ties = {
        key: two_two_tie_mask(predictions)
        for key, predictions in zip(MODEL_KEYS, rotation_predictions)
    }
    questions_with_ties = model_ties[MODEL_KEYS[0]] | model_ties[MODEL_KEYS[1]]
    report = {
        "dataset": "cais/mmlu",
        "subject": SUBJECT,
        "split": "test",
        "n_questions": len(questions),
        "models": list(MODELS),
        "layers": {
            key: {**info, "relative_depth": info["layer"] / info["blocks"]}
            for key, info in zip(MODEL_KEYS, layer_info)
        },
        "answer_voting": {
            "rotations": N_ROTATIONS,
            "mapping": "original option index = predicted letter index + rotation modulo 4",
            "stable_rule": "strict majority of at least 3 out of 4",
            "no_majority_note": "includes 2-2 ties and 2-1-1 votes",
        },
        "representation": {
            "token_position": "final prompt token after 'Answer:'",
            "per_question_state": "mean of the four rotation-specific early-layer states",
            "combined_order": ["gemma_hidden", "qwen_hidden"],
            "feature_dimensions": int(combined.shape[1]),
            "answer_outputs_are_features": False,
        },
        "labels": {
            "0": "different original semantic answer choices",
            "1": "same original semantic answer choice",
            "correctness_used": False,
        },
        "n_excluded_no_majority": int((~eligible).sum()),
        "no_majority_by_model": model_no_majority,
        "n_excluded_due_to_2_2_ties": int(questions_with_ties.sum()),
        "two_two_tie_questions_by_model": {
            key: int(ties.sum()) for key, ties in model_ties.items()
        },
        "n_eligible": int(eligible.sum()),
        "seed": seed,
        "evaluation": evaluation["report"],
    }
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(run_dir),
        "questions": len(questions),
        "eligible": int(eligible.sum()),
        "excluded_no_majority": int((~eligible).sum()),
        "class_distribution": evaluation["report"]["class_distribution"],
        "classifier": evaluation["report"]["classifier"]["metrics"],
        "majority_class_baseline": evaluation["report"]["majority_class_baseline"]["metrics"],
    }, indent=2), flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results/agreement_probe"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", help="inference device; defaults to CUDA, MPS, or CPU")
    parser.add_argument("--pca-components", type=int, default=PCA_COMPONENTS)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    args = parser.parse_args()
    if args.pca_components < 1:
        parser.error("--pca-components must be positive")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    run_experiment(args.out, args.seed, args.device, args.pca_components,
                   args.bootstrap_samples)


if __name__ == "__main__":
    main()
