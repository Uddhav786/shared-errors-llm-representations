"""Compare early- and middle-layer agreement probes across all MMLU subjects.

Answer rotations and final semantic predictions are reused from
results/mmlu/answers.csv. Per-subject hidden states are reused from score_mmlu.py
outputs when present; otherwise only the requested layer states are extracted.

Usage:
    python scripts/agreement_probe_full_mmlu.py
"""

import argparse
import csv
import gc
import json
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement_probe as ap  # noqa: E402
from score_mmlu import (LETTERS, UNSTABLE, format_question, load_subject,
                        mmlu_subjects, pick_device, result_path, rotate)  # noqa: E402

MODEL_SHORT_NAMES = tuple(name.split("/")[-1] for name in ap.MODELS)
EXPECTED_BLOCKS = {"gemma": 34, "qwen": 28}
LAYERS = {
    "early": {"gemma": 6, "qwen": 5},
    "middle": {"gemma": 17, "qwen": 14},
}
N_ROTATIONS = 4
N_FOLDS = 5
PCA_COMPONENTS = 50
BOOTSTRAP_SAMPLES = 1000


def _validate_layer_config():
    for model_key, n_blocks in EXPECTED_BLOCKS.items():
        mapped = ap.sl.band_layers(n_blocks)
        if LAYERS["early"][model_key] != mapped["early"]:
            raise RuntimeError(f"configured {model_key} early layer disagrees with band mapping")
        if LAYERS["middle"][model_key] != mapped["middle"]:
            raise RuntimeError(f"configured {model_key} middle layer disagrees with band mapping")


def _new_run_directory(root):
    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    path = Path(root) / timestamp
    path.mkdir(parents=True, exist_ok=False)
    return path


def _read_answer_table(path):
    rows_by_subject = {}
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        required = {"subject", "question_index", "question", "correct_answer"}
        required.update(f"option_{letter}" for letter in LETTERS)
        required.update(
            f"{model}_shift{rotation}"
            for model in MODEL_SHORT_NAMES
            for rotation in range(N_ROTATIONS)
        )
        missing = sorted(required.difference(reader.fieldnames))
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        for row in reader:
            rows_by_subject.setdefault(row["subject"], []).append(row)
    return rows_by_subject


def _answer_index(value, subject, question_index, column):
    try:
        return LETTERS.index(value)
    except ValueError as exc:
        raise ValueError(
            f"{subject} question {question_index}: invalid answer {value!r} in {column}"
        ) from exc


def prepare_subject(subject, answer_rows):
    """Load one test/dev split and validate its cached semantic predictions."""
    test, prefix = load_subject(subject)
    if len(answer_rows) != len(test):
        raise ValueError(
            f"answer table has {len(answer_rows)} rows; current test split has {len(test)}"
        )

    rotation_predictions = [
        np.empty((len(test), N_ROTATIONS), dtype=np.int64)
        for _ in ap.MODEL_KEYS
    ]
    question_metadata = []
    for q, (saved, current) in enumerate(zip(answer_rows, test)):
        if int(saved["question_index"]) != q:
            raise ValueError(f"question index is not sequential at row {q}")
        if saved["question"] != current["question"]:
            raise ValueError(f"question text differs at row {q}")
        if saved["correct_answer"] != LETTERS[int(current["answer"])]:
            raise ValueError(f"correct answer differs at row {q}")
        choices = list(current["choices"])
        if any(saved[f"option_{letter}"] != choices[i]
               for i, letter in enumerate(LETTERS)):
            raise ValueError(f"choice order differs at row {q}")

        for model_index, model_short_name in enumerate(MODEL_SHORT_NAMES):
            for rotation in range(N_ROTATIONS):
                column = f"{model_short_name}_shift{rotation}"
                rotation_predictions[model_index][q, rotation] = _answer_index(
                    saved[column], subject, q, column
                )

        question_metadata.append({
            "question_index": q,
            "question": current["question"],
            "answer": int(current["answer"]),
            "choices": choices,
        })

    final_answers = [
        ap.aggregate_predictions(predictions) for predictions in rotation_predictions
    ]
    labels = ap.build_agreement_labels(final_answers[0], final_answers[1])
    for model_index, model_short_name in enumerate(MODEL_SHORT_NAMES):
        saved_majority = answer_rows[0].get(f"{model_short_name}_majority")
        if saved_majority is not None:
            computed = final_answers[model_index]
            for q, value in enumerate(computed):
                expected = "" if value == UNSTABLE else LETTERS[int(value)]
                if answer_rows[q][f"{model_short_name}_majority"] != expected:
                    raise ValueError(
                        f"{subject} question {q}: cached majority differs for "
                        f"{model_short_name}"
                    )

    return {
        "subject": subject,
        "test": test,
        "prefix": prefix,
        "rotation_predictions": rotation_predictions,
        "final_answers": final_answers,
        "labels": labels,
        "question_metadata": question_metadata,
        "eligible_indices": np.flatnonzero(labels != UNSTABLE),
        "states": {},
        "state_sources": {},
        "errors": {},
    }


def _load_cached_states(mmlu_root, subject_record, model_key, model_name):
    """Read selected layers from a score_mmlu.py cache, if it is valid."""
    subject = subject_record["subject"]
    path = result_path(Path(mmlu_root), subject, model_name)
    if not path.is_file():
        return None, f"cache not found: {path}"

    test = subject_record["test"]
    n_questions = len(test)
    eligible = subject_record["eligible_indices"]
    try:
        with np.load(path) as saved:
            required = {"hidden", "question", "rotation", "answer"}
            missing = required.difference(saved.files)
            if missing:
                raise ValueError(f"cache is missing arrays: {sorted(missing)}")
            hidden = saved["hidden"]
            if hidden.ndim != 3 or hidden.shape[0] != n_questions * N_ROTATIONS:
                raise ValueError(f"unexpected hidden-state shape {hidden.shape}")
            if hidden.shape[1] != EXPECTED_BLOCKS[model_key] + 1:
                raise ValueError(
                    f"cache has {hidden.shape[1] - 1} blocks; expected "
                    f"{EXPECTED_BLOCKS[model_key]}"
                )
            expected_questions = np.repeat(np.arange(n_questions), N_ROTATIONS)
            expected_rotations = np.tile(np.arange(N_ROTATIONS), n_questions)
            if not np.array_equal(saved["question"], expected_questions):
                raise ValueError("cached question rows are not in question/rotation order")
            if not np.array_equal(saved["rotation"], expected_rotations):
                raise ValueError("cached rotations are not in question/rotation order")
            expected_answers = np.asarray(test["answer"], dtype=np.int64)
            if not np.array_equal(saved["answer"], expected_answers):
                raise ValueError("cached ground-truth answers differ from the test split")
            grouped = hidden.reshape(
                n_questions, N_ROTATIONS, hidden.shape[1], hidden.shape[2]
            )
            selected = {
                band: np.asarray(
                    grouped[eligible, :, LAYERS[band][model_key], :],
                    dtype=np.float32,
                ).copy()
                for band in LAYERS
            }
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        return None, f"invalid cache {path}: {type(exc).__name__}: {exc}"
    return selected, f"reused {path}"


def _load_model(model_name, model_key, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16
    ).to(device).eval()
    n_blocks = len(model.get_decoder().layers)
    if n_blocks != EXPECTED_BLOCKS[model_key]:
        raise ValueError(
            f"{model_name} has {n_blocks} blocks; expected {EXPECTED_BLOCKS[model_key]}"
        )
    return tokenizer, model


@torch.inference_mode()
def extract_subject_states(model, tokenizer, model_key, subject_record, device):
    """Extract early and middle final-prompt-token states in one pass per rotation."""
    indices = subject_record["eligible_indices"]
    if len(indices) == 0:
        return {
            band: np.empty((0, N_ROTATIONS, 0), dtype=np.float32)
            for band in LAYERS
        }

    result = {}
    for band in LAYERS:
        result[band] = None
    subject = subject_record["subject"]
    test = subject_record["test"]
    prefix = subject_record["prefix"]
    start = time.time()
    for position, q in enumerate(indices):
        row = test[int(q)]
        for rotation in range(N_ROTATIONS):
            prompt = prefix + format_question(
                row["question"], rotate(row["choices"], rotation)
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            output = model(**inputs, output_hidden_states=True)
            if len(output.hidden_states) != EXPECTED_BLOCKS[model_key] + 1:
                raise RuntimeError(
                    f"{model_key} returned an unexpected hidden-state count"
                )
            for band, layers in LAYERS.items():
                layer = layers[model_key]
                state = output.hidden_states[layer][0, -1].detach().float().cpu().numpy()
                if result[band] is None:
                    result[band] = np.empty(
                        (len(indices), N_ROTATIONS, state.shape[0]), dtype=np.float32
                    )
                result[band][position, rotation] = state
            del output, inputs
        if (position + 1) % 100 == 0 or position + 1 == len(indices):
            print(
                f"{subject}/{model_key}: {position + 1}/{len(indices)} stable questions",
                flush=True,
            )
    if device == "cuda":
        torch.cuda.empty_cache()
    print(
        f"{subject}/{model_key}: extracted both layer bands in "
        f"{time.time() - start:.0f}s",
        flush=True,
    )
    return result


def _prediction_summary(labels, predictions, scores, ci95):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    return {
        "metrics": ap._metric_values(labels, predictions, scores),
        "ci95": ci95,
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(("disagreement_0", "agreement_1"))
        },
        "confusion_matrix": {
            "labels": ["disagreement_0", "agreement_1"],
            "rows_true_columns_predicted": confusion_matrix(
                labels, predictions, labels=[0, 1]
            ).tolist(),
        },
    }


def _subject_metrics(labels, predictions, scores):
    if len(labels) == 0:
        return None
    if len(np.unique(labels)) < 2:
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="binary", zero_division=0
        )
        metrics = {
            "accuracy": float(accuracy_score(labels, predictions)),
            "balanced_accuracy": None,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": None,
        }
    else:
        metrics = ap._metric_values(labels, predictions, scores)
    return {
        "n_questions": int(len(labels)),
        "class_distribution": {
            "disagreement_0": int((labels == 0).sum()),
            "agreement_1": int((labels == 1).sum()),
        },
        "metrics": metrics,
        "note": (
            "balanced accuracy and ROC-AUC require both classes"
            if len(np.unique(labels)) < 2 else None
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
    }


def _write_subject_status(path, subjects, records, failures):
    fields = [
        "subject", "status", "n_test_questions", "n_answer_rows", "n_eligible",
        "n_excluded_no_majority", "gemma_state_source", "qwen_state_source", "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for subject in subjects:
            record = records.get(subject)
            if record is None:
                row = {
                    "subject": subject,
                    "status": "failed",
                    "n_answer_rows": failures.get(subject, {}).get("n_answer_rows", ""),
                    "error": failures.get(subject, {}).get("message", "subject was not prepared"),
                }
            else:
                row = {
                    "subject": subject,
                    "status": record["status"],
                    "n_test_questions": len(record["test"]),
                    "n_answer_rows": record["n_answer_rows"],
                    "n_eligible": len(record["eligible_indices"]),
                    "n_excluded_no_majority": int(
                        (record["labels"] == UNSTABLE).sum()
                    ),
                    "gemma_state_source": record["state_sources"].get("gemma", ""),
                    "qwen_state_source": record["state_sources"].get("qwen", ""),
                    "error": "; ".join(record["errors"].values()),
                }
            writer.writerow(row)


def _write_question_predictions(path, subjects, records):
    fields = [
        "subject", "question_index", "question", "correct_answer_index",
        "choice_A", "choice_B", "choice_C", "choice_D",
    ]
    for key in ap.MODEL_KEYS:
        fields.extend(f"{key}_rotation_{r}_answer_index" for r in range(N_ROTATIONS))
        fields.extend([f"{key}_final_answer_index", f"{key}_has_strict_majority"])
    fields.extend(["agreement_label", "excluded_reason"])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for subject in subjects:
            record = records.get(subject)
            if record is None:
                continue
            for q, metadata in enumerate(record["question_metadata"]):
                row = {
                    "subject": subject,
                    "question_index": q,
                    "question": metadata["question"],
                    "correct_answer_index": metadata["answer"],
                    **{
                        f"choice_{letter}": metadata["choices"][i]
                        for i, letter in enumerate(LETTERS)
                    },
                    "agreement_label": int(record["labels"][q]),
                }
                excluded_models = []
                for model_index, key in enumerate(ap.MODEL_KEYS):
                    for rotation in range(N_ROTATIONS):
                        row[f"{key}_rotation_{rotation}_answer_index"] = int(
                            record["rotation_predictions"][model_index][q, rotation]
                        )
                    final = int(record["final_answers"][model_index][q])
                    row[f"{key}_final_answer_index"] = (
                        "" if final == UNSTABLE else final
                    )
                    row[f"{key}_has_strict_majority"] = int(final != UNSTABLE)
                    if final == UNSTABLE:
                        excluded_models.append(key)
                row["excluded_reason"] = (
                    "no_strict_majority:" + ",".join(excluded_models)
                    if excluded_models else ""
                )
                writer.writerow(row)


def _write_classifier_outputs(run_dir, band, subjects, keys, labels, evaluation):
    prediction_path = run_dir / f"classifier_predictions_{band}.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "subject", "question_index", "fold", "label", "prediction",
            "probability_agreement", "majority_baseline_prediction",
        ])
        for i, (subject, question_index) in enumerate(keys):
            writer.writerow([
                subject, question_index, int(evaluation["fold"][i]), int(labels[i]),
                int(evaluation["prediction"][i]),
                float(evaluation["probability_agreement"][i]),
                int(evaluation["majority_baseline_prediction"][i]),
            ])

    matrix = evaluation["report"]["classifier"]["confusion_matrix"] if (
        "confusion_matrix" in evaluation["report"]["classifier"]
    ) else confusion_matrix(labels, evaluation["prediction"], labels=[0, 1]).tolist()
    with (run_dir / f"confusion_matrix_{band}.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_label", "predicted_disagreement_0", "predicted_agreement_1"])
        writer.writerow(["disagreement_0", *matrix[0]])
        writer.writerow(["agreement_1", *matrix[1]])

    per_subject = {}
    key_array = np.asarray(keys, dtype=object)
    for subject in subjects:
        positions = np.flatnonzero(key_array[:, 0] == subject)
        if len(positions) == 0:
            continue
        per_subject[subject] = _subject_metrics(
            labels[positions],
            evaluation["prediction"][positions],
            evaluation["probability_agreement"][positions],
        )
    return per_subject


def run_experiment(answers_path, mmlu_root, out_root, subjects=None,
                   seed=0, device=None):
    """Run pooled question-level CV for both layer bands across the selected subjects."""
    _validate_layer_config()
    subjects = sorted(subjects if subjects is not None else mmlu_subjects())
    if not subjects:
        raise ValueError("no MMLU subjects were selected")
    run_dir = _new_run_directory(out_root)
    answer_rows = _read_answer_table(answers_path)
    records = {}
    failures = {}

    for subject in subjects:
        rows = answer_rows.get(subject, [])
        try:
            record = prepare_subject(subject, rows)
            record["n_answer_rows"] = len(rows)
            record["status"] = "prepared"
            records[subject] = record
            print(
                f"{subject}: loaded {len(record['test'])} test questions, "
                f"{len(record['eligible_indices'])} stable",
                flush=True,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures[subject] = {
                "phase": "load_predictions",
                "message": message,
                "n_answer_rows": len(rows),
            }
            print(f"ERROR {subject} while loading predictions: {message}", flush=True)

    device = device or pick_device()
    for model_key, model_name in zip(ap.MODEL_KEYS, ap.MODELS):
        runner = None
        load_attempted = False
        load_error = None
        for subject in subjects:
            record = records.get(subject)
            if record is None or len(record["eligible_indices"]) == 0:
                continue
            selected, source = _load_cached_states(
                mmlu_root, record, model_key, model_name
            )
            if selected is None:
                if not load_attempted:
                    load_attempted = True
                    try:
                        runner = _load_model(model_name, model_key, device)
                    except Exception as exc:
                        load_error = f"{type(exc).__name__}: {exc}"
                if runner is None:
                    message = load_error or "model could not be loaded"
                    record["errors"][model_key] = (
                        f"activation extraction unavailable ({source}); {message}"
                    )
                    failures[subject] = {
                        "phase": f"{model_key}_activations",
                        "message": record["errors"][model_key],
                    }
                    print(
                        f"ERROR {subject}/{model_key}: {record['errors'][model_key]}",
                        flush=True,
                    )
                    continue
                try:
                    selected = extract_subject_states(
                        runner[1], runner[0], model_key, record, device
                    )
                    source = f"extracted {model_name}; cache issue: {source}"
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    record["errors"][model_key] = message
                    failures[subject] = {
                        "phase": f"{model_key}_activations",
                        "message": message,
                        "traceback": traceback.format_exc(),
                    }
                    print(f"ERROR {subject}/{model_key}: {message}", flush=True)
                    continue
            record["states"][model_key] = selected
            record["state_sources"][model_key] = source

        if runner is not None:
            del runner
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    for subject, record in records.items():
        if len(record["eligible_indices"]) == 0:
            record["status"] = "no_eligible_questions"
            continue
        if any(key not in record["states"] for key in ap.MODEL_KEYS):
            record["status"] = "failed_activations"
            continue
        try:
            gemma = record["states"]["gemma"]
            qwen = record["states"]["qwen"]
            representation_values = {
                "question_index": record["eligible_indices"],
                "labels": record["labels"][record["eligible_indices"]],
            }
            record["features"] = {}
            for band in LAYERS:
                gemma_rotations = gemma[band]
                qwen_rotations = qwen[band]
                gemma_mean = ap.average_rotation_states(gemma_rotations)
                qwen_mean = ap.average_rotation_states(qwen_rotations)
                combined = ap.combine_representations(gemma_mean, qwen_mean)
                record["features"][band] = combined
                representation_values.update({
                    f"gemma_{band}_hidden_rotations": gemma_rotations,
                    f"qwen_{band}_hidden_rotations": qwen_rotations,
                    f"gemma_{band}_hidden": gemma_mean,
                    f"qwen_{band}_hidden": qwen_mean,
                    f"combined_representation_{band}": combined,
                })
            np.savez_compressed(
                run_dir / f"representations_{subject}.npz", **representation_values
            )
            record["status"] = "success"
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            record["status"] = "failed_representations"
            record["errors"]["representations"] = message
            failures[subject] = {
                "phase": "representations",
                "message": message,
                "traceback": traceback.format_exc(),
            }
            print(f"ERROR {subject} while combining representations: {message}", flush=True)

    _write_subject_status(run_dir / "subject_status.csv", subjects, records, failures)
    _write_question_predictions(run_dir / "question_predictions.csv", subjects, records)
    (run_dir / "failures.json").write_text(
        json.dumps(failures, indent=2) + "\n", encoding="utf-8"
    )

    included_subjects = [
        subject for subject in subjects
        if subject in records and records[subject]["status"] == "success"
    ]
    keys = [
        (subject, int(q))
        for subject in included_subjects
        for q in records[subject]["eligible_indices"]
    ]
    labels = np.concatenate([
        records[subject]["labels"][records[subject]["eligible_indices"]]
        for subject in included_subjects
    ]) if included_subjects else np.empty(0, dtype=np.int64)
    if len(labels) == 0:
        raise RuntimeError(
            f"no subjects produced usable representations; see {run_dir / 'failures.json'}"
        )
    if int(np.bincount(labels, minlength=2).min()) < N_FOLDS:
        message = (
            f"pooled classes have fewer than {N_FOLDS} examples in at least one class; "
            "the required stratified five-fold evaluation cannot be run"
        )
        (run_dir / "evaluation_error.json").write_text(
            json.dumps({"error": message}, indent=2) + "\n", encoding="utf-8"
        )
        raise RuntimeError(f"{message}; partial results are in {run_dir}")

    evaluations = {}
    for band in LAYERS:
        features = np.concatenate(
            [records[subject]["features"][band] for subject in included_subjects], axis=0
        )
        if features.shape[0] != len(labels):
            raise RuntimeError(f"{band} features are not aligned with labels")
        evaluations[band] = ap.cross_validated_classifier(
            features, labels, seed=seed, pca_components=PCA_COMPONENTS,
            bootstrap_samples=BOOTSTRAP_SAMPLES,
        )
        if evaluations[band]["report"]["n_folds"] != N_FOLDS:
            raise RuntimeError(
                f"{band} evaluation used {evaluations[band]['report']['n_folds']} folds; "
                f"expected {N_FOLDS}"
            )
        np.savez_compressed(
            run_dir / f"features_{band}.npz",
            subject=np.asarray([subject for subject, _ in keys]),
            question_index=np.asarray([question_index for _, question_index in keys]),
            features=features,
            labels=labels,
            fold=evaluations[band]["fold"],
        )

    if not np.array_equal(evaluations["early"]["fold"], evaluations["middle"]["fold"]):
        raise RuntimeError("early and middle cross-validation folds differ")

    with (run_dir / "fold_assignments.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["subject", "question_index", "fold", "label"])
        writer.writerows(
            (subject, question_index, int(evaluations["early"]["fold"][i]), int(labels[i]))
            for i, (subject, question_index) in enumerate(keys)
        )

    per_subject_results = {}
    layer_reports = {}
    for band in LAYERS:
        evaluation = evaluations[band]
        summary = _prediction_summary(
            labels,
            evaluation["prediction"],
            evaluation["probability_agreement"],
            evaluation["report"]["classifier"]["ci95"],
        )
        per_subject = _write_classifier_outputs(
            run_dir, band, included_subjects, keys, labels, evaluation
        )
        per_subject_results[band] = per_subject
        layer_reports[band] = {
            "layers": {
                key: {
                    "blocks": EXPECTED_BLOCKS[key],
                    "layer": LAYERS[band][key],
                    "relative_depth": LAYERS[band][key] / EXPECTED_BLOCKS[key],
                }
                for key in ap.MODEL_KEYS
            },
            "overall": {
                "n_questions": int(len(labels)),
                "n_subjects": len(included_subjects),
                "class_distribution": evaluation["report"]["class_distribution"],
                "classifier": summary,
                "majority_class_baseline": evaluation["report"]["majority_class_baseline"],
            },
            "by_subject": per_subject,
        }
        report = {
            "dataset": "cais/mmlu",
            "split": "test",
            "subjects_requested": subjects,
            "subjects_used": included_subjects,
            "models": list(ap.MODELS),
            "layers": layer_reports[band]["layers"],
            "configuration": {
                "rotations": N_ROTATIONS,
                "answer_source": str(answers_path),
                "strict_majority": "at least 3 of 4 original semantic answers",
                "token_position": "final prompt token after 'Answer:'",
                "state_aggregation": "mean over four rotations per question",
                "combined_feature_order": ["gemma_hidden", "qwen_hidden"],
                "label_definition": "same semantic answer is 1; different is 0",
                "correctness_used_for_labels": False,
                "scaler": "StandardScaler fit within each training fold",
                "pca_components": PCA_COMPONENTS,
                "classifier": {
                    "class_weight": "balanced",
                    "C": 1.0,
                    "solver": "liblinear",
                    "max_iter": 2000,
                },
                "cross_validation": {
                    "method": "StratifiedKFold",
                    "n_folds": evaluation["report"]["n_folds"],
                    "seed": seed,
                    "unit": "one aggregated example per question",
                    "fold_local_preprocessing": True,
                },
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
            },
            "question_counts": {
                "n_subjects_requested": len(subjects),
                "n_subjects_with_valid_predictions": len(records),
                "n_subjects_used": len(included_subjects),
                "n_test_questions_loaded": sum(
                    len(record["test"]) for record in records.values()
                ),
                "n_answer_rows_in_requested_subjects": sum(
                    len(answer_rows.get(subject, [])) for subject in subjects
                ),
                "n_eligible_in_loaded_subjects": int(sum(
                    len(record["eligible_indices"]) for record in records.values()
                )),
                "n_excluded_no_majority_in_loaded_subjects": int(sum(
                    (record["labels"] == UNSTABLE).sum()
                    for record in records.values()
                )),
                "n_eligible_evaluated": int(len(labels)),
                "n_agreement_1": int((labels == 1).sum()),
                "n_disagreement_0": int((labels == 0).sum()),
                "n_subject_failures": len(failures),
            },
            "subject_status_file": "subject_status.csv",
            "failures_file": "failures.json",
            "evaluation": evaluation["report"],
            "pooled_summary": summary,
            "per_subject": per_subject,
        }
        (run_dir / f"metrics_{band}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    early_summary = layer_reports["early"]["overall"]["classifier"]
    middle_summary = layer_reports["middle"]["overall"]["classifier"]
    comparison = {
        "dataset": "cais/mmlu",
        "split": "test",
        "subjects_requested": subjects,
        "subjects_used": included_subjects,
        "question_level_folds_identical": True,
        "layers": {band: layer_reports[band]["layers"] for band in LAYERS},
        "question_counts": layer_reports["early"]["overall"]["n_questions"],
        "class_distribution": layer_reports["early"]["overall"]["class_distribution"],
        "overall": {
            "early": early_summary,
            "middle": middle_summary,
        },
        "by_subject": {
            subject: {
                "n_questions": int(
                    per_subject_results["early"][subject]["n_questions"]
                ),
                "class_distribution": per_subject_results["early"][subject][
                    "class_distribution"
                ],
                "early": per_subject_results["early"][subject]["metrics"],
                "middle": per_subject_results["middle"][subject]["metrics"],
            }
            for subject in included_subjects
        },
        "configuration": {
            "n_folds": N_FOLDS,
            "seed": seed,
            "pca_components": PCA_COMPONENTS,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_method": "stratified question bootstrap over pooled OOF predictions",
        },
    }
    (run_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    with (run_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "scope", "subject", "metric", "early", "early_ci95", "middle", "middle_ci95",
        ])
        for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"):
            writer.writerow([
                "pooled", "",
                metric,
                early_summary["metrics"][metric],
                early_summary["ci95"].get(metric),
                middle_summary["metrics"][metric],
                middle_summary["ci95"].get(metric),
            ])
        for subject in included_subjects:
            early = per_subject_results["early"][subject]
            middle = per_subject_results["middle"][subject]
            for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"):
                writer.writerow([
                    "subject", subject, metric,
                    early["metrics"][metric], "",
                    middle["metrics"][metric], "",
                ])

    result = {
        "output": str(run_dir),
        "n_subjects_requested": len(subjects),
        "n_subjects_used": len(included_subjects),
        "n_subject_failures": len(failures),
        "n_questions_evaluated": int(len(labels)),
        "class_distribution": {
            "disagreement_0": int((labels == 0).sum()),
            "agreement_1": int((labels == 1).sum()),
        },
        "early_metrics": early_summary["metrics"],
        "middle_metrics": middle_summary["metrics"],
        "subjects_failed": failures,
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--answers", type=Path, default=Path("results/mmlu/answers.csv"),
        help="cached all-MMLU semantic answer table",
    )
    parser.add_argument(
        "--mmlu", type=Path, default=Path("results/mmlu"),
        help="score_mmlu.py activation cache root",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/agreement_probe/full_mmlu"),
        help="root for a new timestamped run directory",
    )
    parser.add_argument(
        "--subjects", nargs="+", default=None,
        help='subject names for a subset run; default evaluates all MMLU subjects',
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", help="inference device; defaults to CUDA, MPS, or CPU")
    args = parser.parse_args()
    run_experiment(
        args.answers, args.mmlu, args.out,
        subjects=args.subjects, seed=args.seed, device=args.device,
    )


if __name__ == "__main__":
    main()
