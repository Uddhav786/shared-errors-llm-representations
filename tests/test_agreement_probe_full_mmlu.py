"""Synthetic checks for the all-subject agreement-probe runner."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import agreement_probe as ap
from scripts import agreement_probe_full_mmlu as full
from scripts.score_mmlu import result_path


class DatasetRows(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)


def _make_subject(subject, count):
    return DatasetRows([
        {
            "question": f"{subject} question {q}",
            "choices": [f"{subject} option {i} for {q}" for i in range(4)],
            "answer": 0,
        }
        for q in range(count)
    ])


def _answer_rows(subject, test):
    rows = []
    for q, item in enumerate(test):
        row = {
            "subject": subject,
            "question_index": str(q),
            "question": item["question"],
            "correct_answer": "A",
            **{
                f"option_{letter}": item["choices"][i]
                for i, letter in enumerate(full.LETTERS)
            },
        }
        gemma = 0
        qwen = q % 2
        for model_short, answer in zip(full.MODEL_SHORT_NAMES, (gemma, qwen)):
            for rotation in range(full.N_ROTATIONS):
                row[f"{model_short}_shift{rotation}"] = full.LETTERS[answer]
            row[f"{model_short}_majority"] = full.LETTERS[answer]
        rows.append(row)
    return rows


def _write_activation_cache(root, subject, model_name, model_key, test):
    n_questions = len(test)
    n_blocks = full.EXPECTED_BLOCKS[model_key]
    width = 3
    hidden = np.zeros(
        (n_questions * full.N_ROTATIONS, n_blocks + 1, width), dtype=np.float32
    )
    for q in range(n_questions):
        for rotation in range(full.N_ROTATIONS):
            row = q * full.N_ROTATIONS + rotation
            for layer in range(n_blocks + 1):
                hidden[row, layer] = [q, rotation, layer]
    path = result_path(root, subject, model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        answer=np.asarray(test["answer"], dtype=np.int64),
        question=np.repeat(np.arange(n_questions), full.N_ROTATIONS),
        rotation=np.tile(np.arange(full.N_ROTATIONS), n_questions),
        hidden=hidden,
    )


def test_layer_numbers_match_existing_relative_depth_mapping():
    assert full.LAYERS == {
        "early": {
            "gemma": ap.sl.band_layers(34)["early"],
            "qwen": ap.sl.band_layers(28)["early"],
        },
        "middle": {
            "gemma": ap.sl.band_layers(34)["middle"],
            "qwen": ap.sl.band_layers(28)["middle"],
        },
    }


def test_per_subject_metrics_mark_single_class_auc_and_balanced_accuracy_unavailable():
    summary = full._subject_metrics(
        np.array([1, 1, 1]), np.array([1, 0, 1]), np.array([0.8, 0.3, 0.9])
    )
    assert summary["metrics"]["accuracy"] == pytest.approx(2 / 3)
    assert summary["metrics"]["balanced_accuracy"] is None
    assert summary["metrics"]["roc_auc"] is None


def test_prepare_subject_uses_saved_semantic_choices_and_checks_majority(monkeypatch):
    test = _make_subject("biology", 4)
    monkeypatch.setattr(full, "load_subject", lambda subject: (test, "five-shot prefix"))

    record = full.prepare_subject("biology", _answer_rows("biology", test))

    assert record["final_answers"][0].tolist() == [0, 0, 0, 0]
    assert record["final_answers"][1].tolist() == [0, 1, 0, 1]
    assert record["labels"].tolist() == [1, 0, 1, 0]
    assert record["eligible_indices"].tolist() == [0, 1, 2, 3]


def test_cached_states_select_both_configured_layers_and_eligible_questions(tmp_path):
    test = _make_subject("biology", 3)
    _write_activation_cache(
        tmp_path, "biology", ap.MODELS[0], "gemma", test
    )
    record = {
        "subject": "biology",
        "test": test,
        "eligible_indices": np.array([0, 2]),
    }

    states, source = full._load_cached_states(
        tmp_path, record, "gemma", ap.MODELS[0]
    )

    assert "reused" in source
    assert states["early"].shape == (2, 4, 3)
    assert states["middle"].shape == (2, 4, 3)
    np.testing.assert_array_equal(states["early"][1, 3], [2, 3, 6])
    np.testing.assert_array_equal(states["middle"][0, 1], [0, 1, 17])


class FakeBatch(dict):
    def to(self, _device):
        return self


class FakeTokenizer:
    def __call__(self, prompt, return_tensors):
        assert prompt.endswith("Answer:")
        assert return_tensors == "pt"
        return FakeBatch(input_ids=torch.tensor([[1, 2]]))


class FakeModel:
    def __init__(self, n_blocks):
        self.layers = [object() for _ in range(n_blocks)]

    def get_decoder(self):
        return SimpleNamespace(layers=self.layers)

    def __call__(self, input_ids, output_hidden_states):
        assert output_hidden_states
        states = tuple(
            torch.full((1, input_ids.shape[1], 2), float(layer))
            for layer in range(len(self.layers) + 1)
        )
        return SimpleNamespace(hidden_states=states)


def test_missing_cache_extractor_returns_final_token_for_both_layers():
    test = _make_subject("biology", 2)
    record = {
        "subject": "biology",
        "test": test,
        "prefix": "prefix\n",
        "eligible_indices": np.array([0, 1]),
    }
    states = full.extract_subject_states(
        FakeModel(34), FakeTokenizer(), "gemma", record, "cpu"
    )

    assert states["early"].shape == (2, 4, 2)
    assert states["middle"].shape == (2, 4, 2)
    np.testing.assert_array_equal(states["early"], 6)
    np.testing.assert_array_equal(states["middle"], 17)


def test_full_run_continues_after_subject_failure_and_shares_folds(
        tmp_path, monkeypatch):
    good = _make_subject("good_subject", 30)
    bad = _make_subject("bad_subject", 4)
    monkeypatch.setattr(
        full, "mmlu_subjects", lambda: ["bad_subject", "good_subject"]
    )

    def fake_load_subject(subject):
        if subject == "bad_subject":
            raise RuntimeError("synthetic dataset failure")
        return good, "five-shot prefix"

    monkeypatch.setattr(full, "load_subject", fake_load_subject)
    table_path = tmp_path / "answers.csv"
    rows = _answer_rows("bad_subject", bad) + _answer_rows("good_subject", good)
    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    mmlu_root = tmp_path / "mmlu"
    for model_key, model_name in zip(ap.MODEL_KEYS, ap.MODELS):
        _write_activation_cache(mmlu_root, "good_subject", model_name, model_key, good)

    run_dir = full.run_experiment(
        table_path, mmlu_root, tmp_path / "output", seed=0, device="cpu"
    )

    statuses = list(csv.DictReader((run_dir / "subject_status.csv").open()))
    assert [(row["subject"], row["status"]) for row in statuses] == [
        ("bad_subject", "failed"),
        ("good_subject", "success"),
    ]
    early = np.load(run_dir / "features_early.npz")
    middle = np.load(run_dir / "features_middle.npz")
    np.testing.assert_array_equal(early["fold"], middle["fold"])
    assert len(early["labels"]) == 30
    folds = list(csv.DictReader((run_dir / "fold_assignments.csv").open()))
    assert len(folds) == 30
    assert [int(row["fold"]) for row in folds] == early["fold"].tolist()
    metrics = json.loads((run_dir / "metrics_early.json").read_text())
    assert metrics["question_counts"]["n_subjects_used"] == 1
    assert metrics["question_counts"]["n_subject_failures"] == 1
    assert (run_dir / "comparison.csv").is_file()
    assert (run_dir / "classifier_predictions_middle.csv").is_file()
