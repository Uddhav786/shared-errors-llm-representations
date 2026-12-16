"""Checks for reusing early-run labels and extracting middle-layer states."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import agreement_probe as ap
from scripts import agreement_probe_middle as middle


def test_middle_layers_match_the_existing_relative_depth_mapping():
    assert middle.MIDDLE_LAYERS == {
        "gemma": ap.sl.band_layers(34)["middle"],
        "qwen": ap.sl.band_layers(28)["middle"],
    }


def test_summary_includes_per_class_metrics_and_confusion_matrix():
    labels = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 0])
    scores = np.array([0.1, 0.8, 0.9, 0.2])
    summary = middle.summarize_predictions(labels, predictions, scores, {})
    assert summary["confusion_matrix"]["rows_true_columns_predicted"] == [
        [1, 1],
        [1, 1],
    ]
    assert summary["per_class"]["disagreement_0"]["support"] == 2
    assert summary["per_class"]["agreement_1"]["recall"] == 0.5
    assert summary["metrics"]["roc_auc"] == 0.75


class FakeBatch(dict):
    def to(self, device):
        assert device == "cpu"
        return self


class FakeTokenizer:
    def __call__(self, prompt, return_tensors):
        assert isinstance(prompt, str)
        assert return_tensors == "pt"
        return FakeBatch(input_ids=torch.tensor([[1, 2]]))


class FakeModel:
    def __init__(self, n_blocks, width=3):
        self.layers = [object() for _ in range(n_blocks)]
        self.width = width

    def to(self, device):
        assert device == "cpu"
        return self

    def eval(self):
        return self

    def get_decoder(self):
        return SimpleNamespace(layers=self.layers)

    def __call__(self, input_ids, output_hidden_states):
        assert output_hidden_states
        states = tuple(
            torch.full((1, input_ids.shape[1], self.width), float(layer))
            for layer in range(len(self.layers) + 1)
        )
        return SimpleNamespace(hidden_states=states)


def fake_tokenizer_from_pretrained(model_name):
    assert model_name in ap.MODELS
    return FakeTokenizer()


@pytest.mark.parametrize(
    ("model_key", "model_name", "n_blocks", "expected_layer"),
    [
        ("gemma", ap.MODELS[0], 34, 17),
        ("qwen", ap.MODELS[1], 28, 14),
    ],
)
def test_middle_extractor_reads_requested_block_at_final_prompt_token(
        monkeypatch, model_key, model_name, n_blocks, expected_layer):
    monkeypatch.setattr(middle, "AutoTokenizer", SimpleNamespace(
        from_pretrained=fake_tokenizer_from_pretrained
    ))
    monkeypatch.setattr(middle, "AutoModelForCausalLM", SimpleNamespace(
        from_pretrained=lambda name, dtype: _fake_model_with_blocks(name, dtype, n_blocks)
    ))
    questions = [
        {"question": "q0", "choices": ["a", "b", "c", "d"]},
        {"question": "q1", "choices": ["a", "b", "c", "d"]},
    ]

    states = middle.extract_middle_states(
        model_name, model_key, questions, "prefix", "cpu"
    )

    assert states.shape == (2, 4, 3)
    np.testing.assert_array_equal(
        states, np.full(states.shape, expected_layer, dtype=np.float32)
    )


def _fake_model_with_blocks(model_name, dtype, n_blocks):
    assert model_name in ap.MODELS
    assert dtype == torch.bfloat16
    return FakeModel(n_blocks)


def test_load_early_run_reuses_question_labels_and_saved_folds(tmp_path):
    n_questions = 20
    labels = np.tile([0, 1], n_questions // 2)
    rng = np.random.default_rng(42)
    features = rng.normal(size=(n_questions, 8))
    evaluation = ap.cross_validated_classifier(
        features, labels, seed=0, pca_components=middle.PCA_COMPONENTS,
        bootstrap_samples=middle.BOOTSTRAP_SAMPLES
    )

    with (tmp_path / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump({
            "dataset": "cais/mmlu",
            "subject": ap.SUBJECT,
            "split": "test",
            "models": list(ap.MODELS),
            "n_questions": n_questions,
            "n_eligible": n_questions,
            "seed": 0,
            "evaluation": {
                "n_folds": middle.N_FOLDS,
                "classifier": {
                    "metrics": evaluation["report"]["classifier"]["metrics"],
                    "ci95": evaluation["report"]["classifier"]["ci95"],
                    "pca_requested_components": middle.PCA_COMPONENTS,
                    "bootstrap_samples": middle.BOOTSTRAP_SAMPLES,
                },
            },
        }, file)

    with (tmp_path / "question_predictions.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "question_index", "question", "correct_answer_index",
            "choice_A", "choice_B", "choice_C", "choice_D",
            "agreement_label", "gemma_final_answer_index", "qwen_final_answer_index",
        ])
        writer.writeheader()
        for q, label in enumerate(labels):
            writer.writerow({
                "question_index": q,
                "question": f"question {q}",
                "correct_answer_index": 0,
                "choice_A": "a",
                "choice_B": "b",
                "choice_C": "c",
                "choice_D": "d",
                "agreement_label": int(label),
                "gemma_final_answer_index": 0,
                "qwen_final_answer_index": 0 if label else 1,
            })

    with (tmp_path / "fold_assignments.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["question_index", "fold", "label"])
        writer.writerows(
            (q, int(evaluation["fold"][q]), int(labels[q]))
            for q in range(n_questions)
        )

    with (tmp_path / "classifier_predictions.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "question_index", "fold", "label", "prediction", "probability_agreement",
        ])
        writer.writerows(
            (
                q, int(evaluation["fold"][q]), int(labels[q]),
                int(evaluation["prediction"][q]),
                float(evaluation["probability_agreement"][q]),
            )
            for q in range(n_questions)
        )

    questions = [
        {"question": f"question {q}", "answer": 0, "choices": ["a", "b", "c", "d"]}
        for q in range(n_questions)
    ]
    loaded = middle.load_early_run(tmp_path, questions)
    assert loaded["eligible_indices"].tolist() == list(range(n_questions))
    np.testing.assert_array_equal(loaded["labels"], labels)
    np.testing.assert_array_equal(loaded["folds"], evaluation["fold"])
