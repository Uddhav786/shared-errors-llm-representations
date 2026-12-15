"""Synthetic checks for the question-level agreement prediction experiment."""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import agreement_probe as ap  # noqa: E402


def test_strict_majority_aggregates_original_semantic_option_ids():
    predictions = np.array([
        [2, 2, 2, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 2],
        [3, 3, 3, 3],
    ])
    assert ap.aggregate_predictions(predictions).tolist() == [2, -1, -1, 3]


def test_two_by_two_ties_and_non_majority_pluralities_are_excluded():
    predictions = np.array([[0, 0, 1, 1], [1, 1, 1, 2]])
    assert ap.aggregate_predictions(predictions).tolist() == [-1, 1]
    assert ap.two_two_tie_mask(predictions).tolist() == [True, False]


def test_prediction_aggregation_rejects_malformed_rotation_arrays():
    with pytest.raises(ValueError, match="shape"):
        ap.aggregate_predictions(np.zeros((3, 3), dtype=int))
    with pytest.raises(ValueError, match="indices"):
        ap.aggregate_predictions(np.array([[0, 1, 2, 4]]))


def test_labels_compare_answers_without_correctness_information():
    # Equality is the semantic answer identity; no correct-answer input is accepted.
    labels = ap.build_agreement_labels(
        np.array([0, 1, 2, -1]),
        np.array([0, 3, 2, 1]),
    )
    assert labels.tolist() == [1, 0, 1, -1]


def test_feature_concatenation_preserves_question_rows_and_model_order():
    gemma = np.array([[1.0, 2.0], [3.0, 4.0]])
    qwen = np.array([[10.0], [20.0]])
    assert ap.combine_representations(gemma, qwen).tolist() == [
        [1.0, 2.0, 10.0],
        [3.0, 4.0, 20.0],
    ]
    with pytest.raises(ValueError, match="row-aligned"):
        ap.combine_representations(gemma, qwen[:1])


def test_rotation_states_average_to_one_vector_per_question():
    states = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    averaged = ap.average_rotation_states(states)
    assert averaged.shape == (2, 3)
    np.testing.assert_allclose(averaged, states.mean(axis=1))


def test_cross_validation_produces_one_held_out_prediction_per_question():
    rng = np.random.default_rng(4)
    labels = np.tile([0, 1], 30)
    features = rng.normal(size=(len(labels), 12))
    features[:, 0] += labels * 2
    result = ap.cross_validated_classifier(
        features, labels, seed=3, pca_components=5, bootstrap_samples=30
    )
    assert sorted(np.unique(result["fold"]).tolist()) == list(range(5))
    assert np.all(result["prediction"] >= 0)
    assert np.isfinite(result["probability_agreement"]).all()
    assert result["report"]["n_examples"] == len(labels)
    assert result["report"]["majority_class_baseline"]["metrics"]["accuracy"] == 0.5
    assert "roc_auc" in result["report"]["classifier"]["metrics"]


class FakeDataset(list):
    pass


class FakeBatch(dict):
    def to(self, _device):
        assert _device == "cpu"
        return self


class FakeTokenizer:
    def __init__(self, model_name):
        self.model_index = int(model_name.startswith("Qwen/"))

    def encode(self, text, add_special_tokens=False):
        _ = add_special_tokens
        return [["A", "B", "C", "D"].index(text.strip())]

    def __call__(self, prompt, return_tensors):
        _ = return_tensors
        question = int(re.search(r"Question (\d+)", prompt).group(1))
        first_choice = int(re.search(r"^A\. choice_(\d+)$", prompt, re.MULTILINE).group(1))
        return FakeBatch(input_ids=torch.tensor([[question, first_choice]]))


class FakeModel:
    def __init__(self, model_name):
        self.model_index = int(model_name.startswith("Qwen/"))
        self.layers = [object() for _ in range(6)]
        self.embedding = SimpleNamespace(weight=torch.eye(4))

    def to(self, _device):
        assert _device == "cpu"
        return self

    def eval(self):
        return self

    def get_decoder(self):
        return SimpleNamespace(layers=self.layers)

    def get_output_embeddings(self):
        return self.embedding

    def __call__(self, input_ids, output_hidden_states):
        _ = output_hidden_states
        question, rotation = map(int, input_ids[0].tolist())
        answer = question % 4
        if self.model_index and question % 2:
            answer = (answer + 1) % 4
        if not self.model_index and question == 0 and rotation >= 2:
            answer = (answer + 1) % 4
        letter = (answer - rotation) % 4
        states = []
        for layer in range(len(self.layers) + 1):
            state = torch.zeros((1, 2, 4), dtype=torch.float32)
            if layer == 1:
                state[0, -1] = torch.tensor(
                    [question, rotation, self.model_index, question % 3],
                    dtype=torch.float32,
                )
            elif layer == len(self.layers):
                state[0, -1, letter] = 1.0
            states.append(state)
        return SimpleNamespace(hidden_states=tuple(states))


def fake_model_from_pretrained(name, dtype):
    _ = dtype
    return FakeModel(name)


def test_synthetic_experiment_runs_and_saves_aligned_outputs(tmp_path, monkeypatch):
    questions = FakeDataset([
        {
            "question": f"Question {i}",
            "choices": [f"choice_{j}" for j in range(4)],
            "answer": 0,
        }
        for i in range(40)
    ])
    def fake_load_subject(_subject):
        assert _subject == ap.SUBJECT
        return questions, ""

    monkeypatch.setattr(ap, "load_subject", fake_load_subject)
    monkeypatch.setattr(ap, "pick_device", lambda: "cpu")
    monkeypatch.setattr(
        ap, "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda name: FakeTokenizer(name)),
    )
    monkeypatch.setattr(
        ap, "AutoModelForCausalLM",
        SimpleNamespace(from_pretrained=fake_model_from_pretrained),
    )

    run_dir = ap.run_experiment(
        tmp_path, seed=2, pca_components=4, bootstrap_samples=20
    )
    assert (run_dir / "question_predictions.csv").exists()
    assert (run_dir / "classifier_predictions.csv").exists()
    assert (run_dir / "fold_assignments.csv").exists()
    assert (run_dir / "metrics.json").exists()
    with np.load(run_dir / "representations.npz") as saved:
        assert saved["gemma_hidden_rotations"].shape == (40, 4, 4)
        assert saved["qwen_hidden_rotations"].shape == (40, 4, 4)
        assert saved["combined_representation"].shape == (40, 8)
        assert saved["labels"].shape == (40,)
        assert saved["labels"][:4].tolist() == [-1, 0, 1, 0]
        assert int(saved["eligible"].sum()) == 39
        np.testing.assert_allclose(saved["gemma_hidden"][3, 0], 3.0)
        np.testing.assert_allclose(saved["qwen_hidden"][3, 2], 1.0)
    report = json.loads((run_dir / "metrics.json").read_text())
    assert report["n_excluded_due_to_2_2_ties"] == 1
    assert sum(1 for _ in (run_dir / "question_predictions.csv").open()) == 41
