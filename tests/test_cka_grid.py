"""Checks of the CKA estimator and the subject-matched sampling on synthetic data."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cka_grid as cg  # noqa: E402


def gram_stack(*matrices):
    return torch.stack([torch.as_tensor(x @ x.T, device=cg.DEVICE, dtype=torch.float64) for x in matrices])


def debiased_cka_reference(x, y):
    """The estimator written out from the formula, one pair of matrices at a time."""
    def hsic(k, l):
        n = len(k)
        k, l = k.copy(), l.copy()
        np.fill_diagonal(k, 0)
        np.fill_diagonal(l, 0)
        ones = np.ones(n)
        return (np.trace(k @ l) + (ones @ k @ ones) * (ones @ l @ ones) / ((n - 1) * (n - 2))
                - 2 * (ones @ k @ l @ ones) / (n - 2)) / (n * (n - 3))
    x, y = x - x.mean(0), y - y.mean(0)
    k, l = x @ x.T, y @ y.T
    return hsic(k, l) / np.sqrt(hsic(k, k) * hsic(l, l))


def test_grid_matches_the_formula_for_every_layer_pair():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(40, 6))
    xs = [base @ rng.normal(size=(6, 30)) + rng.normal(size=(40, 30)) for _ in range(3)]
    ys = [base @ rng.normal(size=(6, 20)) + rng.normal(size=(40, 20)) for _ in range(2)]
    grid = cg.cka_from_grams(gram_stack(*xs), gram_stack(*ys))
    assert grid.shape == (3, 2)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            assert grid[i, j] == pytest.approx(debiased_cka_reference(x, y))


def test_rotation_scaling_and_shift_leave_cka_at_one():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 12))
    rotation, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    y = 3.0 * x @ rotation + 100.0
    assert cg.cka_from_grams(gram_stack(x), gram_stack(y))[0, 0] == pytest.approx(1.0)


def test_unrelated_states_score_near_zero_even_with_more_dimensions_than_rows():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(200, 800)), rng.normal(size=(200, 600))
    assert abs(cg.cka_from_grams(gram_stack(x), gram_stack(y))[0, 0]) < 0.05


def test_matched_draws_take_the_same_number_per_subject_from_every_group():
    rng = np.random.default_rng(3)
    subject = np.array(["a"] * 30 + ["b"] * 20 + ["c"] * 10)
    labels = np.array((["same_wrong"] * 20 + ["different_wrong"] * 10)      # subject a
                      + (["same_wrong"] * 5 + ["different_wrong"] * 15)     # subject b
                      + ["same_wrong"] * 10)                                # subject c: one group only
    groups = ["same_wrong", "different_wrong"]
    quota = cg.per_subject_quota(labels, subject, groups)
    assert quota == {"a": 10, "b": 5, "c": 0}
    for g in groups:
        draw = cg.matched_draw(labels, subject, g, quota, rng)
        assert len(draw) == len(set(draw)) == 15
        assert (labels[draw] == g).all()
        assert sorted(subject[draw].tolist()) == ["a"] * 10 + ["b"] * 5


def test_adjust_removes_subject_means_and_equalises_scale():
    rng = np.random.default_rng(4)
    subject = np.array(["a"] * 50 + ["b"] * 50)
    states = rng.normal(size=(2, 100, 4)).astype(np.float32)
    states[:, :50] += 10.0          # a subject-wide offset
    states[:, :, 0] *= 1000.0       # one very large dimension
    cg.adjust(states, subject)
    assert np.abs(states[:, subject == "a"].mean(axis=1)).max() < 1e-3
    assert states.std(axis=1) == pytest.approx(1.0, abs=1e-3)


def test_shared_structure_in_one_group_is_detected_and_shuffled_labels_are_not():
    rng = np.random.default_rng(5)
    n = 240
    subject = np.array(["a", "b"] * (n // 2))
    labels = np.array(["same_wrong"] * 80 + ["different_wrong"] * 80 + ["both_correct"] * 40 + ["one_correct"] * 40)
    shared = rng.normal(size=(n, 5))
    xa = rng.normal(size=(1, n, 30)).astype(np.float32)
    xb = rng.normal(size=(1, n, 20)).astype(np.float32)
    rows = labels == "same_wrong"   # only this group has structure common to both models
    xa[0, rows] += 3 * shared[rows] @ rng.normal(size=(5, 30))
    xb[0, rows] += 3 * shared[rows] @ rng.normal(size=(5, 20))
    result, per_draw = cg.compare(xa, xb, labels, subject, repeats=3, permutations=99, seed=0)
    assert per_draw == 40
    assert result["same_wrong"][0, 0] > 0.5
    assert abs(result["different_wrong"][0, 0]) < 0.2
    assert result["p"][0, 0] == pytest.approx(0.01)
