"""Checks of the answer table's letter recomputation and grouping on synthetic data."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_answers as ea  # noqa: E402


def test_tied_saved_probabilities_are_decided_by_the_recomputed_logits():
    unembed = np.eye(4)                           # each letter's logit is one coordinate of the final state
    final = np.array([[1.0, 3.0, 2.0, 0.0],       # clearly B
                      [0.0, 2.0, 2.001, 1.0]])    # C, by a margin the saved probabilities lost
    hidden = np.stack([np.zeros_like(final), final], axis=1)   # (prompts, layers, width)
    saved = np.exp(final)
    saved /= saved.sum(axis=1, keepdims=True)
    saved[1, 1] = saved[1, 2]                     # an exact tie, which argmax resolves to the earlier letter
    letters, check = ea.recomputed_letters({"letter_probs": saved, "hidden": hidden}, unembed)
    assert letters.tolist() == [1, 2]
    assert (check["tied_in_saved"], check["tied_after"]) == (1, 0)
    assert (check["changed_where_tied"], check["changed_where_not_tied"]) == (1, 0)


def test_groups():
    unstable = ea.UNSTABLE
    assert ea.group(2, 2, 2) == "both_correct"
    assert ea.group(1, 1, 2) == "same_wrong"
    assert ea.group(1, 3, 2) == "different_wrong"
    assert ea.group(2, 3, 2) == ea.group(3, 2, 2) == "one_correct"
    assert ea.group(unstable, 2, 2) == ea.group(1, unstable, 2) == "unstable"
