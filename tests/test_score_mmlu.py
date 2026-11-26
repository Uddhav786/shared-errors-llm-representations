"""Checks of the answer mapping and grouping in scripts/score_mmlu.py, on synthetic answers.

Run with: python -m pytest tests
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_mmlu as s  # noqa: E402

ANSWERS = np.array([0, 1, 2, 3, 2])
N = len(ANSWERS)
QUESTION = np.repeat(np.arange(N), 4)
ROTATION = np.tile(np.arange(4), N)


def fake_npz(pick_letter):
    """Saved-file contents for a model that picks letter pick_letter(question, rotation)."""
    probs = np.zeros((4 * N, 4))
    for i, (q, r) in enumerate(zip(QUESTION, ROTATION)):
        probs[i, pick_letter(q, r)] = 1.0
    return {"question": QUESTION, "rotation": ROTATION, "letter_probs": probs,
            "answer": ANSWERS, "n_tokens": np.ones(4 * N)}


def stats(pick_letter):
    return s.question_stats(fake_npz(pick_letter))


def always_option(option):
    """A model that always picks the same original option, whatever letter it is under."""
    return lambda q, r: (option - r) % 4


def test_rotation_moves_each_option_up_one_letter():
    assert s.rotate(["a", "b", "c", "d"], 1) == ["b", "c", "d", "a"]


def test_model_that_always_finds_the_answer_scores_full_marks():
    summary = s.model_summary(stats(lambda q, r: (ANSWERS[q] - r) % 4))
    assert summary["accuracy_over_prompts"] == 1.0
    assert summary["majority"] == {"correct": N, "unstable": 0}
    assert summary["letter_share"]["A"] == 0.25


def test_model_that_always_says_a_has_no_stable_answer():
    summary = s.model_summary(stats(lambda q, r: 0))
    assert summary["accuracy_over_prompts"] == 0.25
    assert summary["letter_share"]["A"] == 1.0
    assert summary["majority"]["unstable"] == N
    assert summary["plurality"]["unstable"] == N


def test_two_orderings_each_leave_no_majority_or_plurality():
    # Picks option 1 in rotations 0-1 and option 2 in rotations 2-3.
    st = stats(lambda q, r: (1 - r) % 4 if r < 2 else (2 - r) % 4)
    assert (st["majority"] == s.UNSTABLE).all()
    assert (st["plurality"] == s.UNSTABLE).all()


def test_three_of_four_gives_a_majority():
    # Picks option 1 in three rotations and option 0 in the last.
    st = stats(lambda q, r: (1 - r) % 4 if r < 3 else (0 - r) % 4)
    assert (st["majority"] == 1).all()
    assert (st["plurality"] == 1).all()


def test_pair_groups():
    opt1 = stats(always_option(1))["majority"]
    opt3 = stats(always_option(3))["majority"]
    correct = stats(lambda q, r: (ANSWERS[q] - r) % 4)["majority"]

    same = s.pair_groups(opt1, opt1, ANSWERS)
    assert same["both_correct"] == 1 and same["same_wrong"] == 4
    assert same["agreement_when_both_wrong"] == 1.0

    assert s.pair_groups(correct, opt1, ANSWERS)["one_correct"] == 4

    different = s.pair_groups(opt1, opt3, ANSWERS)
    assert different == {"both_correct": 0, "same_wrong": 0, "different_wrong": 3,
                         "one_correct": 2, "unstable": 0, "agreement_when_both_wrong": 0.0}
