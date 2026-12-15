"""Checks for the probing and stitching code, on small synthetic data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stitch_lib as sl  # noqa: E402
from stitch import make_folds  # noqa: E402
from stitch_generic import clean_wikitext, shared_positions  # noqa: E402


def test_band_layers_are_centres_of_thirds_and_never_the_post_norm_index():
    assert sl.band_layers(34) == {"early": 6, "middle": 17, "late": 28}
    assert sl.band_layers(28) == {"early": 5, "middle": 14, "late": 23}
    for L in range(6, 60):
        assert max(sl.band_layers(L).values()) < L


def test_matched_layers_line_up_the_bands():
    for k_q, k_g in zip(sl.band_layers(28).values(), sl.band_layers(34).values()):
        assert sl.matched_layer(k_q, 28, 34) == k_g


def test_ridge_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 40))
    y = x @ rng.normal(size=(40, 25))
    t = sl.fit_translator(x, y, np.arange(3000) // 10, [1e-3, 1.0, 1e3])
    assert max(t["cv_r2"]) > 0.999


def test_probe_recovers_a_planted_label():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4000, 30))
    y = (x @ rng.normal(size=(30, 4))).argmax(1)
    z = sl.Standardizer(x)(x)
    probe = sl.fit_probe(z[:3000], y[:3000], 1e-4)
    acc = (sl.probe_logits(z[3000:], probe).argmax(1).cpu().numpy() == y[3000:]).mean()
    assert acc > 0.9


def test_stitching_through_a_recovered_rotation_matches_the_ceiling_and_a_shuffled_map_does_not():
    rng = np.random.default_rng(2)
    d = 30
    rot, _ = np.linalg.qr(rng.normal(size=(d, d)))
    generic_a = rng.normal(size=(5000, d))
    generic_b = generic_a @ rot
    task_a = rng.normal(size=(2000, d))
    task_b = task_a @ rot
    y = (task_b @ rng.normal(size=(d, 4))).argmax(1)  # model B's letter; model A shares the code
    sb = sl.Standardizer(task_b[:1500])
    probe_b = sl.fit_probe(sb(task_b[:1500]), y[:1500], 1e-4)
    ceiling = (sl.probe_logits(sb(task_b[1500:]), probe_b).argmax(1).cpu().numpy() == y[1500:]).mean()
    t = sl.fit_translator(generic_a, generic_b, np.arange(5000) // 10, [1e-3, 1.0])
    sa = sl.Standardizer(task_a[:1500])
    stitched = sl.probe_logits(sa(task_a[1500:]) @ t["W"], probe_b).argmax(1).cpu().numpy()
    assert abs((stitched == y[1500:]).mean() - ceiling) < 0.03
    shuffled = sl.fit_translator(generic_a, generic_b[rng.permutation(5000)], np.arange(5000) // 10, [1e-3, 1.0])
    floor = sl.probe_logits(sa(task_a[1500:]) @ shuffled["W"], probe_b).argmax(1).cpu().numpy()
    assert (floor == y[1500:]).mean() < 0.45


def test_folds_keep_every_question_in_one_fold_and_use_all_folds():
    qid = np.repeat(np.arange(300), 4)
    subject = np.repeat(np.arange(300) % 7, 4)
    fold = make_folds(subject, qid)
    per_q = pd.Series(fold).groupby(qid).nunique()
    assert (per_q == 1).all()
    assert set(fold) == set(range(5))


def make_meta(rows):
    """rows: (qid, answer, option_0 per rotation, option_1 per rotation)."""
    out = []
    for q, ans, o0, o1 in rows:
        for r in range(4):
            out.append({"qid": q, "answer": ans, "rotation": r, "option_0": o0[r], "option_1": o1[r]})
    return pd.DataFrame(out)


def test_question_groups():
    meta = make_meta([
        (0, 0, [0, 0, 0, 0], [0, 0, 0, 1]),  # both correct
        (1, 0, [2, 2, 2, 1], [2, 2, 2, 2]),  # same wrong
        (2, 0, [1, 1, 1, 1], [3, 3, 3, 2]),  # different wrong
        (3, 0, [0, 0, 0, 0], [3, 3, 3, 3]),  # one correct
        (4, 0, [1, 1, 2, 2], [3, 3, 3, 3]),  # model 0 has no plurality answer
    ])
    g = sl.question_groups(meta, "plurality")
    assert g == {0: "both_correct", 1: "same_wrong", 2: "different_wrong", 3: "one_correct", 4: "unstable"}
    assert sl.question_groups(meta, "majority")[1] == "same_wrong"


def test_stratified_difference_ignores_strata_missing_a_group():
    n1, k1 = np.array([10.0, 10.0, 5.0]), np.array([8.0, 2.0, 5.0])
    n0, k0 = np.array([10.0, 10.0, 0.0]), np.array([6.0, 0.0, 0.0])
    # stratum differences 0.2 and 0.2 with equal weight; the third has no group-0 prompts
    assert sl.stratified_difference(n1, k1, n0, k0) == pytest.approx(0.2)


def test_stratified_difference_ignores_empty_strata():
    n1, k1 = np.array([10.0, 0.0]), np.array([8.0, 0.0])
    n0, k0 = np.array([10.0, 0.0]), np.array([6.0, 0.0])
    assert sl.stratified_difference(n1, k1, n0, k0) == pytest.approx(0.2)


def test_stratification_removes_a_difference_that_is_only_due_to_the_stratum():
    rng = np.random.default_rng(3)
    q = np.repeat(np.arange(400), 4)
    group1 = np.repeat(np.arange(400) < 200, 4)
    # group 1 is mostly in stratum 1, where the outcome is more likely; no effect within strata
    stratum = np.where(group1, rng.random(1600) < 0.8, rng.random(1600) < 0.2).astype(int)
    outcome = (rng.random(1600) < np.where(stratum == 1, 0.8, 0.3)).astype(float)
    subject = {i: i % 5 for i in range(400)}
    r = sl.group_contrast(q, group1, stratum, outcome, subject, 2, n_boot=200, n_perm=200)
    assert abs(r["estimate"]) < 0.08
    assert outcome[group1].mean() - outcome[~group1].mean() > 0.2


def test_group_contrast_detects_a_planted_effect():
    rng = np.random.default_rng(4)
    q = np.repeat(np.arange(400), 4)
    group1 = np.repeat(np.arange(400) < 200, 4)
    outcome = (rng.random(1600) < np.where(group1, 0.7, 0.4)).astype(float)
    subject = {i: i % 5 for i in range(400)}
    r = sl.group_contrast(q, group1, np.zeros(1600, int), outcome, subject, 1, n_boot=200, n_perm=200)
    assert r["ci95"][0] > 0.15 and r["p_permutation"] < 0.01


def test_holm():
    assert sl.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_debiased_cka_is_one_under_rotation_and_near_zero_for_independent_data():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(400, 20))
    rot, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    assert sl.debiased_cka(a, 3 * a @ rot) == pytest.approx(1.0, abs=1e-6)
    assert abs(sl.debiased_cka(a, rng.normal(size=(400, 20)))) < 0.05


def test_clean_wikitext():
    assert clean_wikitext("role @-@ playing , in 1 @,@ 000 ( approx . )") == "role-playing, in 1,000 (approx.)"


class FakeTokenizer:
    """Splits on given character boundaries; one token per piece."""

    def __init__(self, cuts):
        self.cuts = cuts

    def __call__(self, text, return_offsets_mapping=False):
        bounds = [0] + self.cuts + [len(text)]
        return {"offset_mapping": [(a, b) for a, b in zip(bounds, bounds[1:])]}


def test_shared_positions_only_where_both_tokenizers_end_a_token(monkeypatch):
    import stitch_generic
    monkeypatch.setattr(stitch_generic, "MIN_TOKEN", 0)
    text = "x" * 20
    a = FakeTokenizer([2, 4, 6, 8, 10])
    b = FakeTokenizer([4, 5, 8, 12])
    chars, idx = shared_positions([a, b], text, 10, np.random.default_rng(0))
    assert chars == [4, 8, 20]
    assert idx == [[1, 3, 5], [0, 2, 4]]


def test_group_contrast_is_undefined_when_no_stratum_holds_both_groups():
    q = np.repeat(np.arange(40), 2)
    group1 = q < 20
    stratum = group1.astype(int)  # each group lives in its own stratum
    outcome = np.ones(80)
    r = sl.group_contrast(q, group1, stratum, outcome, {i: 0 for i in range(40)}, 2, n_boot=50, n_perm=50)
    assert r["estimate"] is None and r["p_permutation"] is None and r["ci95"] is None


def test_two_stage_bootstrap_is_wider_when_subjects_share_an_effect():
    rng = np.random.default_rng(6)
    n_subj, per = 20, 40
    q = np.repeat(np.arange(n_subj * per), 4)
    subject = {i: i // per for i in range(n_subj * per)}
    group1 = np.repeat(np.arange(n_subj * per) % 2 == 0, 4)
    shift = rng.normal(0, 0.25, n_subj)[np.array([subject[i] for i in q])]
    p = np.clip(0.5 + np.where(group1, shift, -shift), 0, 1)
    outcome = (rng.random(len(q)) < p).astype(float)
    r = sl.group_contrast(q, group1, np.zeros(len(q), int), outcome, subject, 1, n_boot=300, n_perm=50)
    naive = sl.cluster_bootstrap_mean(q[group1], outcome[group1], n_boot=300)
    assert r["ci95"][1] - r["ci95"][0] > 1.5 * (naive["ci95"][1] - naive["ci95"][0])


def test_leave_one_rotation_out_groups_ignore_the_scored_prompt():
    # Both models pick wrong option 2 on rotations 0-2; on rotation 3, model 1 picks 3.
    meta = make_meta([(0, 0, [2, 2, 2, 2], [2, 2, 2, 3])])
    labels = sl.leave_one_rotation_out_groups(meta)
    # Every prompt sees at least two "2"s from each model among the other three rotations.
    assert list(labels) == ["same_wrong"] * 4
    meta = make_meta([(1, 0, [2, 2, 3, 3], [2, 2, 2, 2])])
    labels = sl.leave_one_rotation_out_groups(meta)
    # Leaving out a "2" leaves model 0 with one 2 and two 3s, so its answer is 3.
    assert list(labels) == ["different_wrong", "different_wrong", "same_wrong", "same_wrong"]


def test_residualise_removes_what_the_features_predict():
    rng = np.random.default_rng(7)
    f = rng.normal(size=(500, 3))
    y = f @ rng.normal(size=(3, 6)) + 2.0
    r = sl.residualise(y, f, y, f).cpu().numpy()
    assert np.abs(r).max() < 1e-8


def test_quantile_bins_split_evenly():
    x = np.arange(100.0)
    assert np.bincount(sl.quantile_bins(x, x, 5)).tolist() == [20] * 5
