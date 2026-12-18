"""Follow-up checks on the full-MMLU answer-agreement probe, from its saved predictions.

The probe (scripts/agreement_probe_full_mmlu.py) predicts whether Gemma 3 4B and
Qwen2.5 1.5B give the same answer to a question from their concatenated hidden states,
at an early and a middle layer pair. This script reads only files kept in git: the
probe's out-of-fold predictions and the answer table. It asks what the probe reads, by
scoring it next to four predictors that never see a hidden state.

- Subject only: the agreement rate of the question's subject in the training folds.
  Agreement rates differ between subjects, and every prompt of a subject starts with
  the same five examples, so the subject is easy to read from the state.
- Third-model correctness: the number of option orderings (0 to 4) on which a third
  model, Qwen3 1.7B base, answers correctly. A stand-in for how easy the question is.
- Third-model consistency: the number of orderings (1 to 4) on which the third model
  picks its most frequent option. A stand-in for a question having one attractive
  option, right or wrong.
- Pair stability: the same count for each of the two models themselves, added up
  (6 to 8, since both need at least 3 of 4 votes to be included). It says how firmly
  each model holds its answer, not whether the two answers coincide.

Three scores per predictor, each an area under the ROC curve (AUC):

- pooled: over all pairs of one agreement and one disagreement question;
- within subject: over pairs from the same subject and the same cross-validation fold
  only. A predictor that knows only the subject scores exactly 0.5 here. Keeping to one
  fold matters: each fold has its own fitted classifier, and a subject's training-fold
  agreement rate is lower in the fold that holds more of its agreement questions, which
  pushes comparisons across folds below 0.5;
- both wrong, within subject: the same, among questions both models answer wrongly,
  where agreement means the same wrong option.

It also runs a paired bootstrap of the middle-minus-early difference. All intervals
resample questions within each class, as the probe's own intervals do.

For the questions both models answer wrongly it asks two more things. Does the probe
still separate shared from different errors among questions with the same value of a
behavioural predictor? And does a logistic regression on the behavioural predictors,
fitted on the other folds, improve when the probe's score is added to it?

Usage:
    python report/agreement_checks.py
Writes report/agreement_checks.json.
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results/agreement_probe/full_mmlu/20261217T211445+0000"
ANSWERS = ROOT / "results/mmlu/answers.csv"
PAIR = "gemma-3-4b-pt_vs_Qwen2.5-1.5B_majority"
MODELS = ("gemma-3-4b-pt", "Qwen2.5-1.5B")
THIRD = "Qwen3-1.7B-Base"
N_BOOT = 2000
SEED = 0


def auc(score, label):
    """Share of (agreement, disagreement) pairs in which the agreement question scores higher; ties count half."""
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    pos = label == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((rank[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def within_stratum_auc(score, label, stratum):
    """AUC over pairs from the same stratum only: per-stratum AUCs weighted by their number of pairs."""
    total = weight = 0.0
    order = np.argsort(stratum, kind="stable")
    score, label, stratum = score[order], label[order], stratum[order]
    starts = np.flatnonzero(np.r_[True, stratum[1:] != stratum[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(stratum)]):
        pairs = (label[a:b] == 1).sum() * (label[a:b] == 0).sum()
        if pairs:
            total += auc(score[a:b], label[a:b]) * pairs
            weight += pairs
    return float(total / weight)


def balanced_accuracy(pred, label):
    return float(((pred[label == 1] == 1).mean() + (pred[label == 0] == 0).mean()) / 2)


def stratified_draws(label, rng, n):
    """Bootstrap index sets that resample questions within each class."""
    pos, neg = np.where(label == 1)[0], np.where(label == 0)[0]
    for _ in range(n):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def fit_logistic(x, y, penalty=1.0):
    """Logistic regression by Newton's method, with a ridge penalty on the weights but not the intercept."""
    x = np.c_[np.ones(len(x)), x]
    ridge = np.eye(x.shape[1]) * penalty
    ridge[0, 0] = 0.0
    w = np.zeros(x.shape[1])
    for _ in range(100):
        prob = 1.0 / (1.0 + np.exp(-x @ w))
        step = np.linalg.solve((x * (prob * (1 - prob))[:, None]).T @ x + ridge, x.T @ (prob - y) + ridge @ w)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def check_auc():
    """The rank formula against counting pairs directly, on scores with ties."""
    rng = np.random.default_rng(1)
    score, label = rng.integers(0, 6, 300).astype(float), rng.integers(0, 2, 300)
    pos, neg = score[label == 1], score[label == 0]
    direct = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert abs(auc(score, label) - direct) < 1e-12


def main():
    check_auc()
    with open(ANSWERS, newline="", encoding="utf-8") as f:
        answers = {(r["subject"], int(r["question_index"])): r for r in csv.DictReader(f)}
    rows = {}
    for band in ("early", "middle"):
        with open(RUN / f"classifier_predictions_{band}.csv", newline="") as f:
            rows[band] = list(csv.DictReader(f))
    keys = [(r["subject"], int(r["question_index"])) for r in rows["early"]]
    assert keys == [(r["subject"], int(r["question_index"])) for r in rows["middle"]]
    subject = np.array([k[0] for k in keys])
    label = np.array([int(r["label"]) for r in rows["early"]])
    fold = np.array([int(r["fold"]) for r in rows["early"]])
    for column, values in (("label", label), ("fold", fold)):
        assert (values == np.array([int(r[column]) for r in rows["middle"]])).all()
    probe_pred = {b: np.array([int(r["prediction"]) for r in rows[b]]) for b in rows}

    group = np.array([answers[k][PAIR] for k in keys])
    # The probe's label must be the answer table's grouping: agreement = both correct or same wrong.
    assert (label == np.isin(group, ["both_correct", "same_wrong"])).all()

    third_picks = [[answers[k][f"{THIRD}_shift{r}"] for r in range(4)] for k in keys]
    subject_rate = np.empty(len(label))
    subject_pred = np.empty(len(label), dtype=int)
    for f in np.unique(fold):
        train, test = fold != f, fold == f
        overall = label[train].mean()
        rate = {s: label[train & (subject == s)].mean() for s in np.unique(subject[train])}
        subject_rate[test] = [rate.get(s, overall) for s in subject[test]]
        subject_pred[test] = subject_rate[test] >= overall
    score = {
        "subject_only": subject_rate,
        "probe_early": np.array([float(r["probability_agreement"]) for r in rows["early"]]),
        "probe_middle": np.array([float(r["probability_agreement"]) for r in rows["middle"]]),
        "third_model_correctness": np.array(
            [sum(p == answers[k]["correct_answer"] for p in picks) for k, picks in zip(keys, third_picks)], dtype=float),
        "third_model_consistency": np.array(
            [Counter(picks).most_common(1)[0][1] for picks in third_picks], dtype=float),
    }
    stability = [np.array([Counter(answers[k][f"{m}_shift{r}"] for r in range(4)).most_common(1)[0][1] for k in keys],
                          dtype=float) for m in MODELS]
    assert min(stability[0].min(), stability[1].min()) >= 3  # the probe keeps 3-of-4 answers only
    score["pair_stability"] = stability[0] + stability[1]

    # The saved predictions must reproduce the probe's reported pooled metrics.
    reported = json.loads((RUN / "comparison.json").read_text())["overall"]
    for band in rows:
        assert abs(auc(score[f"probe_{band}"], label) - reported[band]["metrics"]["roc_auc"]) < 1e-9
        assert abs(balanced_accuracy(probe_pred[band], label) - reported[band]["metrics"]["balanced_accuracy"]) < 1e-9

    both_wrong = np.isin(group, ["same_wrong", "different_wrong"])
    stratum = np.unique(np.char.add(np.char.add(subject, "|"), fold.astype(str)), return_inverse=True)[1]
    scopes = {
        "pooled": lambda s, idx: auc(s[idx], label[idx]),
        "within_subject": lambda s, idx: within_stratum_auc(s[idx], label[idx], stratum[idx]),
    }
    everything = np.arange(len(label))
    wrong_rows = np.where(both_wrong)[0]
    rng = np.random.default_rng(SEED)
    draws_all = list(stratified_draws(label, rng, N_BOOT))
    draws_wrong = [wrong_rows[i] for i in stratified_draws(label[wrong_rows], rng, N_BOOT)]

    out = {
        "questions": int(len(label)), "agreement": int(label.sum()), "disagreement": int((label == 0).sum()),
        "groups": {g: int((group == g).sum()) for g in np.unique(group)},
        "both_wrong": {g: int((group == g).sum()) for g in ("same_wrong", "different_wrong")},
        "bootstrap_draws": N_BOOT, "auc": {}, "boot": {},
    }
    boot = {}
    for name, s in score.items():
        entry = {}
        for scope, fn in scopes.items():
            boot[(name, scope)] = np.array([fn(s, idx) for idx in draws_all])
            entry[scope] = {"auc": fn(s, everything), "ci95": interval(boot[(name, scope)])}
        boot[(name, "both_wrong")] = np.array([scopes["within_subject"](s, idx) for idx in draws_wrong])
        entry["both_wrong_within_subject"] = {"auc": scopes["within_subject"](s, wrong_rows),
                                              "ci95": interval(boot[(name, "both_wrong")])}
        out["auc"][name] = entry
    out.pop("boot")

    def paired(a, b, scope):
        d = boot[(a, scope)] - boot[(b, scope)]
        return {"ci95": interval(d), "share_of_draws_at_or_below_zero": float((d <= 0).mean())}

    balanced = {b: balanced_accuracy(probe_pred[b], label) for b in rows}
    d_bal = np.array([balanced_accuracy(probe_pred["middle"][i], label[i])
                      - balanced_accuracy(probe_pred["early"][i], label[i]) for i in draws_all])
    out["balanced_accuracy"] = {**{f"probe_{b}": v for b, v in balanced.items()},
                                "subject_only": balanced_accuracy(subject_pred, label)}
    out["paired_differences"] = {
        "middle_minus_early": {
            "pooled_auc": {"estimate": out["auc"]["probe_middle"]["pooled"]["auc"]
                           - out["auc"]["probe_early"]["pooled"]["auc"],
                           **paired("probe_middle", "probe_early", "pooled")},
            "within_subject_auc": {"estimate": out["auc"]["probe_middle"]["within_subject"]["auc"]
                                   - out["auc"]["probe_early"]["within_subject"]["auc"],
                                   **paired("probe_middle", "probe_early", "within_subject")},
            "balanced_accuracy": {"estimate": balanced["middle"] - balanced["early"], "ci95": interval(d_bal),
                                  "share_of_draws_at_or_below_zero": float((d_bal <= 0).mean())},
        },
        "early_minus_subject_only_pooled_auc": {
            "estimate": out["auc"]["probe_early"]["pooled"]["auc"] - out["auc"]["subject_only"]["pooled"]["auc"],
            **paired("probe_early", "subject_only", "pooled")},
        "middle_minus_third_model_correctness_within_subject_auc": {
            "estimate": out["auc"]["probe_middle"]["within_subject"]["auc"]
            - out["auc"]["third_model_correctness"]["within_subject"]["auc"],
            **paired("probe_middle", "third_model_correctness", "within_subject")},
        "middle_minus_third_model_consistency_both_wrong": {
            "estimate": out["auc"]["probe_middle"]["both_wrong_within_subject"]["auc"]
            - out["auc"]["third_model_consistency"]["both_wrong_within_subject"]["auc"],
            **paired("probe_middle", "third_model_consistency", "both_wrong")},
    }
    # Among both-wrong questions: what the middle-layer probe adds to the behavioural predictors.
    def joined(*columns):
        key = columns[0].astype(str)
        for column in columns[1:]:
            key = np.char.add(np.char.add(key, "|"), column.astype(str))
        return np.unique(key, return_inverse=True)[1]

    def wrong_auc(s, strata):
        return {"auc": within_stratum_auc(s[wrong_rows], label[wrong_rows], strata[wrong_rows]),
                "ci95": interval([within_stratum_auc(s[i], label[i], strata[i]) for i in draws_wrong])}

    def crossfit(features):
        """Out-of-fold scores of a logistic regression fitted on the both-wrong questions of the other folds."""
        fitted = np.zeros(len(label))
        for f in np.unique(fold):
            train, test = wrong_rows[fold[wrong_rows] != f], wrong_rows[fold[wrong_rows] == f]
            mean, sd = features[train].mean(0), features[train].std(0)
            w = fit_logistic((features[train] - mean) / sd, label[train])
            fitted[test] = np.c_[np.ones(len(test)), (features[test] - mean) / sd] @ w
        return fitted

    consistency, middle = score["third_model_consistency"], score["probe_middle"]
    behaviour = np.c_[stability[0], stability[1], consistency]
    fitted = {"behaviour": crossfit(behaviour),
              "behaviour_and_probe": crossfit(np.c_[behaviour, np.log(middle / (1 - middle))])}
    fitted_boot = {k: np.array([within_stratum_auc(v[i], label[i], stratum[i]) for i in draws_wrong])
                   for k, v in fitted.items()}
    gain = fitted_boot["behaviour_and_probe"] - fitted_boot["behaviour"]
    ranks = {k: np.argsort(np.argsort(v[wrong_rows])) for k, v in (("probe", middle), ("stability", score["pair_stability"]),
                                                                  ("consistency", consistency))}
    out["both_wrong_probe_against_behaviour"] = {
        "probe_middle_among_equal": {
            "third_model_consistency": wrong_auc(middle, joined(subject, fold, consistency)),
            "pair_stability": wrong_auc(middle, joined(subject, fold, stability[0], stability[1])),
        },
        "fitted": {
            **{k: {"auc": within_stratum_auc(v[wrong_rows], label[wrong_rows], stratum[wrong_rows]),
                   "ci95": interval(fitted_boot[k])} for k, v in fitted.items()},
            "gain_from_probe": {
                "estimate": within_stratum_auc(fitted["behaviour_and_probe"][wrong_rows], label[wrong_rows], stratum[wrong_rows])
                - within_stratum_auc(fitted["behaviour"][wrong_rows], label[wrong_rows], stratum[wrong_rows]),
                "ci95": interval(gain), "share_of_draws_at_or_below_zero": float((gain <= 0).mean())},
        },
        "correlation_of_ranks_with_probe": {k: float(np.corrcoef(ranks["probe"], ranks[k])[0, 1])
                                            for k in ("stability", "consistency")},
        "questions_by_stability": {f"gemma_{a}_qwen_{b}": {
            "same_wrong": int(((stability[0] == a) & (stability[1] == b) & (group == "same_wrong")).sum()),
            "different_wrong": int(((stability[0] == a) & (stability[1] == b) & (group == "different_wrong")).sum())}
            for a in (3, 4) for b in (3, 4)},
    }

    out["mean_probability_of_agreement_by_group"] = {
        b: {g: float(score[f"probe_{b}"][group == g].mean()) for g in np.unique(group)} for b in rows}

    path = Path(__file__).resolve().parent / "agreement_checks.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
