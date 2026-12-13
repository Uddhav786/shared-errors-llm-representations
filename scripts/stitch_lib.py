"""Building blocks for probing and probe stitching between two language models.

- Linear probes: multinomial logistic regression with an L2 penalty, fitted on the GPU.
- Translators: ridge regression from one model's hidden states to another's, with the
  penalty chosen by cross-validation over groups of rows.
- Question groups for a model pair: both correct, same wrong option, different wrong
  options, one correct, or unstable.
- Statistics: a group contrast taken within strata of matched prompts, bootstrapped over
  questions, and a permutation test that shuffles group labels among questions of the
  same subject.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mmlu import UNSTABLE, per_question_answers  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def band_layers(n_layers):
    """Centre layer of each third of the model: round(L/6), round(L/2), round(5L/6)."""
    return {name: int(np.floor(n_layers * f + 0.5)) for name, f in
            (("early", 1 / 6), ("middle", 1 / 2), ("late", 5 / 6))}


def matched_layer(k, n_from, n_to):
    """Layer of the other model at the same relative depth."""
    return int(np.floor(k * n_to / n_from + 0.5))


# --------------------------------------------------------------------------- scaling

class Standardizer:
    """Per-dimension z-scoring with statistics from the rows it is fitted on."""

    def __init__(self, x):
        x = torch.as_tensor(x, dtype=torch.float64, device=DEVICE)
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-6 * x.std(0).max().item() + 1e-12)

    def __call__(self, x):
        x = torch.as_tensor(x, device=DEVICE, dtype=torch.float64)
        return ((x - self.mean) / self.std).float()

    def inverse(self, z):
        return z.double() * self.std + self.mean


# --------------------------------------------------------------------------- probes

def fit_probe(z, y, lam, n_classes=4, weight=None, max_iter=300):
    """L2-penalised multinomial logistic regression on standardised inputs. Returns (W, b)."""
    z = torch.as_tensor(z, device=DEVICE, dtype=torch.float32)
    y = torch.as_tensor(y, device=DEVICE, dtype=torch.long)
    w = None if weight is None else torch.as_tensor(weight, device=DEVICE, dtype=torch.float32)
    W = torch.zeros(z.shape[1], n_classes, device=DEVICE, requires_grad=True)
    b = torch.zeros(n_classes, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        losses = torch.nn.functional.cross_entropy(z @ W + b, y, reduction="none")
        loss = (losses * w).sum() / w.sum() if w is not None else losses.mean()
        loss = loss + lam * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def probe_logits(z, probe):
    W, b = probe
    return torch.as_tensor(z, device=DEVICE, dtype=torch.float32) @ W + b


def choose_lambda(z, y, groups, grid, seed=0):
    """Pick the L2 penalty by accuracy on a held-out 20% of question groups.

    Call it on training rows only, so the test fold plays no part in the choice.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    held = set(rng.choice(uniq, size=max(1, len(uniq) // 5), replace=False).tolist())
    val = np.array([g in held for g in groups])
    scores = []
    for lam in grid:
        probe = fit_probe(z[~val], y[~val], lam, max_iter=150)
        pred = probe_logits(z[val], probe).argmax(1).cpu().numpy()
        scores.append((pred == y[val]).mean())
    return grid[int(np.argmax(scores))], scores


# --------------------------------------------------------------------------- translators

class Ridge:
    """Ridge map Z_x -> Z_y via an eigendecomposition of X'X (cheap for many penalties)."""

    def __init__(self, x, y):
        self.x = torch.as_tensor(x, device=DEVICE, dtype=torch.float64)
        self.y = torch.as_tensor(y, device=DEVICE, dtype=torch.float64)
        self.s, self.v = torch.linalg.eigh(self.x.T @ self.x)
        self.vxy = self.v.T @ (self.x.T @ self.y)

    def weights(self, alpha):
        return self.v @ (self.vxy / (self.s.clamp_min(0) + alpha)[:, None])


def r2(pred, target):
    """Share of the target's total variance (summed over dimensions) that the prediction explains."""
    pred, target = torch.as_tensor(pred, dtype=torch.float64), torch.as_tensor(target, dtype=torch.float64)
    sse = ((pred - target) ** 2).sum()
    sst = ((target - target.mean(0)) ** 2).sum()
    return float(1 - sse / sst)


def fit_translator(x, y, groups, alphas, n_folds=3, seed=0):
    """Ridge on standardised x -> standardised y, penalty chosen by grouped CV.

    Returns the weight matrix (in standardised units), the chosen penalty, the
    cross-validated R2 for every penalty, and the standardisers.
    """
    sx, sy = Standardizer(x), Standardizer(y)
    zx, zy = sx(x).double(), sy(y).double()
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    fold_of = dict(zip(uniq, rng.permutation(len(uniq)) % n_folds))
    fold = np.array([fold_of[g] for g in groups])
    sse = np.zeros(len(alphas))
    sst = 0.0
    for f in range(n_folds):
        tr, te = torch.as_tensor(fold != f, device=DEVICE), torch.as_tensor(fold == f, device=DEVICE)
        model = Ridge(zx[tr], zy[tr])
        target = zy[te]
        sst += float(((target - target.mean(0)) ** 2).sum())
        for i, a in enumerate(alphas):
            sse[i] += float(((zx[te] @ model.weights(a) - target) ** 2).sum())
    cv_r2 = 1 - sse / sst
    best = alphas[int(np.argmax(cv_r2))]
    W = Ridge(zx, zy).weights(best).float()
    return {"W": W, "alpha": best, "cv_r2": cv_r2.tolist(), "sx": sx, "sy": sy}


# --------------------------------------------------------------------------- groups

GROUP_NAMES = ["both_correct", "same_wrong", "different_wrong", "one_correct", "unstable"]


def question_groups(meta, rule):
    """Group label of every question for the model pair (0, 1), under 'majority' or 'plurality'."""
    qid = meta["qid"].to_numpy()
    order = np.unique(qid)
    index = {q: i for i, q in enumerate(order)}
    local = np.array([index[q] for q in qid])
    answers = meta.groupby("qid")["answer"].first().loc[order].to_numpy()
    picks = []
    for j in (0, 1):
        maj, plu = per_question_answers(meta[f"option_{j}"].to_numpy(), local, len(order))
        picks.append(maj if rule == "majority" else plu)
    labels = []
    for x, y, ans in zip(picks[0], picks[1], answers):
        if x == UNSTABLE or y == UNSTABLE:
            labels.append("unstable")
        elif x == ans and y == ans:
            labels.append("both_correct")
        elif x == ans or y == ans:
            labels.append("one_correct")
        elif x == y:
            labels.append("same_wrong")
        else:
            labels.append("different_wrong")
    return dict(zip(order, labels))


# --------------------------------------------------------------------------- statistics

def stratum_tables(qid, stratum, outcome, n_strata):
    """Per-question counts and successes in every stratum: arrays (questions x strata)."""
    uniq, q_index = np.unique(qid, return_inverse=True)
    n = np.zeros((len(uniq), n_strata))
    k = np.zeros((len(uniq), n_strata))
    np.add.at(n, (q_index, stratum), 1)
    np.add.at(k, (q_index, stratum), outcome)
    return uniq, n, k


def stratified_difference(n1, k1, n0, k0):
    """Difference in success rate between groups 1 and 0, averaged over strata.

    Each stratum's difference is weighted by n1*n0/(n1+n0), as in a Mantel-Haenszel
    risk difference, so strata where either group is missing get no weight. Inputs are
    per-stratum totals (any leading batch dimensions are kept).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        d = k1 / n1 - k0 / n0
        w = np.where(n1 + n0 > 0, n1 * n0 / (n1 + n0), 0.0)  # an empty stratum would give 0/0
        d = np.where(w > 0, d, 0.0)
        return (w * d).sum(-1) / w.sum(-1)


def group_contrast(qid, is_group1, stratum, outcome, subject_of_q, n_strata,
                   n_boot=2000, n_perm=2000, seed=0):
    """Stratified difference between two question groups, with bootstrap CI and permutation p-value.

    qid, stratum, outcome: per prompt. is_group1: per prompt, True for group 1 and False
    for group 0 (constant within a question). subject_of_q: dict question -> subject.

    The bootstrap is two-stage, because all questions of a subject share one 5-shot
    prefix: it resamples subjects, then questions within each resampled subject and
    group. The permutation test shuffles group labels among the questions of each
    subject. Draws in which no stratum holds both groups are undefined; they are counted
    and left out, and if the estimate itself is undefined everything is None.
    """
    rng = np.random.default_rng(seed)
    uniq, n, k = stratum_tables(qid, stratum, outcome, n_strata)
    g1 = np.array([bool(v) for v in _first_by_question(qid, is_group1, uniq)])
    est = float(stratified_difference(n[g1].sum(0), k[g1].sum(0), n[~g1].sum(0), k[~g1].sum(0)))
    base = {"questions": [int(g1.sum()), int((~g1).sum())], "prompts": [int(n[g1].sum()), int(n[~g1].sum())]}
    if not np.isfinite(est):
        return {"estimate": None, "ci95": None, "p_permutation": None, **base}

    subjects = np.array([subject_of_q[q] for q in uniq])
    subject_names = np.unique(subjects)
    members = {s: (np.where((subjects == s) & g1)[0], np.where((subjects == s) & ~g1)[0]) for s in subject_names}
    boot = np.empty(n_boot)
    for b in range(n_boot):
        c = np.zeros(len(uniq))
        for s in rng.choice(subject_names, size=len(subject_names), replace=True):
            for idx in members[s]:
                if len(idx):
                    np.add.at(c, idx[rng.integers(0, len(idx), len(idx))], 1)
        boot[b] = stratified_difference(c[g1] @ n[g1], c[g1] @ k[g1], c[~g1] @ n[~g1], c[~g1] @ k[~g1])

    blocks = [np.where(subjects == s)[0] for s in subject_names]
    perm = np.empty(n_perm)
    for p in range(n_perm):
        lab = g1.copy()
        for idx in blocks:
            lab[idx] = rng.permutation(g1[idx])
        perm[p] = stratified_difference(n[lab].sum(0), k[lab].sum(0), n[~lab].sum(0), k[~lab].sum(0))
    ok_b, ok_p = np.isfinite(boot), np.isfinite(perm)
    p_value = (1 + np.sum(np.abs(perm[ok_p]) >= abs(est))) / (1 + ok_p.sum())
    ci = [float(np.percentile(boot[ok_b], 2.5)), float(np.percentile(boot[ok_b], 97.5))] \
        if ok_b.mean() > 0.99 else None
    return {"estimate": est, "ci95": ci, "p_permutation": float(p_value),
            "boot_undefined": int((~ok_b).sum()), "perm_undefined": int((~ok_p).sum()), **base}


def _first_by_question(qid, values, uniq):
    first = {}
    for q, v in zip(qid, values):
        first.setdefault(q, v)
    return [first[q] for q in uniq]


def cluster_bootstrap_mean(qid, values, n_boot=2000, seed=0):
    """Mean of per-prompt values with a 95% CI from resampling questions."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(qid, return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(float)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        boot[b] = (w @ s) / (w @ c)
    return {"mean": float(s.sum() / c.sum()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "questions": int(len(uniq)), "prompts": int(c.sum())}


def holm(p_values):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def debiased_cka(x, y):
    """Debiased linear CKA (Song et al. 2012 HSIC estimator, as in Kornblith et al. 2019)."""
    x = torch.as_tensor(x, device=DEVICE, dtype=torch.float64)
    y = torch.as_tensor(y, device=DEVICE, dtype=torch.float64)
    x = x - x.mean(0)
    y = y - y.mean(0)

    def hsic(a, b):
        n = a.shape[0]
        ka, kb = a @ a.T, b @ b.T
        ka.fill_diagonal_(0)
        kb.fill_diagonal_(0)
        term = (ka * kb).sum() + ka.sum() * kb.sum() / ((n - 1) * (n - 2)) - 2 * (ka.sum(0) @ kb.sum(0)) / (n - 2)
        return term / (n * (n - 3))

    return float(hsic(x, y) / torch.sqrt(hsic(x, x) * hsic(y, y)))


def leave_one_rotation_out_groups(meta):
    """Group label of every prompt, from the other three rotations of its question only.

    Defining a prompt's group from the same prompt's answers makes the group partly a
    function of the outcome's own prompt (for example, a prompt where both models pick
    the same letter is more likely to be in a 'same wrong' question). Here each model's
    answer to the question is its plurality option over the other three rotations (an
    option chosen at least twice of three); otherwise the prompt is 'unstable'.
    """
    q = meta["qid"].to_numpy()
    order = np.lexsort((meta["rotation"].to_numpy(), q))
    assert (np.diff(q[order]) >= 0).all()
    labels = np.empty(len(meta), dtype=object)
    answer = meta["answer"].to_numpy()
    opts = [meta[f"option_{j}"].to_numpy() for j in (0, 1)]
    starts = np.flatnonzero(np.r_[True, np.diff(q[order]) != 0])
    ends = np.r_[starts[1:], len(order)]
    for a, b in zip(starts, ends):
        rows = order[a:b]
        for i in rows:
            others = rows[rows != i]
            picks = []
            for o in opts:
                c = Counter(o[others].tolist()).most_common()
                picks.append(c[0][0] if c[0][1] >= 2 else UNSTABLE)
            x, y, ans = picks[0], picks[1], answer[i]
            if x == UNSTABLE or y == UNSTABLE:
                labels[i] = "unstable"
            elif x == ans and y == ans:
                labels[i] = "both_correct"
            elif x == ans or y == ans:
                labels[i] = "one_correct"
            elif x == y:
                labels[i] = "same_wrong"
            else:
                labels[i] = "different_wrong"
    return labels


def quantile_bins(x, ref, n_bins):
    """Bin index (0..n_bins-1) of every value of x, by quantiles of ref."""
    edges = np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


def residualise(train_y, train_f, test_y, test_f):
    """Residuals of test_y after a least-squares fit of y on features f (with intercept) on training rows."""
    def design(f):
        f = torch.as_tensor(f, device=DEVICE, dtype=torch.float64)
        return torch.cat([f, torch.ones(len(f), 1, device=DEVICE, dtype=torch.float64)], 1)
    ftr, fte = design(train_f), design(test_f)
    ytr = torch.as_tensor(train_y, device=DEVICE, dtype=torch.float64)
    coef = torch.linalg.lstsq(ftr, ytr).solution
    return torch.as_tensor(test_y, device=DEVICE, dtype=torch.float64) - fte @ coef
