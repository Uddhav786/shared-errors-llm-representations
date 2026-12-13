"""Layer-by-layer linear CKA between two models, per question group.

For two models scored by score_mmlu.py, this compares their hidden states on the same
questions with linear CKA (Kornblith et al. 2019) at every pair of layers, once for
each group of questions in the table written by export_answers.py: both models correct,
the same wrong answer, different wrong answers, or one model correct. The question it
answers: are two models' hidden states more alike on questions where they make the same
mistake than on questions where they make different mistakes?

What goes into the comparison:

- One row per question: the last-token hidden state averaged over the question's four
  option orderings. A model that picks the same option in every ordering outputs each
  letter once, so the average does not depend on which letter it chose. Without this,
  the late layers of two models that agree would look alike merely because both are
  about to output the same letter.
- Two versions of the states. "adjusted" subtracts each subject's mean state, because
  every prompt of a subject starts with the same five worked examples and that shared
  text would otherwise dominate, and scales each dimension to unit variance, because a
  few dimensions of Gemma's late layers are tens of thousands of times larger than the
  rest and linear CKA weights dimensions by their variance. "plain" skips both.
- The debiased estimator (the unbiased HSIC of Song et al. 2012), because the groups
  hold fewer questions than the states have dimensions.
- Every group is sampled with the same number of questions from each subject, the
  smallest number any group has there, so the groups differ neither in size nor in
  subject mix. Grids are averaged over repeated draws.

Test: the labels same-wrong and different-wrong are shuffled among the both-wrong
questions of each subject, and the difference between the two grids is recomputed.
The p-values are two-sided. The per-layer-pair ones are not corrected for the number
of layer pairs; the summary adds one that is, comparing the largest standardised
difference of any layer pair with the largest in each shuffle.

Index 0 of the saved hidden states, the embedding output, is left out: the last prompt
token is always ":", so that state is the same for every prompt. Grid row i is layer
i + 1 of the first model and column j is layer j + 1 of the second.

Output: <out>.npz holds, for each version, a grid per group, the same-wrong minus
different-wrong difference, its shuffled versions and p-values. <out>.json holds the
settings, the counts and a short summary.

Usage:
    python scripts/cka_grid.py --out results/cka/gemma_qwen2.5_plurality \
        google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mmlu import result_path  # noqa: E402

GROUPS = ["both_correct", "same_wrong", "different_wrong", "one_correct"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def u_centered(gram):
    """U-centred Gram matrices (layers, n, n).

    The inner product of two U-centred matrices, divided by n(n-3), is the unbiased
    HSIC estimator of Song et al. (2012).
    """
    n = gram.shape[-1]
    k = gram.clone()
    k.diagonal(dim1=-2, dim2=-1).zero_()
    k = (k - k.sum(-1, keepdim=True) / (n - 2) - k.sum(-2, keepdim=True) / (n - 2)
         + k.sum((-2, -1), keepdim=True) / ((n - 1) * (n - 2)))
    k.diagonal(dim1=-2, dim2=-1).zero_()
    return k


def cka_from_grams(ka, kb):
    """Debiased linear CKA between every layer of ka (layers_a, n, n) and of kb (layers_b, n, n).

    ka and kb are Gram matrices of the uncentred states of the same n questions.
    """
    def unit(k):
        # Centring the Gram matrix on both sides equals centring the features.
        k = k - k.mean(-1, keepdim=True) - k.mean(-2, keepdim=True) + k.mean((-2, -1), keepdim=True)
        k = u_centered(k).flatten(1)
        return k / k.norm(dim=1, keepdim=True)
    return (unit(ka) @ unit(kb).T).cpu().numpy()


def grams(states, rows):
    """Gram matrix of every layer for the given questions: states is (layers, questions, width)."""
    out = []
    for layer in states:
        x = torch.as_tensor(layer[rows], device=DEVICE, dtype=torch.float64)
        out.append(x @ x.T)
    return torch.stack(out)


def mean_grid(ka, kb, draws):
    """CKA grid averaged over draws; each draw indexes the questions the Gram matrices cover."""
    grids = []
    for d in draws:
        d = torch.as_tensor(d, device=ka.device)
        grids.append(cka_from_grams(ka[:, d[:, None], d], kb[:, d[:, None], d]))
    return np.mean(grids, axis=0)


def per_subject_quota(labels, subject, groups):
    """For each subject, the smallest number of questions any of the groups has there."""
    return {s: min(int(((labels == g) & (subject == s)).sum()) for g in groups) for s in np.unique(subject)}


def matched_draw(labels, subject, group, quota, rng):
    """Question indices of one group holding quota[s] questions from every subject s."""
    picks = [rng.choice(np.where((labels == group) & (subject == s))[0], size=k, replace=False)
             for s, k in quota.items() if k]
    return np.sort(np.concatenate(picks))


def load_states(mmlu, model, subjects):
    """(layers, questions, width) float32: last-token states averaged over the four orderings."""
    parts = []
    for s in subjects:
        with np.load(result_path(mmlu, s, model)) as npz:
            n = len(npz["answer"])
            assert (npz["question"] == np.repeat(np.arange(n), 4)).all(), (model, s)
            hidden = npz["hidden"][:, 1:]
        parts.append(hidden.reshape(n, 4, *hidden.shape[1:]).mean(axis=1))
    return np.ascontiguousarray(np.concatenate(parts).transpose(1, 0, 2))


def adjust(states, subject):
    """Subtract each subject's mean state, then scale every dimension to unit variance. In place."""
    for s in np.unique(subject):
        rows = subject == s
        states[:, rows] -= states[:, rows].mean(axis=1, keepdims=True)
    scale = states.std(axis=1, keepdims=True)
    states /= np.where(scale > 0, scale, 1.0)


def compare(xa, xb, labels, subject, repeats, permutations, seed):
    """Grids per group, and the shuffled-label test of same-wrong minus different-wrong."""
    rng = np.random.default_rng(seed)
    quota = per_subject_quota(labels, subject, GROUPS)
    out = {}
    for g in GROUPS:
        if g in ("same_wrong", "different_wrong"):
            continue
        draws = [matched_draw(labels, subject, g, quota, rng) for _ in range(repeats)]
        pool = np.unique(np.concatenate(draws))
        ka, kb = grams(xa, pool), grams(xb, pool)
        out[g] = mean_grid(ka, kb, [np.searchsorted(pool, d) for d in draws])
        del ka, kb

    pool = np.where(np.isin(labels, ["same_wrong", "different_wrong"]))[0]
    ka, kb = grams(xa, pool), grams(xb, pool)
    pool_labels, pool_subject = labels[pool], subject[pool]

    def pair_of_grids(lab):
        return [mean_grid(ka, kb, [matched_draw(lab, pool_subject, g, quota, rng) for _ in range(repeats)])
                for g in ("same_wrong", "different_wrong")]

    out["same_wrong"], out["different_wrong"] = pair_of_grids(pool_labels)
    out["difference"] = out["same_wrong"] - out["different_wrong"]
    null = np.empty((permutations, *out["difference"].shape), dtype=np.float32)
    for p in range(permutations):
        lab = pool_labels.copy()
        for s in np.unique(pool_subject):
            rows = pool_subject == s
            lab[rows] = rng.permutation(lab[rows])
        sw, dw = pair_of_grids(lab)
        null[p] = sw - dw
    out["null"] = null
    out["p"] = (1 + (np.abs(null) >= np.abs(out["difference"])).sum(axis=0)) / (1 + permutations)
    return out, int(sum(quota.values()))


def summary(result, permutations):
    """Averages over the whole grid, and over the layer pairs at the same relative depth."""
    la, lb = result["difference"].shape
    diagonal = (np.arange(la), np.rint(np.arange(la) * (lb - 1) / (la - 1)).astype(int))
    out = {}
    for name, cells in (("whole_grid", np.nonzero(np.ones((la, lb)))), ("same_relative_depth", diagonal)):
        observed = float(result["difference"][cells].mean())
        null = result["null"][:, cells[0], cells[1]].mean(axis=1)
        out[name] = {**{g: float(result[g][cells].mean()) for g in GROUPS},
                     "same_minus_different": observed,
                     "shuffled_sd": float(null.std()),
                     "p": float((1 + (np.abs(null) >= abs(observed)).sum()) / (1 + permutations))}
    mean, sd = result["null"].mean(axis=0), result["null"].std(axis=0)
    z = (result["difference"] - mean) / sd
    shuffled_largest = np.abs((result["null"] - mean) / sd).max(axis=(1, 2))
    i, j = np.unravel_index(np.abs(z).argmax(), z.shape)
    out["largest_layer_pair"] = {"layers": [int(i) + 1, int(j) + 1],
                                 "same_minus_different": float(result["difference"][i, j]),
                                 "standardised": float(z[i, j]),
                                 "p": float((1 + (shuffled_largest >= abs(z[i, j])).sum()) / (1 + permutations))}
    out["layer_pairs_with_p_below_0.05"] = int((result["p"] < 0.05).sum())
    out["layer_pairs"] = la * lb
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs=2, help="two Hugging Face model ids, in the order used in the answers table")
    parser.add_argument("--mmlu", type=Path, default=Path("results/mmlu"), help="folder written by score_mmlu.py")
    parser.add_argument("--answers", type=Path, default=Path("results/mmlu/answers.csv"),
                        help="table written by export_answers.py")
    parser.add_argument("--rule", choices=["plurality", "majority"], default="plurality")
    parser.add_argument("--exclude", nargs="*", default=["moral_scenarios"],
                        help="subjects to leave out; moral scenarios reuses the same four options in every question")
    parser.add_argument("--repeats", type=int, default=5, help="draws averaged per grid")
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = parser.parse_args()

    names = [m.split("/")[-1] for m in args.models]
    column = f"{names[0]}_vs_{names[1]}_{args.rule}"
    with open(args.answers, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["subject"] not in args.exclude]
    subjects = sorted({r["subject"] for r in rows})
    group_of = {(r["subject"], int(r["question_index"])): r[column] for r in rows}

    states = [load_states(args.mmlu, m, subjects) for m in args.models]
    subject, labels = [], []
    for s in subjects:
        n = sum(1 for key in group_of if key[0] == s)
        subject += [s] * n
        labels += [group_of[(s, q)] for q in range(n)]
    subject, labels = np.array(subject), np.array(labels)
    assert len(labels) == states[0].shape[1] == states[1].shape[1]
    print(f"{len(labels)} questions, {len(subjects)} subjects; states {[x.shape for x in states]}", flush=True)

    arrays, report = {}, {
        "models": args.models, "rule": args.rule, "excluded_subjects": args.exclude,
        "repeats": args.repeats, "permutations": args.permutations, "seed": args.seed,
        "questions_per_group_available": {g: int((labels == g).sum()) for g in GROUPS},
    }
    for version in ("plain", "adjusted"):
        if version == "adjusted":
            for x in states:
                adjust(x, subject)
        result, per_draw = compare(states[0], states[1], labels, subject, args.repeats, args.permutations, args.seed)
        arrays.update({f"{version}_{k}": v for k, v in result.items()})
        report["questions_per_group_per_draw"] = per_draw
        report[version] = summary(result, args.permutations)
        print(version, json.dumps(report[version]), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f"{args.out}.npz", **arrays)
    Path(f"{args.out}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}.npz and {args.out}.json")


if __name__ == "__main__":
    main()
