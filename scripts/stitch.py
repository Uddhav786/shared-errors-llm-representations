"""Probing and probe stitching between two language models on MMLU.

The question: when two models make the same mistake, do they hold it internally in the
same way? Three stages, each saving its results under <root>/analysis:

1. probes: at every layer of each model, a linear probe reads the letter the model
   picks (A-D) from the hidden state at the final prompt token. 5-fold cross-validation
   over questions: all 4 option rotations of a question stay in one fold, folds are
   balanced by subject, and the L2 penalty is chosen inside each fold's training rows.
   Baselines: the majority letter, the majority letter per subject, a logit lens (the
   model's own final norm and unembedding applied to the intermediate layer), and a
   probe trained on shuffled labels.

2. translate: for layer pairs at the same relative depth, a ridge translator maps one
   model's hidden states to the other's. It is fitted only on generic Wikipedia text
   (scripts/stitch_generic.py), never on MMLU, with cross-validation grouped by article.
   The main translator is fitted on Wikipedia snippets that end in "\nAnswer:", read
   at that final ":" (results/stitch/generic_answer): the same token MMLU states sit
   on, so rows differ only in the text before it. A translator fitted at mid-text
   positions ("mid_text", results/stitch/generic) is reported as a variant; there rows
   differ mainly in which token they sit on, and it does not transfer to MMLU.
   The other model's probe then reads the translated state ("stitching"), within the
   same fold, so no question is used both to train a probe and to score it.
   Generic text and MMLU prompts have very different mean states (one Gemma dimension
   alone differs by tens of thousands), so MMLU states are centred on their own
   training-fold mean before translation and the translated state is read relative to
   the target's MMLU mean ("re-centred", the main variant). Other variants: no
   re-centring; full MMLU standardisation; and, at the bands, a translator fitted on
   MMLU training-fold prompts of questions both models get right (never on wrong-answer
   questions). Floor: the main variant with a translator fitted on shuffled rows.

3. analyze: tables per question group, the two main tests, CKA, MMLU-Redux, and the
   high-school computer science subject on its own. Writes summary.json.

Main tests. A translated state that carries only the question's content makes the
target probe output the target model's own choice. Where both models pick the same
letter, that also equals the source model's choice, so raw stitched accuracy is high
wherever the models agree, whatever happens inside them. The tests therefore:

- use only prompts where both models are wrong, and compare questions on which the two
  models make the same mistake with questions on which they make different mistakes;
- take each prompt's group from the other three rotations of its question, so the
  group is not defined by the very prompt being scored;
- split prompts by whether the two models pick the same letter on that prompt:
  A (same letter): the outcome is stitched correctness minus the target probe's
    correctness on the target's own state (what translation keeps, beyond the target's
    own readout), within strata of the target probe's own correctness and quintiles of
    each model's confidence;
  B (different letters): the outcome is "stitched output follows the source's letter"
    minus "follows the target's letter", within strata of confidence quintiles;
- leave out moral scenarios, whose four options are the same templates for every
  question.
Inference: a two-stage bootstrap (subjects, then questions) and a permutation test that
shuffles group labels among questions of the same subject; Holm over the 12 tests
(2 tests x 3 bands x 2 directions). All other contrasts are reported unadjusted.

Usage (the probe and translate stages can be split over several processes sharing
one GPU with --worker i --workers n; each job writes its own file and finished jobs are
skipped, so a stage can be resumed):
    python scripts/stitch.py probes [--worker i --workers n]
    python scripts/stitch.py merge-probes
    python scripts/stitch.py translate [--worker i --workers n]
    python scripts/stitch.py merge-translate
    python scripts/stitch.py grid [--worker i --workers n]   (optional layer x layer grid)
    python scripts/stitch.py merge-grid
    python scripts/stitch.py analyze
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stitch_lib as sl  # noqa: E402

MODELS = ["google/gemma-3-4b-pt", "Qwen/Qwen2.5-1.5B"]
SHORT = ["gemma", "qwen"]
N_FOLDS = 5
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1]
ALPHAS = [1e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6]
EXCLUDE = "moral_scenarios"
SEED = 0
N_BINS = 5
DIRECTIONS = ((0, 1), (1, 0))


def key(m):
    return m.replace("/", "__")


def direction_name(src, tgt):
    return f"{SHORT[src]}->{SHORT[tgt]}"


def make_folds(subject, qid, n_folds=N_FOLDS, seed=SEED):
    """Fold of every prompt: all prompts of a question in one fold, folds balanced by subject."""
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(qid), dtype=int)
    for f, (_, te) in enumerate(splitter.split(np.zeros(len(qid)), subject, qid)):
        fold[te] = f
    return fold


class Data:
    def __init__(self, root):
        self.root = root
        self.meta = pd.read_csv(root / "mmlu" / "prompts.csv")
        self.n_states = [len(list((root / "mmlu" / key(m)).glob("layer_*.npy"))) for m in MODELS]
        self.n_layers = [n - 1 for n in self.n_states]  # blocks; index L is after the final norm
        self.generic_rows = {src: pd.read_csv(root / src / "rows.csv") for src in ("generic_answer", "generic")}
        self.fold = make_folds(self.meta["subject"].to_numpy(), self.meta["qid"].to_numpy())

    def mmlu(self, j, k):
        return np.load(self.root / "mmlu" / key(MODELS[j]) / f"layer_{k}.npy", mmap_mode="r")

    def generic(self, j, k, source="generic_answer"):
        return np.load(self.root / source / key(MODELS[j]) / f"layer_{k}.npy", mmap_mode="r")

    def letters(self, j):
        return self.meta[f"letter_{j}"].to_numpy()

    def letter_features(self):
        """One-hot letters of both models and their letter probabilities, per prompt."""
        m = self.meta
        cols = [np.eye(4)[m[f"letter_{j}"].to_numpy()] for j in (0, 1)]
        cols += [m[[f"p{L}_{j}" for L in "ABCD"]].to_numpy() for j in (0, 1)]
        return np.concatenate(cols, 1)

    def lens(self, j):
        with np.load(self.root / "generic" / "lens" / f"{key(MODELS[j])}.npz") as z:
            return {k: z[k] for k in z.files}

    def bands(self):
        Lg, Lq = self.n_layers
        return {b: (sl.band_layers(Lg)[b], sl.band_layers(Lq)[b]) for b in ("early", "middle", "late")}


# --------------------------------------------------------------------------- stage 1

def lens_logits(h, params):
    h = torch.as_tensor(np.asarray(h), device=sl.DEVICE, dtype=torch.float64)
    normed = h / torch.sqrt((h ** 2).mean(1, keepdim=True) + float(params["eps"]))
    w = torch.as_tensor(params["norm_weight"], device=sl.DEVICE, dtype=torch.float64)
    scale = 1.0 + w if bool(params["offset_one"]) else w
    unembed = torch.as_tensor(params["unembed"], device=sl.DEVICE, dtype=torch.float64)
    return ((normed * scale) @ unembed.T).cpu().numpy()


def run_probes(data, out, worker=0, n_workers=1):
    """Fit probes for this worker's share of (model, layer) jobs; one file per layer, skipped if present."""
    meta = data.meta
    qid = meta["qid"].to_numpy()
    correct_letter = (meta["answer"].to_numpy() - meta["rotation"].to_numpy()) % 4
    jobs = [(j, k) for j in range(len(MODELS)) for k in range(data.n_states[j])]
    (out / "probe_layers").mkdir(exist_ok=True)
    for j, k in jobs[worker::n_workers]:
        path = out / "probe_layers" / f"{SHORT[j]}_{k}.pt"
        if path.exists():
            continue
        y = data.letters(j)
        wrong = meta[f"correct_{j}"].to_numpy() == 0
        L = data.n_layers[j]
        bands = sl.band_layers(L)
        params = data.lens(j)
        probes, oof = {}, {}
        h = np.asarray(data.mmlu(j, k))
        pred = np.zeros((len(y), 4), dtype=np.float32)
        shuffled = np.zeros(len(y), dtype=int)
        probes[k], lams = [], []
        for f in range(N_FOLDS):
            tr, te = data.fold != f, data.fold == f
            scaler = sl.Standardizer(h[tr])
            ztr, zte = scaler(h[tr]), scaler(h[te])
            lam, _ = sl.choose_lambda(ztr, y[tr], qid[tr], LAMBDAS, seed=SEED + f)
            lams.append(lam)
            probe = sl.fit_probe(ztr, y[tr], lam)
            pred[te] = torch.softmax(sl.probe_logits(zte, probe), 1).cpu().numpy()
            probes[k].append({"W": probe[0].cpu(), "b": probe[1].cpu(),
                              "mean": scaler.mean.cpu(), "std": scaler.std.cpu()})
            if k in bands.values():
                sh = sl.fit_probe(ztr, np.random.default_rng(SEED + f).permutation(y[tr]), lam)
                shuffled[te] = sl.probe_logits(zte, sh).argmax(1).cpu().numpy()
            del ztr, zte
        letter = pred.argmax(1)
        if k < L:
            lens_pred = lens_logits(h, params).argmax(1)
        else:  # already after the final norm
            lens_pred = (h.astype(np.float64) @ params["unembed"].T.astype(np.float64)).argmax(1)
        row = {"layer": k, "relative_depth": k / L, "lambda_per_fold": lams,
               "probe_acc": float((letter == y).mean()),
               "probe_acc_wrong_prompts": float((letter[wrong] == y[wrong]).mean()),
               "probe_says_correct_letter_on_wrong_prompts": float((letter[wrong] == correct_letter[wrong]).mean()),
               "logit_lens_acc": float((lens_pred == y).mean())}
        if k in bands.values():
            row["shuffled_label_probe_acc"] = float((shuffled == y).mean())
        torch.save({"row": row, "probes": probes[k], "oof": pred}, path)
        print(f"{SHORT[j]} layer {k}: probe {row['probe_acc']:.3f}, lens {row['logit_lens_acc']:.3f}, "
              f"lambda {lams}", flush=True)
        del h
        torch.cuda.empty_cache()


def merge_probes(data, out):
    """Combine the per-layer probe files into one summary and one tensor file per model."""
    meta = data.meta
    subj = meta["subject"].to_numpy()
    for j, m in enumerate(MODELS):
        y = data.letters(j)
        L = data.n_layers[j]
        layers, probes, oof = [], {}, {}
        for k in range(data.n_states[j]):
            d = torch.load(out / "probe_layers" / f"{SHORT[j]}_{k}.pt", weights_only=False)
            layers.append(d["row"])
            probes[k] = d["probes"]
            oof[k] = d["oof"]
        bands = sl.band_layers(L)
        maj, subj_maj = np.zeros(len(y), bool), np.zeros(len(y), bool)
        for f in range(N_FOLDS):
            tr, te = data.fold != f, data.fold == f
            maj[te] = y[te] == np.bincount(y[tr], minlength=4).argmax()
            table = pd.Series(y[tr]).groupby(subj[tr]).agg(lambda s: s.value_counts().idxmax())
            subj_maj[te] = y[te] == table.loc[subj[te]].to_numpy()
        summary = {"model": m, "blocks": L, "bands": bands, "layers": layers,
                   "majority_letter_acc": float(maj.mean()), "subject_majority_letter_acc": float(subj_maj.mean()),
                   "letter_share": [float((y == i).mean()) for i in range(4)]}
        (out / f"probes_{SHORT[j]}.json").write_text(json.dumps(summary, indent=2))
        torch.save({"probes": probes, "oof": oof, "fold": data.fold}, out / f"probes_{SHORT[j]}.pt")


# --------------------------------------------------------------------------- stage 2

def layer_pairs(data):
    """(gemma layer, qwen layer) at matched relative depth, for every qwen block 1..L-1."""
    Lg, Lq = data.n_layers
    pairs = [(sl.matched_layer(kq, Lq, Lg), kq) for kq in range(1, Lq)]
    assert all(b in pairs for b in data.bands().values())
    return pairs


def to_device(x):
    return torch.as_tensor(np.asarray(x), device=sl.DEVICE, dtype=torch.float64)


def stitch_direction(data, src, tgt, k_src, k_tgt, probes_tgt, probes_src, at_band, groups_q):
    """Fit the generic translators src -> tgt at these layers and stitch on MMLU, per fold."""
    fits = {}
    for source in ("generic_answer", "generic"):
        article = data.generic_rows[source]["article"].to_numpy()
        gx, gy = np.asarray(data.generic(src, k_src, source)), np.asarray(data.generic(tgt, k_tgt, source))
        fits[source] = sl.fit_translator(gx, gy, article, ALPHAS, seed=SEED)
        if source == "generic_answer":
            perm = np.random.default_rng(SEED).permutation(len(gy))
            tr = fits[source]
            W_floor = sl.Ridge(tr["sx"](gx).double(), tr["sy"](gy[perm]).double()).weights(tr["alpha"]).float()
        del gx, gy
    tr, mid = fits["generic_answer"], fits["generic"]

    hs, ht = np.asarray(data.mmlu(src, k_src)), np.asarray(data.mmlu(tgt, k_tgt))
    n = len(hs)
    variants = ["stitch", "floor", "mid_text", "mmlu_std", "no_recentre"] + (["in_domain"] if at_band else [])
    res = {v: np.zeros(n, dtype=int) for v in variants}
    sse = {v: 0.0 for v in variants}
    sst = 0.0
    probs = np.zeros((n, 4), dtype=np.float32)
    cos, cos_resid = np.zeros(n), np.zeros(n)
    features = data.letter_features()
    qid = data.meta["qid"].to_numpy()
    both_correct = np.array([groups_q[q] == "both_correct" for q in qid])
    sx_std, sy_std = tr["sx"].std, tr["sy"].std  # main translator's generic scales
    for f in range(N_FOLDS):
        trn, te = data.fold != f, data.fold == f
        ps, pt = probes_src[k_src][f], probes_tgt[k_tgt][f]
        mu_s, sd_s = ps["mean"].to(sl.DEVICE), ps["std"].to(sl.DEVICE)
        mu_t, sd_t = pt["mean"].to(sl.DEVICE), pt["std"].to(sl.DEVICE)
        probe_t = (pt["W"].to(sl.DEVICE), pt["b"].to(sl.DEVICE))
        hs_te, ht_te = to_device(hs[te]), to_device(ht[te])
        zt = ((ht_te - mu_t) / sd_t)  # target in its probe's units

        def read(z_probe):
            return sl.probe_logits(z_probe.float(), probe_t)

        def recentred(W, fit=tr):
            # centre on the MMLU training-fold mean, scale as on generic text, translate,
            # undo the generic target scale, then express in the probe's units
            z = ((hs_te - mu_s) / fit["sx"].std) @ W.double()
            return z * fit["sy"].std / sd_t

        preds = {"stitch": recentred(tr["W"]), "floor": recentred(W_floor), "mid_text": recentred(mid["W"], mid),
                 "mmlu_std": ((hs_te - mu_s) / sd_s) @ tr["W"].double(),
                 "no_recentre": (tr["sy"].inverse(tr["sx"](hs_te) @ tr["W"]) - mu_t) / sd_t}
        if at_band:
            fit = trn & both_correct
            zs_fit = (to_device(hs[fit]) - mu_s) / sd_s
            zt_fit = (to_device(ht[fit]) - mu_t) / sd_t
            in_dom = sl.fit_translator(zs_fit.cpu().numpy(), zt_fit.cpu().numpy(), qid[fit], ALPHAS, seed=SEED)
            preds["in_domain"] = in_dom["sy"].inverse(in_dom["sx"](((hs_te - mu_s) / sd_s).cpu().numpy()) @ in_dom["W"])
            del zs_fit, zt_fit
        for v, z in preds.items():
            logits = read(z)
            res[v][te] = logits.argmax(1).cpu().numpy()
            sse[v] += float(((z - zt) ** 2).sum())
            if v == "stitch":
                probs[te] = torch.softmax(logits, 1).cpu().numpy()
        sst += float(((zt - zt.mean(0)) ** 2).sum())
        if at_band:
            zhat = preds["stitch"]
            cos[te] = torch.nn.functional.cosine_similarity(zhat, zt, dim=1).cpu().numpy()
            # Alignment after removing everything linearly predictable from both models'
            # letters and letter probabilities (fitted on the training fold).
            sub = np.where(trn)[0][::4]
            zt_tr = (to_device(ht[sub]) - mu_t) / sd_t
            zhat_tr = (((to_device(hs[sub]) - mu_s) / sx_std) @ tr["W"].double()) * sy_std / sd_t
            r_t = sl.residualise(zt_tr, features[sub], zt, features[te])
            r_h = sl.residualise(zhat_tr, features[sub], zhat, features[te])
            cos_resid[te] = torch.nn.functional.cosine_similarity(r_h, r_t, dim=1).cpu().numpy()
            del zt_tr, zhat_tr, r_t, r_h
        del hs_te, ht_te, zt, preds
    torch.cuda.empty_cache()
    info = {"alpha": tr["alpha"], "generic_cv_r2": float(max(tr["cv_r2"])),
            "mid_text_alpha": mid["alpha"], "mid_text_generic_cv_r2": float(max(mid["cv_r2"])),
            **{f"mmlu_r2_{v}": 1 - sse[v] / sst for v in variants}}
    extra = {"probs": probs, "cos": cos, "cos_resid": cos_resid} if at_band else {}
    return info, res, extra


def run_translate(data, out, worker=0, n_workers=1):
    """Stitch this worker's share of (layer pair, direction) jobs; one file per job, skipped if present."""
    probes = [torch.load(out / f"probes_{s}.pt", weights_only=False)["probes"] for s in SHORT]
    bands = list(data.bands().values())
    groups_q = sl.question_groups(data.meta, "plurality")
    (out / "stitch_jobs").mkdir(exist_ok=True)
    jobs = [(kg, kq, src, tgt) for kg, kq in layer_pairs(data) for src, tgt in DIRECTIONS]
    # band jobs are the slowest (extra variants); spread them across workers first
    jobs.sort(key=lambda j: (j[0], j[1]) not in bands)
    for kg, kq, src, tgt in jobs[worker::n_workers]:
        path = out / "stitch_jobs" / f"{direction_name(src, tgt).replace('->', '_to_')}_{kg}_{kq}.pt"
        if path.exists():
            continue
        ks, kt = (kg, kq) if src == 0 else (kq, kg)
        info, res, extra = stitch_direction(data, src, tgt, ks, kt, probes[tgt], probes[src],
                                            (kg, kq) in bands, groups_q)
        name = direction_name(src, tgt)
        ls, lt = data.letters(src), data.letters(tgt)
        dis = ls != lt
        row = {"direction": name, "layer_gemma": kg, "layer_qwen": kq, "relative_depth": kq / data.n_layers[1],
               **info,
               **{f"acc_{v}": float((p == ls).mean()) for v, p in res.items()},
               "stitch_follows_target": float((res["stitch"] == lt).mean()),
               "disagree_follow_source": float((res["stitch"][dis] == ls[dis]).mean()),
               "disagree_follow_target": float((res["stitch"][dis] == lt[dis]).mean()),
               "disagree_floor_follow_source": float((res["floor"][dis] == ls[dis]).mean()),
               "disagree_floor_follow_target": float((res["floor"][dis] == lt[dis]).mean())}
        torch.save({"row": row, "key": f"{name}|{kg}|{kq}", "per_prompt": {**res, **extra}}, path)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


def merge_translate(data, out):
    rows, per_prompt = [], {}
    for kg, kq in layer_pairs(data):
        for src, tgt in DIRECTIONS:
            d = torch.load(out / "stitch_jobs" / f"{direction_name(src, tgt).replace('->', '_to_')}_{kg}_{kq}.pt",
                           weights_only=False)
            rows.append(d["row"])
            per_prompt[d["key"]] = d["per_prompt"]
    (out / "translate.json").write_text(json.dumps(rows, indent=2))
    torch.save(per_prompt, out / "stitch_prompts.pt")


def grid_job(data, src, tgt, k_src, k_tgt, probes_tgt):
    """Main-variant stitching only, for one layer pair of the layer x layer grid."""
    article = data.generic_rows["generic_answer"]["article"].to_numpy()
    tr = sl.fit_translator(np.asarray(data.generic(src, k_src)), np.asarray(data.generic(tgt, k_tgt)),
                           article, ALPHAS, seed=SEED)
    hs, ht = np.asarray(data.mmlu(src, k_src)), np.asarray(data.mmlu(tgt, k_tgt))
    pred = np.zeros(len(hs), dtype=int)
    sse = sst = 0.0
    for f in range(N_FOLDS):
        te = data.fold == f
        pt = probes_tgt[k_tgt][f]
        mu_s = torch.as_tensor(hs[data.fold != f].mean(0), device=sl.DEVICE, dtype=torch.float64)
        mu_t, sd_t = pt["mean"].to(sl.DEVICE), pt["std"].to(sl.DEVICE)
        z = ((to_device(hs[te]) - mu_s) / tr["sx"].std) @ tr["W"].double() * tr["sy"].std / sd_t
        zt = (to_device(ht[te]) - mu_t) / sd_t
        pred[te] = sl.probe_logits(z.float(), (pt["W"].to(sl.DEVICE), pt["b"].to(sl.DEVICE))).argmax(1).cpu().numpy()
        sse += float(((z - zt) ** 2).sum())
        sst += float(((zt - zt.mean(0)) ** 2).sum())
    ls, lt = data.letters(src), data.letters(tgt)
    dis = ls != lt
    return {"direction": direction_name(src, tgt), "layer_source": k_src, "layer_target": k_tgt,
            "generic_cv_r2": float(max(tr["cv_r2"])), "mmlu_r2": 1 - sse / sst,
            "acc": float((pred == ls).mean()), "follows_target": float((pred == lt).mean()),
            "disagree_follow_source": float((pred[dis] == ls[dis]).mean()),
            "disagree_follow_target": float((pred[dis] == lt[dis]).mean())}


def grid_layers(data):
    return [list(range(1, data.n_layers[j], 2)) for j in (0, 1)]


def run_grid(data, out, worker=0, n_workers=1):
    """Stitching for every (gemma layer, qwen layer) pair on a grid of every second layer, both directions."""
    probes = [torch.load(out / f"probes_{s}.pt", weights_only=False)["probes"] for s in SHORT]
    gl, ql = grid_layers(data)
    (out / "grid_jobs").mkdir(exist_ok=True)
    jobs = [(kg, kq, src, tgt) for kg in gl for kq in ql for src, tgt in DIRECTIONS]
    for kg, kq, src, tgt in jobs[worker::n_workers]:
        path = out / "grid_jobs" / f"{direction_name(src, tgt).replace('->', '_to_')}_{kg}_{kq}.json"
        if path.exists():
            continue
        ks, kt = (kg, kq) if src == 0 else (kq, kg)
        row = grid_job(data, src, tgt, ks, kt, probes[tgt])
        path.write_text(json.dumps(row))
        print(json.dumps(row), flush=True)


def merge_grid(data, out):
    gl, ql = grid_layers(data)
    rows = [json.loads((out / "grid_jobs" / f"{direction_name(src, tgt).replace('->', '_to_')}_{kg}_{kq}.json").read_text())
            for kg in gl for kq in ql for src, tgt in DIRECTIONS]
    (out / "grid.json").write_text(json.dumps(rows, indent=2))


# --------------------------------------------------------------------------- stage 3

def group_tables(data, per_prompt, oof):
    """Descriptive tables per question group (group from all 4 rotations)."""
    meta = data.meta
    qid, subj = meta["qid"].to_numpy(), meta["subject"].to_numpy()
    lt = [data.letters(0), data.letters(1)]
    agree = lt[0] == lt[1]
    tables = {}
    for rule in ("plurality", "majority"):
        groups_q = sl.question_groups(meta, rule)
        g = np.array([groups_q[q] for q in qid])
        for moral in ("excluded", "included"):
            keep = (subj != EXCLUDE) if moral == "excluded" else np.ones(len(g), bool)
            for band, (kg, kq) in data.bands().items():
                for src, tgt in DIRECTIONS:
                    name = direction_name(src, tgt)
                    res = per_prompt[f"{name}|{kg}|{kq}"]
                    ks, kt = (kg, kq) if src == 0 else (kq, kg)
                    own_t = oof[tgt][kt].argmax(1)
                    own_s = oof[src][ks].argmax(1)
                    for grp in ("both_correct", "same_wrong", "different_wrong", "one_correct"):
                        sel = keep & (g == grp)
                        if sel.sum() == 0:
                            continue
                        stitch = sl.cluster_bootstrap_mean(qid[sel], (res["stitch"] == lt[src])[sel].astype(float),
                                                           n_boot=1000)
                        floor = float((res["floor"][sel] == lt[src][sel]).mean())
                        content = float((own_t[sel] == lt[src][sel]).mean())
                        d = sel & ~agree
                        entry = {
                            "questions": stitch["questions"], "prompts": stitch["prompts"],
                            "stitch_acc": stitch,
                            "stitch_follows_target": float((res["stitch"][sel] == lt[tgt][sel]).mean()),
                            "floor": floor,
                            "target_probe_on_target": float((own_t[sel] == lt[tgt][sel]).mean()),
                            "source_probe_on_source": float((own_s[sel] == lt[src][sel]).mean()),
                            "content_baseline": content,
                            "letter_agreement": float(agree[sel].mean()),
                            "normalised_stitch": (stitch["mean"] - floor) / (content - floor) if content > floor else None,
                            "alignment_cos": float(res["cos"][sel].mean()),
                            "alignment_cos_letter_residual": float(res["cos_resid"][sel].mean()),
                            "disagree_prompts": int(d.sum()),
                        }
                        if d.sum():
                            entry.update({
                                "disagree_follow_source": float((res["stitch"][d] == lt[src][d]).mean()),
                                "disagree_follow_target": float((res["stitch"][d] == lt[tgt][d]).mean()),
                                "disagree_floor_follow_source": float((res["floor"][d] == lt[src][d]).mean()),
                                "disagree_floor_follow_target": float((res["floor"][d] == lt[tgt][d]).mean()),
                                "disagree_target_probe_follows_source": float((own_t[d] == lt[src][d]).mean())})
                        (tables.setdefault(rule, {}).setdefault(moral, {}).setdefault(band, {})
                         .setdefault(name, {}))[grp] = entry
    return tables


def main_tests(data, per_prompt, oof, labels, variant="stitch", exclude_moral=True, keep_q=None,
               n_boot=2000, n_perm=2000):
    """Tests A (same letter on the prompt) and B (different letters) for every band and direction."""
    meta = data.meta
    qid, subj = meta["qid"].to_numpy(), meta["subject"].to_numpy()
    lt = [data.letters(0), data.letters(1)]
    agree = lt[0] == lt[1]
    both_wrong = (meta["correct_0"].to_numpy() == 0) & (meta["correct_1"].to_numpy() == 0)
    base = both_wrong & np.isin(labels, ["same_wrong", "different_wrong"])
    if exclude_moral:
        base &= subj != EXCLUDE
    if keep_q is not None:
        base &= np.isin(qid, list(keep_q))
    margins = [meta[f"margin_{j}"].to_numpy() for j in (0, 1)]
    subject_of_q = dict(zip(qid, subj))
    results = []
    for test, sel in (("A_same_letter", base & agree), ("B_different_letters", base & ~agree)):
        bins = [sl.quantile_bins(mg, mg[sel], N_BINS) for mg in margins]
        for band, (kg, kq) in data.bands().items():
            for src, tgt in DIRECTIONS:
                name = direction_name(src, tgt)
                res = per_prompt[f"{name}|{kg}|{kq}"]
                pred = res[variant]
                kt = kq if tgt == 1 else kg
                own_t = oof[tgt][kt].argmax(1)
                if test == "A_same_letter":
                    y = (pred == lt[src]).astype(float) - (own_t == lt[src]).astype(float)
                    stratum = (own_t == lt[tgt]).astype(int) * N_BINS * N_BINS + bins[0] * N_BINS + bins[1]
                    n_strata = 2 * N_BINS * N_BINS
                else:
                    y = (pred == lt[src]).astype(float) - (pred == lt[tgt]).astype(float)
                    stratum = bins[0] * N_BINS + bins[1]
                    n_strata = N_BINS * N_BINS
                r = sl.group_contrast(qid[sel], labels[sel] == "same_wrong", stratum[sel], y[sel], subject_of_q,
                                      n_strata, n_boot=n_boot, n_perm=n_perm, seed=SEED)
                sw, dw = sel & (labels == "same_wrong"), sel & (labels == "different_wrong")
                r.update({"test": test, "band": band, "direction": name,
                          "same_wrong_mean": float(y[sw].mean()) if sw.any() else None,
                          "different_wrong_mean": float(y[dw].mean()) if dw.any() else None,
                          "unadjusted": float(y[sw].mean() - y[dw].mean()) if sw.any() and dw.any() else None,
                          "mean_margin_same_wrong": [float(m[sw].mean()) for m in margins] if sw.any() else None,
                          "mean_margin_different_wrong": [float(m[dw].mean()) for m in margins] if dw.any() else None})
                results.append(r)
    pvals = [r["p_permutation"] for r in results]
    finite = [i for i, p in enumerate(pvals) if p is not None]
    adjusted = sl.holm([pvals[i] for i in finite]) if finite else []
    for r in results:
        r["p_holm"] = None
    for i, a in zip(finite, adjusted):
        results[i]["p_holm"] = a
    return results


def alignment_tests(data, per_prompt, labels, outcome, n_boot=1000, n_perm=1000):
    """Same wrong vs different wrong on a per-prompt alignment score, both-wrong prompts."""
    meta = data.meta
    qid, subj = meta["qid"].to_numpy(), meta["subject"].to_numpy()
    lt = [data.letters(0), data.letters(1)]
    agree = (lt[0] == lt[1]).astype(int)
    both_wrong = (meta["correct_0"].to_numpy() == 0) & (meta["correct_1"].to_numpy() == 0)
    sel = both_wrong & np.isin(labels, ["same_wrong", "different_wrong"]) & (subj != EXCLUDE)
    margins = [meta[f"margin_{j}"].to_numpy() for j in (0, 1)]
    bins = [sl.quantile_bins(mg, mg[sel], N_BINS) for mg in margins]
    stratum = agree * N_BINS * N_BINS + bins[0] * N_BINS + bins[1]
    subject_of_q = dict(zip(qid, subj))
    out = []
    for band, (kg, kq) in data.bands().items():
        for src, tgt in DIRECTIONS:
            name = direction_name(src, tgt)
            y = per_prompt[f"{name}|{kg}|{kq}"][outcome]
            r = sl.group_contrast(qid[sel], labels[sel] == "same_wrong", stratum[sel], y[sel], subject_of_q,
                                  2 * N_BINS * N_BINS, n_boot=n_boot, n_perm=n_perm, seed=SEED)
            r.update({"band": band, "direction": name, "outcome": outcome,
                      "same_wrong_mean": float(y[sel & (labels == "same_wrong")].mean()),
                      "different_wrong_mean": float(y[sel & (labels == "different_wrong")].mean())})
            out.append(r)
    return out


def cka_test(data, n_perm=200, frac=0.8, repeats=10):
    """Debiased linear CKA, same wrong vs different wrong, on both-wrong prompts.

    States are z-scored per dimension (without it one Gemma dimension carries most of the
    variance) and residualised on both models' letters and letter probabilities, so a
    gap does not simply reflect that same-wrong prompts share output letters. Groups are
    subsampled to the same number of questions; the permutation test shuffles group labels
    among questions of the same subject. Raw-state CKA is reported for reference.
    """
    meta = data.meta
    qid, subj = meta["qid"].to_numpy(), meta["subject"].to_numpy()
    groups_q = sl.question_groups(meta, "plurality")
    g = np.array([groups_q[q] for q in qid])
    both_wrong = (meta["correct_0"].to_numpy() == 0) & (meta["correct_1"].to_numpy() == 0)
    sel = both_wrong & np.isin(g, ["same_wrong", "different_wrong"]) & (subj != EXCLUDE)
    rows = np.where(sel)[0]
    features = data.letter_features()[rows]
    q_rows = pd.Series(np.arange(len(rows))).groupby(qid[rows]).apply(np.array).to_dict()
    uq = np.array(sorted(q_rows))
    is_sw = np.array([groups_q[q] == "same_wrong" for q in uq])
    q_subj = np.array([dict(zip(qid, subj))[q] for q in uq])
    size = int(frac * min(is_sw.sum(), (~is_sw).sum()))
    rng = np.random.default_rng(SEED)

    def gap(xa, xb, labels):
        vals = {True: [], False: []}
        for lab in (True, False):
            pool = uq[labels == lab]
            for _ in range(repeats):
                qs = rng.choice(pool, size=size, replace=False)
                r = np.concatenate([q_rows[q] for q in qs])
                vals[lab].append(sl.debiased_cka(xa[r], xb[r]))
        return float(np.mean(vals[True])), float(np.mean(vals[False]))

    out = {"questions_per_sample": size, "repeats": repeats, "permutations": n_perm,
           "questions": [int(is_sw.sum()), int((~is_sw).sum())], "prompts": int(len(rows)), "bands": {}}
    for band, (kg, kq) in data.bands().items():
        raw = [np.asarray(data.mmlu(0, kg))[rows], np.asarray(data.mmlu(1, kq))[rows]]
        z = [sl.Standardizer(x)(x).double() for x in raw]
        resid = [sl.residualise(zi, features, zi, features).cpu().numpy() for zi in z]
        raw_sw, raw_dw = gap(raw[0], raw[1], is_sw)
        sw, dw = gap(resid[0], resid[1], is_sw)
        perm = []
        for p in range(n_perm):
            lab = is_sw.copy()
            for s in np.unique(q_subj):
                idx = np.where(q_subj == s)[0]
                lab[idx] = rng.permutation(is_sw[idx])
            a, b = gap(resid[0], resid[1], lab)
            perm.append(a - b)
        perm = np.array(perm)
        out["bands"][band] = {"raw": {"same_wrong": raw_sw, "different_wrong": raw_dw},
                              "residualised": {"same_wrong": sw, "different_wrong": dw, "difference": sw - dw,
                                               "p_permutation": float((1 + np.sum(np.abs(perm) >= abs(sw - dw)))
                                                                      / (1 + n_perm)),
                                               "null_sd": float(perm.std())}}
        print(f"cka {band}: {out['bands'][band]}", flush=True)
        del raw, z, resid
    return out


def hscs_subject(data, per_prompt, oof):
    """High-school computer science alone (the plan's original scope), read off the full run.

    Probes and translators are the full-run ones (each question scored out of fold), so
    this shows what 100 questions can and cannot resolve. No group contrast: there are
    too few wrong-answer questions. Intervals are given only for groups with at least 10
    questions.
    """
    meta = data.meta
    sel = (meta["subject"] == "high_school_computer_science").to_numpy()
    qid = meta["qid"].to_numpy()
    groups_q = sl.question_groups(meta, "plurality")
    g = np.array([groups_q[q] for q in qid])
    lt = [data.letters(0), data.letters(1)]
    out = {"questions": int(len(np.unique(qid[sel]))),
           "group_questions": {k: int(len(set(qid[sel & (g == k)]))) for k in
                               ("both_correct", "same_wrong", "different_wrong", "one_correct", "unstable")},
           "bands": {}}
    for band, (kg, kq) in data.bands().items():
        for src, tgt in DIRECTIONS:
            name = direction_name(src, tgt)
            res = per_prompt[f"{name}|{kg}|{kq}"]
            kt, ks = (kq, kg) if tgt == 1 else (kg, kq)
            row = {"source_probe_on_source": float((oof[src][ks].argmax(1)[sel] == lt[src][sel]).mean()),
                   "target_probe_on_target": float((oof[tgt][kt].argmax(1)[sel] == lt[tgt][sel]).mean()),
                   "stitch_acc": sl.cluster_bootstrap_mean(qid[sel], (res["stitch"] == lt[src])[sel].astype(float),
                                                           n_boot=1000)}
            for grp in ("both_correct", "same_wrong", "different_wrong"):
                m = sel & (g == grp)
                nq = len(set(qid[m]))
                acc = float((res["stitch"][m] == lt[src][m]).mean()) if m.any() else None
                row[grp] = {"questions": nq, "stitch_acc": acc,
                            "ci95": sl.cluster_bootstrap_mean(qid[m], (res["stitch"] == lt[src])[m].astype(float),
                                                              n_boot=1000)["ci95"] if nq >= 10 else None}
            out["bands"].setdefault(band, {})[name] = row
    return out


def redux_labels(data):
    """MMLU-Redux label per question it covers ('ok' or an error type), matched by question text and choices."""
    from datasets import load_dataset
    from score_mmlu import load_subject
    labels = {}
    meta = data.meta
    offsets = meta.groupby("subject")["qid"].min().to_dict()
    for s in sorted(meta["subject"].unique()):
        test, _ = load_subject(s)
        lookup = {}
        for i, r in enumerate(test):
            lookup.setdefault((r["question"].strip(), tuple(c.strip() for c in r["choices"])), []).append(i)
        red = load_dataset("edinburgh-dawg/mmlu-redux-2.0", s, split="test")
        for r in red:
            for i in lookup.get((r["question"].strip(), tuple(c.strip() for c in r["choices"])), []):
                q = offsets[s] + i
                # if a duplicated question is labelled twice, any error label wins
                if labels.get(q, "ok") == "ok":
                    labels[q] = r["error_type"]
    return labels


def run_analyze(data, out):
    per_prompt = torch.load(out / "stitch_prompts.pt", weights_only=False)
    oof = [torch.load(out / f"probes_{s}.pt", weights_only=False)["oof"] for s in SHORT]
    meta = data.meta
    qid, subj = meta["qid"].to_numpy(), meta["subject"].to_numpy()
    summary = {"models": MODELS, "bands": data.bands(), "folds": N_FOLDS, "prompts": len(meta)}

    counts = {}
    subj_q = meta.groupby("qid")["subject"].first()
    for rule in ("plurality", "majority"):
        gq = sl.question_groups(meta, rule)
        counts[rule] = {
            "all": pd.Series(gq).value_counts().to_dict(),
            "without_moral_scenarios": pd.Series({q: v for q, v in gq.items() if subj_q[q] != EXCLUDE}).value_counts().to_dict(),
            "moral_scenarios": pd.Series({q: v for q, v in gq.items() if subj_q[q] == EXCLUDE}).value_counts().to_dict()}
    loo = sl.leave_one_rotation_out_groups(meta)
    bw = (meta["correct_0"] == 0).to_numpy() & (meta["correct_1"] == 0).to_numpy()
    agree = meta["letter_0"].to_numpy() == meta["letter_1"].to_numpy()
    counts["leave_one_rotation_out_both_wrong_prompts"] = {
        g: {"same_letter": int((bw & agree & (loo == g) & (subj != EXCLUDE)).sum()),
            "different_letters": int((bw & ~agree & (loo == g) & (subj != EXCLUDE)).sum())}
        for g in ("same_wrong", "different_wrong")}
    summary["group_counts"] = counts
    print(json.dumps(counts), flush=True)

    print("tables", flush=True)
    summary["group_tables"] = group_tables(data, per_prompt, oof)
    print("main tests", flush=True)
    summary["main_tests"] = main_tests(data, per_prompt, oof, loo)
    for r in summary["main_tests"]:
        print({k: r[k] for k in ("test", "band", "direction", "estimate", "ci95", "p_permutation", "p_holm")}, flush=True)

    print("robustness", flush=True)
    plurality_q = sl.question_groups(meta, "plurality")
    full_plurality = np.array([plurality_q[q] for q in qid])
    rb = {}
    rb["labels_from_all_four_rotations"] = main_tests(data, per_prompt, oof, full_plurality, n_boot=1000, n_perm=1000)
    rb["with_moral_scenarios"] = main_tests(data, per_prompt, oof, loo, exclude_moral=False, n_boot=1000, n_perm=1000)
    for v in ("mid_text", "mmlu_std", "no_recentre", "in_domain"):
        rb[f"translator_{v}"] = main_tests(data, per_prompt, oof, loo, variant=v, n_boot=1000, n_perm=1000)
    rb["alignment_cos"] = alignment_tests(data, per_prompt, loo, "cos")
    rb["alignment_cos_letter_residual"] = alignment_tests(data, per_prompt, loo, "cos_resid")
    summary["robustness"] = rb

    print("redux", flush=True)
    redux = redux_labels(data)
    gq = sl.question_groups(meta, "plurality")
    by_group = {}
    for grp in ("both_correct", "same_wrong", "different_wrong", "one_correct"):
        qs = [q for q in redux if gq[q] == grp and subj_q[q] != EXCLUDE]
        bad = sum(redux[q] != "ok" for q in qs)
        by_group[grp] = {"covered": len(qs), "flagged": bad, "share_flagged": bad / len(qs) if qs else None}
    ok_q = {q for q, v in redux.items() if v == "ok"}
    summary["mmlu_redux"] = {"covered": len(redux), "flagged": sum(v != "ok" for v in redux.values()),
                             "by_group_without_moral_scenarios": by_group,
                             "main_tests_on_redux_ok_questions": main_tests(data, per_prompt, oof, loo, keep_q=ok_q,
                                                                            n_boot=1000, n_perm=1000)}
    print("cka", flush=True)
    summary["cka"] = cka_test(data)
    print("high-school CS", flush=True)
    summary["hscs"] = hscs_subject(data, per_prompt, oof)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["probes", "merge-probes", "translate", "merge-translate",
                                          "grid", "merge-grid", "analyze"])
    parser.add_argument("--root", type=Path, default=Path("results/stitch"))
    parser.add_argument("--worker", type=int, default=0, help="this process's index, for running several at once")
    parser.add_argument("--workers", type=int, default=1, help="number of processes sharing the stage")
    args = parser.parse_args()
    out = args.root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    data = Data(args.root)
    if args.stage in ("probes", "translate", "grid"):
        {"probes": run_probes, "translate": run_translate, "grid": run_grid}[args.stage](data, out, args.worker,
                                                                                         args.workers)
    else:
        {"merge-probes": merge_probes, "merge-translate": merge_translate, "merge-grid": merge_grid,
         "analyze": run_analyze}[args.stage](data, out)


if __name__ == "__main__":
    main()
