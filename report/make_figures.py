"""Draw the report's figures and collect the numbers it quotes.

Reads only result files kept in git and writes, next to this file:
    figures/cka.pdf         CKA grids for shared and different errors, and their difference
    figures/stitching.pdf   probe accuracy by depth, stitched accuracy by depth, the 12 tests
    figures/agreement.pdf   what predicts answer agreement: probes against outside predictors
    numbers.json            every number quoted in report.tex

Run report/agreement_checks.py first; its output feeds the agreement figure.

    python report/make_figures.py
"""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIGURES = HERE / "figures"
GEMMA, QWEN, QWEN3 = "gemma-3-4b-pt", "Qwen2.5-1.5B", "Qwen3-1.7B-Base"
GROUPS = ["both_correct", "same_wrong", "different_wrong", "one_correct", "unstable"]
EXAMPLE = ("conceptual_physics", "106")

INK, MUTED, GRID = "#1A1A1A", "#6B6B6B", "#D9D9D9"
C_GEMMA, C_QWEN, C_SHARED, C_NEUTRAL = "#5746D6", "#E9703C", "#A62B7B", "#8A8A8A"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def load_json(path):
    return json.loads((REPO / path).read_text())


# ----------------------------------------------------------------------------- numbers

def behaviour():
    with open(REPO / "results/mmlu/answers.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {"questions": len(rows), "subjects": len({r["subject"] for r in rows}), "prompts": 4 * len(rows),
           "moral_scenarios_questions": sum(r["subject"] == "moral_scenarios" for r in rows)}
    out["models"] = {}
    for m in (GEMMA, QWEN, QWEN3):
        right = sum(r[f"{m}_shift{i}"] == r["correct_answer"] for r in rows for i in range(4))
        all_four = sum(len({r[f"{m}_shift{i}"] for i in range(4)}) == 1 for r in rows)
        out["models"][m] = {
            "accuracy_over_prompts": right / (4 * len(rows)),
            "no_majority_answer": sum(r[f"{m}_majority"] == "" for r in rows),
            "no_plurality_answer": sum(r[f"{m}_plurality"] == "" for r in rows),
            "same_option_in_all_four_orderings": all_four / len(rows),
        }
    out["groups"] = {}
    for other in (QWEN, QWEN3):
        for rule in ("plurality", "majority"):
            column = f"{GEMMA}_vs_{other}_{rule}"
            for scope, kept in (("all", rows), ("without_moral_scenarios",
                                                [r for r in rows if r["subject"] != "moral_scenarios"])):
                counts = Counter(r[column] for r in kept)
                wrong = counts["same_wrong"] + counts["different_wrong"]
                out["groups"][f"{other}|{rule}|{scope}"] = {
                    **{g: counts[g] for g in GROUPS}, "questions": len(kept), "both_wrong": wrong,
                    "same_share_when_both_wrong": counts["same_wrong"] / wrong}
    kept = [r for r in rows if r["subject"] != "moral_scenarios"]
    out["same_option_in_all_four_orderings_without_moral_scenarios"] = {
        m: sum(len({r[f"{m}_shift{i}"] for i in range(4)}) == 1 for r in kept) / len(kept) for m in (GEMMA, QWEN, QWEN3)}
    # Every pair of models, moral scenarios left out: how often two wrong answers are the same option.
    rng = np.random.default_rng(0)
    out["pairs_without_moral_scenarios"] = {}
    for a, b in ((GEMMA, QWEN), (GEMMA, QWEN3), (QWEN, QWEN3)):
        for rule in ("plurality", "majority"):
            same = np.array([r[f"{a}_{rule}"] == r[f"{b}_{rule}"] for r in kept
                             if r[f"{a}_{rule}"] and r[f"{b}_{rule}"]
                             and r["correct_answer"] not in (r[f"{a}_{rule}"], r[f"{b}_{rule}"])], dtype=float)
            draws = [same[rng.integers(0, len(same), len(same))].mean() for _ in range(2000)]
            answered = [(r[f"{a}_{rule}"], r[f"{b}_{rule}"], r["correct_answer"]) for r in kept]
            out["pairs_without_moral_scenarios"][f"{a}|{b}|{rule}"] = {
                "both_correct": sum(x == y == c for x, y, c in answered),
                "same_wrong": int(same.sum()), "different_wrong": int(len(same) - same.sum()),
                "one_correct": sum(bool(x) and bool(y) and (x == c) != (y == c) for x, y, c in answered),
                "unstable": sum(not x or not y for x, y, c in answered),
                "same_share": float(same.mean()),
                "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
    # What the third model answers on the questions Gemma and Qwen2.5 both get wrong (plurality rule).
    out["third_model_on_both_wrong"] = {}
    for group in ("same_wrong", "different_wrong"):
        counts = Counter()
        for r in kept:
            if r[f"{GEMMA}_vs_{QWEN}_plurality"] != group:
                continue
            third, picked = r[f"{QWEN3}_plurality"], (r[f"{GEMMA}_plurality"], r[f"{QWEN}_plurality"])
            counts["no_answer" if not third else "correct" if third == r["correct_answer"]
                   else "gemma_and_qwen_option" if third == picked[0] == picked[1]
                   else "gemma_option" if third == picked[0] else "qwen_option" if third == picked[1]
                   else "another_wrong_option"] += 1
        out["third_model_on_both_wrong"][group] = {**counts, "questions": sum(counts.values())}
    # Seen from one model's side: on the questions it answers wrongly, what the other model answers (plurality rule).
    out["errors_repeated_by_other_model"] = {}
    for a, b in ((GEMMA, QWEN), (QWEN, GEMMA)):
        counts = Counter()
        for r in kept:
            mine, other = r[f"{a}_plurality"], r[f"{b}_plurality"]
            if mine and mine != r["correct_answer"]:
                counts["no_answer" if not other else "same_wrong_option" if other == mine
                       else "correct" if other == r["correct_answer"] else "another_wrong_option"] += 1
        errors = sum(counts.values())
        out["errors_repeated_by_other_model"][f"{a}|{b}"] = {
            **counts, "errors": errors, "same_share_of_all_errors": counts["same_wrong_option"] / errors,
            "same_share_where_other_answers": counts["same_wrong_option"] / (errors - counts["no_answer"])}
    example = next(r for r in rows if (r["subject"], r["question_index"]) == EXAMPLE)
    picks = {m: [example[f"{m}_shift{i}"] for i in range(4)] for m in (GEMMA, QWEN)}
    assert len(set(picks[GEMMA] + picks[QWEN])) == 1 and picks[GEMMA][0] != example["correct_answer"]
    out["example"] = {"subject": example["subject"], "question": example["question"],
                      "options": {x: example[f"option_{x}"] for x in "ABCD"},
                      "correct": example["correct_answer"], "both_models_pick": picks[GEMMA][0]}
    return out


def fisher_exact(a, b, c, d):
    """Two-sided Fisher exact p-value for the table [[a, b], [c, d]]."""
    n, row, col = a + b + c + d, a + b, a + c
    prob = lambda x: math.comb(row, x) * math.comb(n - row, col - x) / math.comb(n, col)
    return sum(prob(x) for x in range(max(0, col - (n - row)), min(row, col) + 1) if prob(x) <= prob(a) * (1 + 1e-9))


def ties():
    out = {}
    for line in (REPO / "results_summary/logs/export_answers.log").read_text().splitlines():
        name, _, rest = line.partition(" ")
        if name in (GEMMA, QWEN, QWEN3) and rest.startswith("{"):
            c = json.loads(rest)
            out[name] = {"prompts": c["prompts"], "tied": c["tied_in_saved"], "share_tied": c["tied_in_saved"] / c["prompts"],
                         "answers_changed": c["changed_where_tied"], "tied_after": c["tied_after"],
                         "letter_share": c["letter_share"]}
    return out


def cka():
    out = {}
    for name in ("gemma_qwen2.5_plurality", "gemma_qwen2.5_majority", "gemma_qwen3_plurality"):
        s = load_json(f"results/cka/{name}.json")
        out[name] = {"questions_per_group": s["questions_per_group_per_draw"], "permutations": s["permutations"],
                     "draws": s["repeats"], "available": s["questions_per_group_available"]}
        for version in ("adjusted", "plain"):
            v = s[version]
            out[name][version] = {
                "same_depth": {k: v["same_relative_depth"][k] for k in
                               ("both_correct", "same_wrong", "different_wrong", "one_correct", "same_minus_different", "p")},
                "whole_grid": {k: v["whole_grid"][k] for k in ("same_wrong", "different_wrong", "same_minus_different", "p")},
                "largest_layer_pair": v["largest_layer_pair"],
                "layer_pairs_uncorrected_p_below_0.05": v["layer_pairs_with_p_below_0.05"], "layer_pairs": v["layer_pairs"],
            }
    # Every run in more detail: the differences along the diagonal, and which layer pairs stay
    # significant when each is compared with the largest standardized difference of every shuffle
    # (the statistic scripts/cka_grid.py uses for its largest layer pair).
    for name in out:
        grids = np.load(REPO / f"results/cka/{name}.npz")
        for version in ("adjusted", "plain"):
            diff, null = grids[f"{version}_difference"], grids[f"{version}_null"]
            la, lb = diff.shape
            partner = np.rint(np.arange(la) * (lb - 1) / (la - 1)).astype(int)
            mean, sd = null.mean(0), null.std(0)
            largest = np.abs((null - mean) / sd).max(axis=(1, 2))
            corrected = (1 + (largest[:, None, None] >= np.abs((diff - mean) / sd)[None]).sum(0)) / (1 + len(largest))
            significant = corrected < 0.05
            uncorrected = grids[f"{version}_p"] < 0.05
            layer_g, layer_q = np.nonzero(significant)
            layer_g, layer_q = layer_g + 1, layer_q + 1
            out[name][version]["detail"] = {
                "same_depth_difference_by_gemma_layer": [float(diff[i, partner[i]]) for i in range(la)],
                "same_depth_uncorrected_p_by_gemma_layer": [float(grids[f"{version}_p"][i, partner[i]]) for i in range(la)],
                "same_depth_pairs_significant_after_correction": int(significant[np.arange(la), partner].sum()),
                "pairs_significant_after_correction": int(significant.sum()),
                "of_which_negative": int((significant & (diff < 0)).sum()),
                "smallest_corrected_p_where_same_wrong_is_higher": float(corrected[diff > 0].min()),
                "uncorrected_p_below_0.05": {"same_wrong_higher": int((uncorrected & (diff > 0)).sum()),
                                             "same_wrong_lower": int((uncorrected & (diff < 0)).sum())},
                "significant_pairs_by_block": {
                    "gemma_8_to_17_with_qwen_23_to_28": int(((layer_g >= 8) & (layer_g <= 17) & (layer_q >= 23)).sum()),
                    "gemma_21_to_34_with_qwen_14_to_18": int(((layer_g >= 21) & (layer_q >= 14) & (layer_q <= 18)).sum()),
                    "gemma_31_to_34_with_qwen_6_to_13": int(((layer_g >= 31) & (layer_q >= 6) & (layer_q <= 13)).sum())},
                "at_the_three_depths": {band: {"difference": float(diff[g - 1, q - 1]), "uncorrected_p": float(grids[f"{version}_p"][g - 1, q - 1])}
                                    for band, (g, q) in (("early", (6, 5)), ("middle", (17, 14)), ("late", (28, 23)))},
        }
    return out


VARIANTS = ("labels_from_all_four_rotations", "with_moral_scenarios", "translator_mid_text",
            "translator_mmlu_std", "translator_no_recentre", "translator_in_domain")


def stitching():
    summary = load_json("results_summary/stitch/summary.json")
    translate = load_json("results_summary/stitch/translate.json")
    out = {"prompts": summary["prompts"], "folds": summary["folds"], "bands": summary["bands"], "probes": {}}
    for key in ("gemma", "qwen"):
        p = load_json(f"results_summary/stitch/probes_{key}.json")
        by_layer = {row["layer"]: row for row in p["layers"]}
        out["probes"][key] = {
            "blocks": p["blocks"], "majority_letter": p["majority_letter_acc"],
            "subject_majority_letter": p["subject_majority_letter_acc"],
            **{band: {"layer": layer, "probe": by_layer[layer]["probe_acc"], "logit_lens": by_layer[layer]["logit_lens_acc"],
                      "shuffled_labels": by_layer[layer]["shuffled_label_probe_acc"],
                      "probe_on_wrong_prompts": by_layer[layer]["probe_acc_wrong_prompts"],
                      "says_correct_letter_when_wrong": by_layer[layer]["probe_says_correct_letter_on_wrong_prompts"]}
               for band, layer in p["bands"].items()},
            "first_layer_above_90": min(row["layer"] for row in p["layers"] if row["probe_acc"] >= 0.9),
            "first_layer_lens_above_50": min(row["layer"] for row in p["layers"] if row["logit_lens_acc"] >= 0.5),
        }
    out["stitched"] = {}
    for row in translate:
        for band in ("early", "middle", "late"):
            if (row["layer_gemma"], row["layer_qwen"]) == (out["probes"]["gemma"][band]["layer"],
                                                           out["probes"]["qwen"][band]["layer"]):
                out["stitched"][f'{row["direction"]}|{band}'] = {
                    "alpha": row["alpha"], "generic_r2": row["generic_cv_r2"], "mmlu_r2": row["mmlu_r2_stitch"],
                    "stitched": row["acc_stitch"], "floor": row["acc_floor"],
                    "letters_differ_follows_source": row["disagree_follow_source"],
                    "letters_differ_follows_target": row["disagree_follow_target"]}
    assert len(out["stitched"]) == 6
    keep = ("test", "band", "direction", "estimate", "ci95", "p_permutation", "p_holm", "questions", "prompts",
            "same_wrong_mean", "different_wrong_mean", "unadjusted")
    out["tests"] = [{k: t[k] for k in keep} for t in summary["main_tests"]]
    out["tests_significant_after_holm"] = sum(t["p_holm"] < 0.05 for t in out["tests"])

    def same_cell(variant, test):
        return next(t for t in summary["robustness"][variant]
                    if (t["test"], t["band"], t["direction"]) == (test["test"], test["band"], test["direction"]))

    out["robustness_of_significant_tests"] = {}
    for t in out["tests"]:
        if t["p_holm"] < 0.05:
            name = f'{t["test"]}|{t["band"]}|{t["direction"]}'
            out["robustness_of_significant_tests"][name] = {
                v: {"estimate": same_cell(v, t)["estimate"], "p": same_cell(v, t)["p_permutation"]}
                for v in VARIANTS}
            redux = next(r for r in summary["mmlu_redux"]["main_tests_on_redux_ok_questions"]
                         if (r["test"], r["band"], r["direction"]) == (t["test"], t["band"], t["direction"]))
            out["robustness_of_significant_tests"][name]["redux_verified_only"] = {
                "estimate": redux["estimate"], "p": redux["p_permutation"]}
    out["redux"] = {"covered": summary["mmlu_redux"]["covered"], "flagged": summary["mmlu_redux"]["flagged"],
                    **summary["mmlu_redux"]["by_group_without_moral_scenarios"]}
    same, different = out["redux"]["same_wrong"], out["redux"]["different_wrong"]
    clean = [g["covered"] - g["flagged"] for g in (same, different)]
    out["redux"]["derived"] = {
        "same_share_on_covered": same["covered"] / (same["covered"] + different["covered"]),
        "same_share_on_unflagged": clean[0] / sum(clean),
        "same_share_on_flagged": same["flagged"] / (same["flagged"] + different["flagged"]),
        "flagged_share_same_against_different_fisher_p": fisher_exact(same["flagged"], clean[0], different["flagged"], clean[1])}
    out["cka_at_bands"] = {"questions_per_sample": summary["cka"]["questions_per_sample"],
                           "permutations": summary["cka"]["permutations"], **summary["cka"]["bands"]}
    # What a comparison without matching would show: raw stitched accuracy of each question group at the
    # late depth, next to how often the two models pick the same letter there.
    late = summary["group_tables"]["plurality"]["excluded"]["late"]
    out["late_by_group"] = {
        direction: {group: {"stitched": v["stitch_acc"]["mean"], "same_letter": v["letter_agreement"],
                            "letters_differ_follows_source": v["disagree_follow_source"],
                            "letters_differ_follows_target": v["disagree_follow_target"]}
                    for group, v in groups.items()}
        for direction, groups in late.items()}
    reruns = {v: summary["robustness"][v] for v in VARIANTS}
    reruns["redux_verified_only"] = summary["mmlu_redux"]["main_tests_on_redux_ok_questions"]
    out["rerun_cells_significant_after_holm"] = [
        {"rerun": name, "test": t["test"], "band": t["band"], "direction": t["direction"], "estimate": t["estimate"],
         "ci95": t["ci95"], "p_holm": t["p_holm"]}
        for name, tests in reruns.items() for t in tests if t["p_holm"] is not None and t["p_holm"] < 0.05]
    return out


def agreement():
    out = {"checks": json.loads((HERE / "agreement_checks.json").read_text())}
    full = load_json("results/agreement_probe/full_mmlu/20261217T211445+0000/comparison.json")
    out["full"] = {"questions": full["question_counts"], "classes": full["class_distribution"],
                   "layers": full["layers"], "overall": full["overall"],
                   "pca_components": full["configuration"]["pca_components"]}
    # A subject whose eligible questions are all agreements has no balanced accuracy or AUC.
    better = {}
    for metric in ("balanced_accuracy", "roc_auc"):
        pairs = [(s["early"].get(metric), s["middle"].get(metric)) for s in full["by_subject"].values()]
        pairs = [(e, m) for e, m in pairs if e is not None and m is not None]
        better[metric] = {"subjects_compared": len(pairs), "middle_higher": sum(m > e for e, m in pairs)}
    out["full"]["subjects_where_middle_is_higher"] = better
    bio = load_json("results/agreement_probe/middle_layer/high_school_biology/20261217T034056+0000/comparison.json")
    out["biology"] = bio
    return out


# ----------------------------------------------------------------------------- figures

def figure_cka():
    grids = np.load(REPO / "results/cka/gemma_qwen2.5_plurality.npz")
    same, different, difference = (grids[f"adjusted_{k}"] for k in ("same_wrong", "different_wrong", "difference"))
    ramp = LinearSegmentedColormap.from_list("ramp", ["#F6F5FD", "#B9B2EE", "#5746D6", "#1C1466"])
    diverging = LinearSegmentedColormap.from_list("div", ["#B4491C", "#F1B79B", "#F2F2F2", "#A9A1E8", "#3A2CA8"])
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.75), gridspec_kw={"wspace": 0.5})
    extent = (0.5, same.shape[1] + 0.5, 0.5, same.shape[0] + 0.5)
    for ax, grid, title in zip(axes[:2], (same, different), ("(a) Same wrong", "(b) Different wrong")):
        image = ax.imshow(grid, origin="lower", cmap=ramp, vmin=0, vmax=0.9, aspect="auto", extent=extent)
        ax.set_title(title, loc="left", pad=4)
    bound = 0.1
    delta = axes[2].imshow(difference, origin="lower", cmap=diverging, vmin=-bound, vmax=bound, aspect="auto", extent=extent)
    axes[2].set_title("(c) Same $-$ different", loc="left", pad=4)
    for ax in axes:
        ax.set_xticks([1, 10, 20, 28])
        ax.set_yticks([1, 10, 20, 30, 34])
        ax.set_xlabel("Qwen layer")
        # layer pairs at the same relative depth
        ax.plot([1, same.shape[1]], [1, same.shape[0]], color=INK, lw=0.5, ls=(0, (2, 2)), alpha=0.55)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    axes[0].set_ylabel("Gemma layer")
    box = axes[2].get_position()
    axes[2].set_position([box.x0 + 0.03, box.y0, box.width, box.height])  # room for panel (b)'s colour bar
    for ax, mappable, ticks in ((axes[1], image, [0, 0.3, 0.6, 0.9]), (axes[2], delta, [-0.1, 0, 0.1])):
        box = ax.get_position()
        cax = fig.add_axes([box.x1 + 0.008, box.y0, 0.011, box.height])
        bar = fig.colorbar(mappable, cax=cax, ticks=ticks)
        bar.outline.set_linewidth(0.4)
        bar.ax.tick_params(length=1.5, labelsize=7)
    fig.savefig(FIGURES / "cka.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return {"difference_min": float(difference.min()), "difference_max": float(difference.max()),
            "share_of_layer_pairs_within_0.05": float((np.abs(difference) < 0.05).mean())}


def figure_stitching(numbers):
    translate = load_json("results_summary/stitch/translate.json")
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.62), gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1, 1.05]})

    ax = axes[0]
    for key, colour, label in (("gemma", C_GEMMA, "Gemma"), ("qwen", C_QWEN, "Qwen")):
        layers = load_json(f"results_summary/stitch/probes_{key}.json")["layers"]
        depth = [row["relative_depth"] for row in layers]
        ax.plot(depth, [100 * row["probe_acc"] for row in layers], color=colour, lw=1.3, label=label)
        ax.plot(depth, [100 * row["logit_lens_acc"] for row in layers], color=colour, lw=1.0, ls=(0, (3, 2)))
    ax.set_title("(a) Own choice", loc="left", pad=4)
    ax.set_ylabel("Accuracy on the chosen letter (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.3, handletextpad=0.4, borderpad=0, labelspacing=0.2, bbox_to_anchor=(0.0, 0.99))

    ax = axes[1]
    for direction, colour, label in (("gemma->qwen", C_GEMMA, "Gemma to Qwen"),
                                     ("qwen->gemma", C_QWEN, "Qwen to Gemma")):
        rows = sorted((r for r in translate if r["direction"] == direction), key=lambda r: r["relative_depth"])
        depth = [r["relative_depth"] for r in rows]
        ax.plot(depth, [100 * r["acc_stitch"] for r in rows], color=colour, lw=1.3, label=label)
        ax.plot(depth, [100 * r["acc_floor"] for r in rows], color=colour, lw=0.9, ls=(0, (1, 1.5)))
    ax.plot([], [], color=MUTED, lw=0.9, ls=(0, (1, 1.5)), label="shuffled")
    ax.set_title("(b) Other model's choice", loc="left", pad=4)
    ax.set_ylabel("Stitched accuracy (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.3, handletextpad=0.4, borderpad=0, labelspacing=0.2, bbox_to_anchor=(0.0, 0.99))
    for ax in axes[:2]:
        ax.axhline(25, color=MUTED, lw=0.5)
        ax.set_ylim(0, 102)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("Relative depth")
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0].text(0.03, 22.5, "chance", ha="left", va="top", fontsize=7, color=MUTED)
    # The dashed curves are labelled in the one empty corner instead of in the legend, which has no room for it.
    axes[0].text(0.99, 45, "logit\nlens", ha="right", va="center", fontsize=7, color=MUTED, linespacing=0.95)

    ax = axes[2]
    tests = numbers["stitching"]["tests"]
    order = [(test, band, direction) for test in ("A_same_letter", "B_different_letters")
             for band in ("early", "middle", "late") for direction in ("gemma->qwen", "qwen->gemma")]
    y = 0.0
    ticks, labels = [], []
    for i, cell in enumerate(order):
        t = next(t for t in tests if (t["test"], t["band"], t["direction"]) == cell)
        if i == 6:
            y -= 1.9
        colour = C_GEMMA if cell[2] == "gemma->qwen" else C_QWEN
        significant = t["p_holm"] < 0.05
        ax.plot(t["ci95"], [y, y], color=colour, lw=1.0, solid_capstyle="butt")
        ax.plot(t["estimate"], y, marker="o", ms=3.6, mfc=colour if significant else "white", mec=colour, mew=0.9)
        if i % 2 == 0:
            ticks.append(y - 0.5)
            labels.append(cell[1])
        y -= 1.0
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.24, 0.24)
    ax.set_xticks([-0.2, 0, 0.2])
    ax.set_ylim(y + 0.3, 1.9)
    ax.axvline(0, color=MUTED, lw=0.5, zorder=0)
    for height, label in ((0.7, "same letter"), (-7.3, "different letters")):
        ax.text(-0.23, height, label, fontsize=7, color=INK, va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_xlabel("Same wrong $-$ different wrong")
    ax.set_title("(c) Shared vs. different errors", loc="left", pad=4)
    ax.spines["left"].set_visible(False)
    fig.savefig(FIGURES / "stitching.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def figure_agreement(numbers):
    auc = numbers["agreement"]["checks"]["auc"]
    # Colour marks predictors that read hidden states; grey ones never see a hidden state.
    predictors = [("probe_early", "Classifier, early layers", C_SHARED, "o"),
                  ("probe_middle", "Classifier, middle layers", C_SHARED, "o"),
                  ("subject_only", "Subject only", C_NEUTRAL, "s"),
                  ("third_model_correctness", "Third model: correctness", C_NEUTRAL, "D"),
                  ("third_model_consistency", "Third model: consistency", C_NEUTRAL, "D"),
                  ("pair_stability", "The pair's own stability", C_NEUTRAL, "^")]
    scopes = [("pooled", "(a) All questions"), ("within_subject", "(b) Within a subject"),
              ("both_wrong_within_subject", "(c) Both wrong, within a subject")]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.42), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (scope, title) in zip(axes, scopes):
        for y, (key, _, colour, marker) in enumerate(predictors):
            e = auc[key][scope]
            ax.plot(e["ci95"], [-y, -y], color=colour, lw=1.1, solid_capstyle="butt")
            filled = key != "probe_early"
            ax.plot(e["auc"], -y, marker=marker, ms=3.8, mfc=colour if filled else "white", mec=colour, mew=0.9)
            ax.text(0.855, -y, f'{e["auc"]:.2f}', ha="right", va="center", fontsize=7, color=INK)
        ax.axvline(0.5, color=MUTED, lw=0.5)
        ax.set_xlim(0.4, 0.86)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7])
        ax.set_xlabel("AUC")
        ax.set_title(title, loc="left", pad=4)
        ax.axhline(-1.5, color=GRID, lw=0.5)
        ax.set_ylim(-len(predictors) + 0.4, 0.6)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([-y for y in range(len(predictors))])
    axes[0].set_yticklabels([label for _, label, _, _ in predictors])
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
    fig.savefig(FIGURES / "agreement.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    numbers = {
        "behaviour": behaviour(), "ties": ties(), "cka": cka(), "stitching": stitching(), "agreement": agreement(),
        # Copied by hand from results_summary/LETTER_BIAS.md (run of 2026-12-13).
        "letter_bias": {"median_top_letter_share": {"gemma": 0.288, "qwen": 0.267},
                        "subjects_with_top_share_at_least_35": {"gemma": 9, "qwen": 5},
                        "moral_scenarios_top_letter": {"gemma": ["A", 0.52], "qwen": ["C", 0.65]},
                        "subjects_sharing_top_letter": 11, "expected_by_chance": 14, "subjects": 57,
                        "qwen_follows_example_letters_spearman": 0.45, "gemma_follows_example_letters_spearman": -0.06},
    }
    numbers["cka"]["figure"] = figure_cka()
    figure_stitching(numbers)
    figure_agreement(numbers)
    (HERE / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")

    b = numbers["behaviour"]
    for m, v in b["models"].items():
        print(m, {k: (round(x, 4) if isinstance(x, float) else x) for k, v2 in [(0, 0)] for k, x in v.items()})
    for k, v in b["groups"].items():
        print(k, {g: v[g] for g in GROUPS}, "same share %.3f" % v["same_share_when_both_wrong"])
    for name, c in numbers["cka"].items():
        if name != "figure":
            d = c["adjusted"]["same_depth"]
            print(name, c["questions_per_group"], "%.3f %.3f %+.3f p=%.2f" % (d["same_wrong"], d["different_wrong"],
                                                                         d["same_minus_different"], d["p"]))
    print("cka figure", numbers["cka"]["figure"])
    s = numbers["stitching"]
    for key, p in s["probes"].items():
        print(key, {b_: (round(100 * p[b_]["probe"], 1), round(100 * p[b_]["logit_lens"], 1)) for b_ in ("early", "middle", "late")},
              "first >=90:", p["first_layer_above_90"], "lens >=50:", p["first_layer_lens_above_50"])
    print({k: (round(100 * v["stitched"], 1), round(100 * v["floor"], 1), round(v["generic_r2"], 2)) for k, v in s["stitched"].items()})
    print("significant", s["tests_significant_after_holm"], json.dumps(s["robustness_of_significant_tests"], indent=1))
    print("middle higher in subjects", numbers["agreement"]["full"]["subjects_where_middle_is_higher"])


if __name__ == "__main__":
    main()
