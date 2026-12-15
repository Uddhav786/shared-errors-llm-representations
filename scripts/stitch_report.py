"""Figures and a Markdown summary from the probing and stitching results.

Reads <root>/analysis/{probes_gemma.json, probes_qwen.json, translate.json, summary.json}
and writes fig_*.png and REPORT.md to the same folder.

Usage:
    python scripts/stitch_report.py --root results/stitch
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (slots 1-3), text and grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COLOR = {"gemma": BLUE, "qwen": ORANGE}
NAME = {"gemma": "Gemma 3 4B", "qwen": "Qwen2.5 1.5B"}
GROUP_LABEL = {"both_correct": "both correct", "same_wrong": "same wrong", "different_wrong": "different wrong"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def shade_bands(ax):
    for x0, x1 in ((0, 1 / 3), (2 / 3, 1)):
        ax.axvspan(x0, x1, color="#f4f4f4", zorder=0, lw=0)
    for x, t in ((1 / 6, "early"), (1 / 2, "middle"), (5 / 6, "late")):
        ax.text(x, 1.02, t, transform=ax.get_xaxis_transform(), ha="center", color=INK2, fontsize=8)


def fig_probes(probes, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    shade_bands(ax)
    for s, p in probes.items():
        L = p["blocks"]
        rows = [r for r in p["layers"] if r["layer"] < L]
        x = [r["relative_depth"] for r in rows]
        ax.plot(x, [r["probe_acc"] for r in rows], color=COLOR[s], lw=2, label=f"{NAME[s]}: probe")
        ax.plot(x, [r["logit_lens_acc"] for r in rows], color=COLOR[s], lw=1.2, ls="--", label=f"{NAME[s]}: logit lens")
        ax.axhline(p["subject_majority_letter_acc"], color=COLOR[s], lw=0.8, ls=":")
    ax.axhline(0.25, color=INK2, lw=0.8)
    ax.text(0.005, 0.255, "chance", color=INK2, fontsize=7)
    ax.set_xlabel("relative depth (layer / number of blocks)")
    ax.set_ylabel("accuracy: chosen letter")
    ax.set_ylim(0.2, 1.01)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.set_title("Where each model's chosen letter is linearly readable", color=INK, fontsize=10, loc="left", pad=16)
    fig.text(0.01, 0.01, "Dotted: majority letter per subject. Out-of-fold, 5-fold by question, 56,168 prompts.",
             color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_probes.png", dpi=200)
    plt.close(fig)


def fig_stitch(translate, probes, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, direction in zip(axes, ("gemma->qwen", "qwen->gemma")):
        src, tgt = direction.split("->")
        rows = sorted([r for r in translate if r["direction"] == direction], key=lambda r: r["relative_depth"])
        x = [r["relative_depth"] for r in rows]
        shade_bands(ax)
        tgt_rows = {r["layer"]: r["probe_acc"] for r in probes[tgt]["layers"]}
        k_t = "layer_qwen" if tgt == "qwen" else "layer_gemma"
        ax.plot(x, [tgt_rows[r[k_t]] for r in rows], color=INK2, lw=1.2, label="ceiling: target probe on target")
        ax.plot(x, [r["acc_stitch"] for r in rows], color=COLOR[src], lw=2, label="stitched, scored vs source letter")
        ax.plot(x, [r["disagree_follow_source"] for r in rows], color=AQUA, lw=1.6,
                label="letters differ: follows source")
        ax.plot(x, [r["disagree_follow_target"] for r in rows], color=AQUA, lw=1.6, ls="--",
                label="letters differ: follows target")
        ax.plot(x, [r["acc_floor"] for r in rows], color=INK2, lw=1, ls=":", label="floor: shuffled translator")
        ax.set_title(f"{NAME[src]} states, read by {NAME[tgt]}'s probe", color=INK, fontsize=9, loc="left", pad=16)
        ax.set_xlabel("relative depth")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("share of prompts")
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_stitch_depth.png", dpi=200)
    plt.close(fig)


def fig_groups(summary, out):
    tables = summary["group_tables"]["plurality"]["excluded"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    groups = ["both_correct", "same_wrong", "different_wrong"]
    for ax, band in zip(axes, ("early", "middle", "late")):
        for d_i, direction in enumerate(("gemma->qwen", "qwen->gemma")):
            src = direction.split("->")[0]
            t = tables[band][direction]
            for g_i, g in enumerate(groups):
                x = g_i + (d_i - 0.5) * 0.36
                m = t[g]["stitch_acc"]
                ax.bar(x, m["mean"], width=0.34, color=COLOR[src], edgecolor="white", linewidth=1,
                       label=f"{NAME[src]} -> other" if g_i == 0 and band == "early" else None)
                ax.errorbar(x, m["mean"], yerr=[[m["mean"] - m["ci95"][0]], [m["ci95"][1] - m["mean"]]],
                            color=INK, lw=0.8, capsize=2)
                ax.plot([x - 0.17, x + 0.17], [t[g]["content_baseline"]] * 2, color=INK, lw=1.4,
                        label="content-only baseline" if g_i == 0 and d_i == 0 and band == "early" else None)
        ax.set_xticks(range(3), [GROUP_LABEL[g] for g in groups], fontsize=8)
        ax.set_title(band, color=INK, fontsize=9, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("stitched accuracy vs source letter")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.text(0.01, 0.01, "Plurality rule, moral scenarios excluded. Bars: 95% CI over questions. "
             "Black tick: target probe on target's own state, scored vs source letter.", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig_groups.png", dpi=200)
    plt.close(fig)


def fig_main(summary, out):
    rows = summary["main_tests"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True)
    titles = {"A_same_letter": "A. Same letter on the prompt: stitched minus own readout",
              "B_different_letters": "B. Different letters: follows source minus follows target"}
    for ax, test in zip(axes, titles):
        sub = [r for r in rows if r["test"] == test]
        labels = []
        for i, r in enumerate(sub):
            src = r["direction"].split("->")[0]
            if r["estimate"] is None:
                labels.append(f"{r['band']}, {NAME[src]} -> other: undefined")
                continue
            lo, hi = r["ci95"] if r["ci95"] else (r["estimate"], r["estimate"])
            ax.errorbar(r["estimate"], i, xerr=[[r["estimate"] - lo], [hi - r["estimate"]]],
                        fmt="o", color=COLOR[src], ms=6, lw=1.4, capsize=2)
            if r["unadjusted"] is not None:
                ax.plot(r["unadjusted"], i, marker="|", color=INK2, ms=10)
            labels.append(f"{r['band']}, {NAME[src]} -> other (p_Holm {r['p_holm']:.3f})")
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(sub)), labels, fontsize=7)
        ax.set_title(titles[test], color=INK, fontsize=8, loc="left")
        ax.set_xlabel("same wrong minus different wrong")
        ax.tick_params(axis="y", labelleft=True)
    axes[0].invert_yaxis()
    fig.text(0.01, 0.01, "Both-wrong prompts, moral scenarios excluded, groups from the other three rotations. "
             "Dot: matched difference, 95% CI (subjects, then questions). Grey tick: unmatched.", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "fig_main_test.png", dpi=200)
    plt.close(fig)


def fig_grid(grid, probes, out):
    """Stitched accuracy for every layer pair on the grid; sequential single-hue scale."""
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, direction in zip(axes, ("gemma->qwen", "qwen->gemma")):
        rows = [r for r in grid if r["direction"] == direction]
        src = direction.split("->")[0]
        xs = sorted({r["layer_source"] for r in rows})
        ys = sorted({r["layer_target"] for r in rows})
        m = np.full((len(ys), len(xs)), np.nan)
        for r in rows:
            m[ys.index(r["layer_target"]), xs.index(r["layer_source"])] = r["acc"]
        im = ax.imshow(m, origin="lower", aspect="auto", cmap="Blues", vmin=0.25, vmax=1.0,
                       extent=(xs[0] - 1, xs[-1] + 1, ys[0] - 1, ys[-1] + 1))
        ax.set_xlabel(f"{NAME[src]} layer (source)")
        ax.set_ylabel(f"{NAME['qwen' if src == 'gemma' else 'gemma']} layer (target probe)")
        ax.set_title(f"{NAME[src]} -> other: stitched accuracy vs source letter", color=INK, fontsize=8, loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="accuracy (0.25 = chance)")
    fig.savefig(out / "fig_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def ci(m):
    return f"{pct(m['mean'])} [{pct(m['ci95'][0])}, {pct(m['ci95'][1])}]"


def report(probes, translate, summary, out):
    lines = ["# Probing and probe stitching: Gemma 3 4B base and Qwen2.5 1.5B base on MMLU", ""]
    b = summary["bands"]
    lines += [f"Bands (Gemma layer, Qwen layer): " + ", ".join(f"{k} {v}" for k, v in b.items()),
              f"Prompts: {summary['prompts']} (14,042 questions x 4 rotations), {summary['folds']}-fold CV by question.", ""]
    lines += ["## Question groups", "", "| Rule | Subset | both correct | same wrong | different wrong | one correct | unstable |",
              "|---|---|---|---|---|---|---|"]
    for rule, d in summary["group_counts"].items():
        for subset, c in d.items():
            lines.append(f"| {rule} | {subset} | " + " | ".join(str(c.get(g, 0)) for g in
                         ("both_correct", "same_wrong", "different_wrong", "one_correct", "unstable")) + " |")
    lines += ["", "## 1. Probe accuracy at the bands", "",
              "| Model | Band | Layer | Probe | Logit lens | Shuffled-label probe | On wrong prompts | Says correct letter when wrong |",
              "|---|---|---|---|---|---|---|---|"]
    for s, p in probes.items():
        rows = {r["layer"]: r for r in p["layers"]}
        for band, k in p["bands"].items():
            r = rows[k]
            lines.append(f"| {NAME[s]} | {band} | {k} | {pct(r['probe_acc'])} | {pct(r['logit_lens_acc'])} | "
                         f"{pct(r.get('shuffled_label_probe_acc'))} | {pct(r['probe_acc_wrong_prompts'])} | "
                         f"{pct(r['probe_says_correct_letter_on_wrong_prompts'])} |")
        lines.append(f"| {NAME[s]} | baselines | | majority letter {pct(p['majority_letter_acc'])}, "
                     f"per-subject majority {pct(p['subject_majority_letter_acc'])} | | | | |")
    lines += ["", "## 2. Stitching at the bands (all prompts)", "",
              "| Direction | Band | alpha | R² generic (CV by article) | R² generic, mid-text | R² MMLU: main | mid-text | mmlu-std | no re-centre | in-domain | Stitched: main | mid-text | mmlu-std | no re-centre | in-domain | Floor | Letters differ: follows source | follows target | floor follows source | floor follows target |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    band_pairs = {tuple(v): k for k, v in b.items()}
    for r in translate:
        band = band_pairs.get((r["layer_gemma"], r["layer_qwen"]))
        if band:
            lines.append(f"| {r['direction']} | {band} | {r['alpha']:g} | {r['generic_cv_r2']:.3f} | {r['mid_text_generic_cv_r2']:.3f} | "
                         f"{r['mmlu_r2_stitch']:.3f} | {r['mmlu_r2_mid_text']:.3f} | "
                         f"{r['mmlu_r2_mmlu_std']:.3f} | {r['mmlu_r2_no_recentre']:.3f} | {r.get('mmlu_r2_in_domain', float('nan')):.3f} | "
                         f"{pct(r['acc_stitch'])} | {pct(r['acc_mid_text'])} | {pct(r['acc_mmlu_std'])} | {pct(r['acc_no_recentre'])} | {pct(r.get('acc_in_domain'))} | "
                         f"{pct(r['acc_floor'])} | {pct(r['disagree_follow_source'])} | {pct(r['disagree_follow_target'])} | "
                         f"{pct(r['disagree_floor_follow_source'])} | {pct(r['disagree_floor_follow_target'])} |")
    lines += ["", "## 3. By question group (plurality over all 4 rotations, moral scenarios excluded; descriptive)", "",
              "| Band | Direction | Group | Questions | Stitched vs source [95% CI] | Follows target | Floor | Target probe on target | Content-only | Letter agreement | Normalised | cos | cos, letter-residual | Differ: follows source | follows target | target own probe follows source |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    t = summary["group_tables"]["plurality"]["excluded"]
    for band in ("early", "middle", "late"):
        for d in ("gemma->qwen", "qwen->gemma"):
            for g in ("both_correct", "same_wrong", "different_wrong", "one_correct"):
                x = t[band][d][g]
                lines.append(f"| {band} | {d} | {g} | {x['questions']} | {ci(x['stitch_acc'])} | {pct(x['stitch_follows_target'])} | "
                             f"{pct(x['floor'])} | {pct(x['target_probe_on_target'])} | {pct(x['content_baseline'])} | "
                             f"{pct(x['letter_agreement'])} | {pct(x['normalised_stitch'])} | {x['alignment_cos']:.3f} | "
                             f"{x['alignment_cos_letter_residual']:.3f} | {pct(x.get('disagree_follow_source'))} | "
                             f"{pct(x.get('disagree_follow_target'))} | {pct(x.get('disagree_target_probe_follows_source'))} |")

    def num(x, fmt="+.3f"):
        return "–" if x is None else format(x, fmt)

    def test_table(rows, title):
        out_lines = ["", f"### {title}", "",
                     "| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |",
                     "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            c = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" if r.get("ci95") else "–"
            out_lines.append(f"| {r.get('test', r.get('outcome', ''))} | {r['band']} | {r['direction']} | {num(r['same_wrong_mean'], '.3f')} | "
                             f"{num(r['different_wrong_mean'], '.3f')} | {num(r.get('unadjusted'))} | {num(r['estimate'])} {c} | "
                             f"{num(r['p_permutation'], '.4f')} | {num(r.get('p_holm'), '.4f')} | "
                             f"{r['questions'][0]}/{r['questions'][1]} | {r['prompts'][0]}/{r['prompts'][1]} |")
        return out_lines

    lines += ["", "## 4. Main tests: same wrong vs different wrong", "",
              "Prompts where both models are wrong; each prompt's group from the other three rotations of its "
              "question; moral scenarios excluded. A: prompts where both pick the same letter; outcome = stitched "
              "correct minus target probe correct on the target's own state; strata = target probe correct x "
              "confidence quintile of each model. B: prompts where the letters differ; outcome = stitched follows "
              "source minus follows target; strata = confidence quintiles. CI: bootstrap over subjects, then "
              "questions. p: group labels permuted among questions of the same subject; Holm over the 12 tests."]
    lines += test_table(summary["main_tests"], "Main")
    for name, rows in summary["robustness"].items():
        lines += test_table(rows, f"Robustness (unadjusted p): {name}")
    rx = summary["mmlu_redux"]
    lines += ["", "## 5. MMLU-Redux", "", f"Questions matched: {rx['covered']}, flagged (not 'ok'): {rx['flagged']}.", "",
              "| Group (moral scenarios excluded) | Covered | Flagged | Share |", "|---|---|---|---|"]
    for g, v in rx["by_group_without_moral_scenarios"].items():
        lines.append(f"| {g} | {v['covered']} | {v['flagged']} | {pct(v['share_flagged'])} |")
    lines += test_table(rx["main_tests_on_redux_ok_questions"], "Main tests on Redux-verified ('ok') questions only")
    ck = summary["cka"]
    lines += ["", "## 6. Debiased linear CKA, same wrong vs different wrong (both-wrong prompts)", "",
              f"{ck['questions_per_sample']} questions per sample, {ck['repeats']} samples per group, "
              f"{ck['permutations']} within-subject permutations. Residualised = z-scored per dimension, then "
              "letters and letter probabilities of both models regressed out.", "",
              "| Band | Raw: same wrong | Raw: different wrong | Residualised: same wrong | different wrong | difference | p (perm.) |",
              "|---|---|---|---|---|---|---|"]
    for band, v in ck["bands"].items():
        r = v["residualised"]
        lines.append(f"| {band} | {v['raw']['same_wrong']:.3f} | {v['raw']['different_wrong']:.3f} | {r['same_wrong']:.3f} | "
                     f"{r['different_wrong']:.3f} | {r['difference']:+.3f} | {r['p_permutation']:.3f} |")
    h = summary["hscs"]
    lines += ["", "## 7. High-school computer science alone (the plan's original scope)", "",
              f"{h['questions']} questions; groups (plurality): {h['group_questions']}. Probes and translators from the "
              "full run; intervals only for groups with at least 10 questions.", "",
              "| Band | Direction | Source probe | Target probe | Stitched [95% CI] | same wrong (n, acc) | different wrong (n, acc) |",
              "|---|---|---|---|---|---|---|"]
    for band, v in h["bands"].items():
        for d, r in v.items():
            sw, dw = r["same_wrong"], r["different_wrong"]
            lines.append(f"| {band} | {d} | {pct(r['source_probe_on_source'])} | {pct(r['target_probe_on_target'])} | "
                         f"{ci(r['stitch_acc'])} | {sw['questions']}, {pct(sw['stitch_acc'])} | {dw['questions']}, {pct(dw['stitch_acc'])} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path("results/stitch"))
    args = parser.parse_args()
    out = args.root / "analysis"
    probes = {s: json.loads((out / f"probes_{s}.json").read_text()) for s in ("gemma", "qwen")}
    translate = json.loads((out / "translate.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    fig_probes(probes, out)
    fig_stitch(translate, probes, out)
    fig_groups(summary, out)
    fig_main(summary, out)
    if (out / "grid.json").exists():
        fig_grid(json.loads((out / "grid.json").read_text()), probes, out)
    report(probes, translate, summary, out)
    print(f"wrote figures and REPORT.md to {out}")


if __name__ == "__main__":
    main()
