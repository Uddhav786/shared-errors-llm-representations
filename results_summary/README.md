# Results snapshot: probing and probe stitching, Gemma 3 4B vs Qwen2.5 1.5B

Small outputs copied from the cloud GPU volume where the full run was done (2026-12-13), so the numbers are kept with the code. The full outputs (hidden states, fitted probes as `.pt`, per-prompt CSVs) are too large for git.

| Path | What it holds | Made by |
|---|---|---|
| `mmlu/summary.json` | MMLU accuracy, letter shares and question groups for all 57 subjects, 3 models | `scripts/score_mmlu.py` (2026-11-21) |
| `logs/export_answers.log` | For each model, the prompts whose top letter scores tie in the saved bfloat16 scores, the answers that change when the scores are recomputed in float64, and the share of each letter; then the question groups | Printed by `scripts/export_answers.py` |
| `stitch/probes_gemma.json`, `stitch/probes_qwen.json` | Probe accuracy at every layer, with majority-letter, logit-lens and shuffled-label baselines | `scripts/stitch.py probes` (2026-12-06) |
| `stitch/translate.json` | Translator fit (R²) and stitched accuracy at matched relative depths, both directions, with the shuffled-translator floor | `scripts/stitch.py translate` (2026-12-06) |
| `stitch/grid.json` | Stitched accuracy on a layer × layer grid | `scripts/stitch.py grid` (2026-12-06) |
| `stitch/summary.json` | Every number of the analysis: question-group counts and tables, the 12 main tests, the robustness variants, the MMLU-Redux check, the CKA test at the three bands, and high-school computer science alone | `scripts/stitch.py analyze` (rerun of 2026-12-13) |
| `stitch/REPORT.md` | The same numbers as Markdown tables | `scripts/stitch_report.py` (2026-12-13) |
| `stitch/fig_probes.png`, `stitch/fig_stitch_depth.png`, `stitch/fig_groups.png`, `stitch/fig_main_test.png`, `stitch/fig_grid.png` | Probe accuracy by depth; stitched accuracy by depth; stitched accuracy by question group; the 12 main tests; stitched accuracy on the layer grid | `scripts/stitch_report.py` (2026-12-13) |

The `analyze` stage stopped during its CKA step on 2026-12-06 . The rerun of 2026-12-13 finished. `stitch/summary.json`, `stitch/REPORT.md` and the figures come from it, and it ran the files in `scripts/` exactly as committed here (compared by checksum).

Two display errors to know before quoting these files. The numbers in `stitch/summary.json` are right.

- `stitch/fig_main_test.png`: the row labels of panel A show panel B's Holm-corrected p-values, because the two panels share one set of labels. Panel A's correct values are in the main-test table of `stitch/REPORT.md`: 0.022 for early Gemma to Qwen, 0.612 for middle Gemma to Qwen, and 1.000 for the other four. Panel B's title is also cut off at the edge.
- `stitch/REPORT.md`: in the question-group table, the two leave-one-rotation-out rows show zeros. Their counts are prompts where the models pick the same letter and different letters: 4,209 and 1,243 for same wrong, 858 and 1,325 for different wrong.
