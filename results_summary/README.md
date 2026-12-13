# Results snapshot: probing and probe stitching, Gemma 3 4B vs Qwen2.5 1.5B

Small outputs copied from the Runpod volume (`/workspace/nndl-xai/results/`) on 2026-12-13, so the numbers are not only on the pod. The full outputs (hidden states, fitted probes as `.pt`, per-prompt CSVs) stay on the volume because they are too large for git.

| Path | What it holds | Made by |
|---|---|---|
| `mmlu/summary.json` | MMLU accuracy, letter shares and question groups for all 57 subjects, 3 models | `scripts/score_mmlu.py` (2026-11-21) |
| `stitch/probes_gemma.json`, `stitch/probes_qwen.json` | Probe accuracy at every layer, with majority-letter, logit-lens and shuffled-label baselines | `scripts/stitch.py probes` (2026-12-06) |
| `stitch/translate.json` | Translator fit (R²) and stitched accuracy at matched relative depths, both directions, with the shuffled-translator floor | `scripts/stitch.py translate` (2026-12-06) |
| `stitch/grid.json` | Stitched accuracy on a layer × layer grid | `scripts/stitch.py grid` (2026-12-06) |
| `logs/stitch_analyze.log` | Question-group counts and the 12 main tests (same-wrong vs different-wrong, 3 bands × 2 directions × 2 tests, Holm-corrected) | `scripts/stitch.py analyze` (2026-12-06) |
| `logs/stitch_analyze_rerun.log` | The same analysis rerun on 2026-12-13 with the empty-stratum fix; main tests are identical | `scripts/stitch.py analyze` |
| `logs/run_rest.log`, `run_rest.sh`, `run_final.sh` | How the pipeline was run and which stages finished | |
| `logs/export_answers.log` | Letter ties in bfloat16 and the question groups after recomputing letters in float32 | |

Not finished: the `analyze` stage stopped during its CKA step on 2026-12-06 (the log ends at `cka`), so there is no `summary.json`, `REPORT.md` or figures from `scripts/stitch_report.py` yet. A rerun was in progress when this snapshot was taken.
