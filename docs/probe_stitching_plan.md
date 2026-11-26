# Experiment plan: probing and probe stitching in early / middle / late layers

Part of the project "Do different LLMs make the same mistakes for the same internal reasons?"
Code: `stitch.py` (not in this repo yet). Status: *not run* since the label fix.

## 1. Question

1. **In which part of each model** (early, middle, late) is its chosen answer readable?
2. **Is it stored the same way** in two models? (train the reader on B, test on A translated into B's space)
3. **Does that differ** between pairs that make the *same* mistake and pairs that make *different* mistakes?

## 2. Layer bands

Every model is split into thirds of its own depth, so models with different layer counts still line up:

| Band | Layers | Representative layer used | Qwen2.5-0.5B (24 layers) | Qwen3-0.6B (28 layers) |
|---|---|---|---|---|
| Early | first third | round(L / 6) | 4 | 5 |
| Middle | second third | round(L / 2) | 12 | 14 |
| Late | last third | round(5L / 6) | 20 | 23 |

- Comparison is band to band: A-early vs B-early, A-middle vs B-middle, A-late vs B-late.
- One layer per band (its centre) keeps it to 3 probes per model and 3 translators per pair.

## 3. Setup

| Item | Choice |
|---|---|
| Models | Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, Qwen3-0.6B, SmolLM2-1.7B-Instruct (other family) |
| Questions | MMLU high-school computer science, 100 questions × 4 cyclic orderings = 400 prompts |
| Token position | final token (`Answer:`) |
| Activation | residual stream after the band's representative layer |
| Generic text for the translator | 1,500 Wikipedia snippets (wikitext-2), same text into both models |
| Split | by question, 80 train / 20 test; all 4 orderings stay on one side |

## 4. Labels

- **Main: chosen letter** (A/B/C/D) for that prompt.
- **Second: correct vs wrong.**
- Not used: original option index (no consistent meaning across questions; caused the first run's ~25%).

## 5. Steps

1. **Collect activations** once per model: final-token hidden state at the 3 band layers, for 400 prompts and 1,500 generic snippets, plus the chosen letter. Cache to disk.
2. **Probe each band of each model**: logistic regression `h → chosen letter`, test accuracy. Expect early ≈ 25%, rising by late.
3. **Fit a translator per band pair**: ridge `M_band: h_A → h_B` on generic text only. Report R² on held-out snippets.
4. **Stitching test per band**: B's probe at that band, fed `M_band · h_A`, scored against A's chosen letter. Both directions.
5. **Split by error type**: same-wrong, different-wrong, both-correct.
6. **All model pairs** (6 pairs for 4 models), marked same / cross family.

## 6. Controls

| Control | Why |
|---|---|
| Ceiling: B's probe on B | best possible |
| Floor: translator fit on shuffled pairs | no-alignment level |
| Chance 25% and majority-letter rate | letter bias (Zheng et al. 2024) |
| Agreement rate of A and B (39% in first run) | stitched score must beat it |
| Probe on shuffled labels | overfitting check |

## 7. Outputs

1. **Fig. 1** — probe accuracy at early / middle / late, one bar group per model.
2. **Fig. 2** — stitched vs ceiling vs floor at the three bands, one panel per pair.
3. **Table 1** — stitched accuracy by band × error group × family, bootstrap 95% CI over questions.

## 8. Reading the outcomes

| Outcome | Interpretation |
|---|---|
| Stitching works only in late band | expected: the late band must encode the output letter |
| Same-wrong > different-wrong in the **middle** band | shared mistakes share a representation before the output: supports the hypothesis |
| Stitching works within family only | encoding is family-specific |
| Ceiling ≈ 25% in a band | answer not readable there; don't interpret stitching for that band |

## 9. Timeline (estimate)

| Dates | Work |
|---|---|
| Nov 27 – Dec 1 | caching, error-group split, rerun 2 models, check ceiling > chance in the late band |
| Dec 2 – 6 | all models and pairs, controls |
| Dec 7 – 10 | figures, CIs, compare with patching (S) and CKA |
| Dec 11 – 14 | write-up |

Compute: 3 layers per model makes probes and translators trivial (seconds); the cost is the forward passes (~1,900 per model).

## 10. Risks

- Few same-wrong test questions → 5-fold cross-validation by question, or more MMLU subjects.
- Probe overfits (1024 dims, 320 rows) → stronger L2 or PCA to 100 dims.

## 11. Code status

- Done: bands in `stitch.py` (`BANDS`), letter labels, generic-text translator, ceiling and floor.
- To do: caching, both directions, error-group split, shuffled-label and agreement baselines, bootstrap CIs, plots.
