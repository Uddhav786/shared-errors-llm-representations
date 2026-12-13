# Answer-letter bias check (run 2026-12-13, CPU only)

Script: `letter_bias_check.py` (reads `results/stitch/mmlu/prompts.csv`, float32-relabelled letters, all 56,168 prompts).

## Paragraph for the report

Because every question is shown in all four rotations, the correct letter is exactly balanced (25% each of A–D), so any lean in a model's choices comes from the model. Overall the bias is mild: in a typical subject the most-chosen letter takes 28.8% of answers for Gemma-3-4B and 26.7% for Qwen2.5-1.5B, against 25% for no bias. It is stronger in a minority of subjects (a letter share of at least 35% in 9 of 57 subjects for Gemma and 5 of 57 for Qwen), and extreme only in moral_scenarios (52% "A" for Gemma, 65% "C" for Qwen), which is already excluded from the analysis. The causes differ between the models. Qwen's letter preference follows the answer letters of the subject's shared 5-shot examples (Spearman ρ = 0.45, permutation p = 0.0005; its most-chosen letter is the most common example letter in 34 of 57 subjects, against about 19 by chance), while Gemma's does not (ρ = −0.06, p = 0.48). Because the two models' preferred letters coincide in only 11 of 57 subjects (about 14 expected by chance), letter bias does not push both models toward the same wrong option, and we do not consider it an explanation for the shared-error or stitching results.

## Numbers

| | Gemma | Qwen |
|---|---|---|
| Median top-letter share per subject | 28.8% | 26.7% |
| Subjects with top share ≥ 30% / 35% / 40% | 21 / 9 / 6 | 10 / 5 / 2 |
| Subjects not uniform (chi-square, Bonferroni) | 21 | 11 |
| Spearman(example-letter count, model share) | −0.06 (p = 0.48) | 0.45 (p = 0.0005) |
| Top letter = most common example letter | 18 / 57 | 34 / 57 |

Both models share a top letter in 11 of 57 subjects.

## Not tested

- What causes Gemma's per-subject bias.
- Whether dropping the strongly biased subjects changes the main tests A and B.
