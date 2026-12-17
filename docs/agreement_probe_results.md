# Answer-agreement probe: results and interpretation

## Summary

We tested whether the early and middle hidden states of Gemma 3 4B and
Qwen2.5 1.5B can predict whether the models will choose the same semantic
answer on MMLU high-school biology. On the 242 questions where both models
had stable answers, neither probe showed useful discrimination between
agreement and disagreement: balanced accuracy was about 51% for both, close
to the 50% chance baseline. The middle-layer ROC-AUC was higher than the
early-layer ROC-AUC, but its confidence interval includes 0.5. These results
do not establish that middle-layer states are more informative.

## Experiment

The dataset is the 310-question `cais/mmlu` high-school-biology **test** split.
The five `dev` examples remain in each prompt as few-shot examples. The often
quoted 347 questions for this subject combine test, validation, and dev rows;
only the 310 test questions are evaluated.

Each question was presented in four answer-choice rotations. Predicted letters
were mapped back to the original semantic choice before voting. A model needed
at least three matching votes out of four; a question was excluded if either
model lacked that strict majority. Among the 310 test questions:

- **242 eligible**: 210 agreements and 32 disagreements.
- **68 excluded** for lacking a strict majority in at least one model. This
  includes 34 questions with a 2–2 tie; some other unstable vote patterns were
  2–1–1.
- Gemma lacked a strict majority on 44 questions; Qwen did so on 33. These
  counts overlap because some questions were unstable for both models.

The label is 1 when the final semantic answers match and 0 when they differ.
Correctness does not define the label: both-correct and same-wrong predictions
are agreements. Correctness, answer probabilities, and generated answers were
not classifier input features.

For each model, the representation is the mean of its four final-prompt-token
hidden states immediately after `Answer:`. The two vectors are concatenated in
Gemma-then-Qwen order. Early layers are Gemma block 6 and Qwen block 5
(approximately 17.6% and 17.9% of model depth); middle layers are Gemma block
17 and Qwen block 14 (50% of depth for each). The classifier uses
StandardScaler, PCA with 50 components, and class-weighted logistic regression
(`C=1`, `liblinear`, `max_iter=2000`). Evaluation is five-fold stratified
cross-validation with seed 0. Scaling and PCA are fit on each training fold
only. The reported 95% intervals are 1,000-sample stratified bootstraps over
out-of-fold predictions.

The middle run reuses the early run's questions, stable predictions, labels,
and folds. Its saved comparison confirms that the question IDs, labels, and
fold assignments are identical, so layer depth is the intended experimental
change.

## Results

Metrics are percentages. Precision, recall, and F1 in the main table refer to
the **agreement** class (label 1). Parentheses show the 95% bootstrap interval.

| Metric | Early: Gemma 6 + Qwen 5 | Middle: Gemma 17 + Qwen 14 | Always-agreement baseline |
|---|---:|---:|---:|
| Accuracy | 72.3 (66.9–77.3) | 69.4 (64.0–74.4) | 86.8 |
| Balanced accuracy | 50.9 (43.5–59.0) | 50.6 (42.9–58.6) | 50.0 |
| Agreement precision | 87.0 (84.9–89.4) | 87.0 (84.6–89.4) | 86.8 |
| Agreement recall | 80.0 (74.3–85.7) | 76.2 (70.0–81.9) | 100.0 |
| Agreement F1 | 83.4 (79.7–86.7) | 81.2 (77.4–84.7) | 92.9 |
| ROC-AUC | 46.3 (35.3–57.0) | 57.9 (47.3–68.3) | 50.0 |

The majority baseline predicts agreement for every question. Its accuracy is
86.8% because 210 of 242 questions are agreements; its balanced accuracy and
ROC-AUC are both 50%.

Confusion matrices use true labels as rows and predicted labels as columns;
order is **disagreement, agreement**:

| Layer band | Confusion matrix |
|---|---|
| Early | `[[7, 25], [42, 168]]` |
| Middle | `[[8, 24], [50, 160]]` |

The disagreement class is difficult to identify. Early-layer precision and
recall for disagreement were 14.3% and 21.9%; middle-layer values were 13.8%
and 25.0%. The high agreement precision is close to the always-agreement
baseline's 86.8%, so it should not be read as evidence that the representations
reliably identify agreement.

## Interpretation and limitations

The accuracy scores are below the majority-class baseline, while balanced
accuracy stays near 50%. Class weighting affects how the logistic regression
fits its training folds; it does not change the test-set class proportions or
guarantee that the minority disagreement class will be detected. The low
disagreement recall shows that the classifier misses most disagreements.

The middle representation has a numerically higher ROC-AUC (57.9% versus
46.3%), but its 95% interval, 47.3–68.3%, includes chance. The early interval
also includes chance. The intervals are calculated separately; no paired
bootstrap interval or significance test for the *difference* between layer
bands was run. Therefore, the observed AUC difference is suggestive at most,
not evidence that middle layers are better. The balanced-accuracy results are
nearly identical.

These are exploratory results from one MMLU subject and 242 stable questions,
with only 32 disagreement examples. They do not establish that hidden states
contain no agreement information; they show that this particular linear
classifier and evaluation setup did not demonstrate reliable predictive
performance over the majority baseline.

## Files and reproduction

The compact, versioned outputs are in the timestamped result directories:

- [Early-layer run](../results/agreement_probe/high_school_biology/20261216T175320+0000/):
  `metrics.json`, `question_predictions.csv`,
  `classifier_predictions.csv`, and `fold_assignments.csv`.
- [Middle-layer run](../results/agreement_probe/middle_layer/high_school_biology/20261217T034056+0000/):
  `metrics.json`, `comparison.json`, `comparison.csv`,
  `confusion_matrix.csv`, `classifier_predictions.csv`, and
  `fold_assignments.csv`.

The middle run also saves `representations.npz` on the RunPod volume. Large
activation and feature arrays are not included in the Git commit; copy them
from the volume separately if needed.

To reproduce the early run after installing requirements and obtaining access
to the gated Gemma model:

```bash
python scripts/agreement_probe.py
```

To extract middle-layer states and compare against a saved early run:

```bash
python scripts/agreement_probe_middle.py \
  --early-run-dir results/agreement_probe/high_school_biology/20261216T175320+0000
```

The runner writes to a new timestamped directory under
`results/agreement_probe/middle_layer/high_school_biology/`.

## Full MMLU: early versus middle layers

The full-MMLU run uses all 57 subject test splits and each subject's existing
five `dev` examples in the prompt. It reuses the saved four-rotation semantic
answers and per-subject hidden-state caches. Questions without a strict
3-of-4 answer majority for both models are excluded. The label is 1 for the
same original answer choice and 0 for different choices, irrespective of
correctness.

All **57 of 57 subjects succeeded**. Of 14,042 test questions, 8,721 had
stable predictions from both models: 7,208 agreements (82.7%) and 1,513
disagreements (17.3%). The other 5,321 questions were excluded for unstable
answers. Early and middle runs used the same five question-level folds.

| Metric | Early: Gemma 6 + Qwen 5 (95% CI) | Middle: Gemma 17 + Qwen 14 (95% CI) | Change |
|---|---:|---:|---:|
| Accuracy | 61.4% (60.3–62.5) | 62.3% (61.2–63.3) | +0.9 pp |
| Balanced accuracy | 58.8% (57.3–60.3) | 64.6% (63.3–66.0) | +5.8 pp |
| Agreement precision | 86.9% (86.1–87.6) | 90.1% (89.5–90.8) | +3.3 pp |
| Agreement recall | 62.8% (61.7–63.9) | 61.0% (59.9–62.2) | −1.7 pp |
| Agreement F1 | 72.9% (72.0–73.8) | 72.8% (71.9–73.7) | −0.1 pp |
| ROC-AUC | 61.9% (60.1–63.5) | 69.6% (68.2–70.9) | +7.7 pp |

The confusion matrices use true labels as rows and predicted labels as columns;
order is **disagreement, agreement**:

| Layer band | Confusion matrix |
|---|---|
| Early | `[[830, 683], [2682, 4526]]` |
| Middle | `[[1032, 481], [2808, 4400]]` |

The always-agreement baseline has 82.7% accuracy, 50.0% balanced accuracy,
and 50.0% ROC-AUC. The class-weighted classifiers trade accuracy for detecting
disagreements: middle-layer disagreement recall is 68.2%, compared with 54.9%
for early layers, while agreement recall is 61.0% versus 62.8%. Thus, overall
accuracy alone understates the middle-layer improvement in class separation.

Middle layers have higher pooled balanced accuracy and ROC-AUC. By subject,
middle layers score higher on balanced accuracy in 50 of 56 subjects and on
ROC-AUC in 50 of the 56 subjects with comparable AUC. This is promising evidence that the middle representations are more useful for
distinguishing agreement from disagreement in this evaluation. The reported
confidence intervals are bootstrapped separately for each layer band, not for
the paired early-minus-middle difference; no paired significance test was run.
The evaluation is question-level cross-validation across the same 57 subjects,
not a test of generalization to unseen subjects. The result therefore does not
establish that middle layers are universally better or reveal a causal
mechanism for agreement.

The pooled metrics, confidence intervals, per-class results, and per-subject
comparisons are saved in
[`comparison.json`](../results/agreement_probe/full_mmlu/20261217T211445+0000/comparison.json)
and
[`comparison.csv`](../results/agreement_probe/full_mmlu/20261217T211445+0000/comparison.csv).
The early and middle metric reports, out-of-fold predictions, shared folds,
subject statuses, and failures are in the same timestamped result folder.
