# Do Different LLMs Make the Same Mistakes for the Same Internal Reasons?

Final project for COMS 4776 Neural Networks and Deep Learning (Columbia, Fall 2026), exploratory research track.
Team: Uddhav Narayan Gilda, Lucy Liu, Robin Lee. Final report (4–6 pages, NeurIPS format, with code) due **December 14, 2026, 2pm**.

## The question

When two LLMs are both wrong on a multiple-choice question, they pick the same wrong answer far more often than chance would predict.
Kim et al. (ICML 2025) measured this from the models' answers alone.
We look inside: do two models that share a wrong answer also represent the question in a similar way?

We run a Qwen model and a Gemma model on MMLU and sort the questions into three groups: both pick the same wrong answer, both are wrong with different answers, and both are right.
For each group we compare the two models' hidden states layer by layer with centered kernel alignment (CKA; Kornblith et al., 2019), which compares how each model arranges the same set of inputs and needs no neuron-to-neuron match.
The test is whether the same-wrong group shows higher similarity than the other two.

## Status


## Layout

| Path | Contents |
|---|---|
| [`scripts/score_mmlu.py`](scripts/score_mmlu.py) | Scores models on MMLU with rotated answer options and saves each layer's last-token hidden state |
| [`scripts/export_answers.py`](scripts/export_answers.py) | Writes one table with every model's answer to every question, its final answer and the question's group |
| [`scripts/cka_grid.py`](scripts/cka_grid.py), [`scripts/cka_figure.py`](scripts/cka_figure.py) | Layer-by-layer CKA between two models per question group, with a shuffled-label test, and its heatmaps |
| [`scripts/agreement_probe.py`](scripts/agreement_probe.py) | Cross-validates a classifier that predicts whether Gemma 3 4B and Qwen2.5 1.5B choose the same high-school-biology answer from their concatenated early-layer states |
| [`results/`](results/) | The answer table and the CKA grids, summaries and figures; larger outputs stay on the Runpod volume |
| [`tests/`](tests/) | Checks of the scripts on synthetic data (`python -m pytest tests`) |
| [`requirements.txt`](requirements.txt) | Pinned Python libraries (`pip install -r requirements.txt`) |

## Run the agreement probe

After installing the requirements and accepting the Gemma model licence, run:

```bash
python scripts/agreement_probe.py
```

The script uses the 310-question high-school-biology test split, rotates each
question's options four ways, and excludes questions without a strict 3-of-4
semantic-answer majority from both models. It writes predictions, per-rotation
and averaged hidden states, combined features, cross-validation folds, and
metrics under a new timestamped folder in `results/agreement_probe/high_school_biology/`.

To compare middle-layer states against a saved early-layer run without rescoring
answers or changing labels and folds:

```bash
python scripts/agreement_probe_middle.py \
  --early-run-dir results/agreement_probe/high_school_biology/<early-run-timestamp>
```

This extracts Gemma block 17 and Qwen block 14, reuses the saved early-run
question metadata and folds, and writes metrics plus an early/middle comparison
under `results/agreement_probe/middle_layer/high_school_biology/`.

For the biology and full-MMLU early/middle metrics, confusion matrices, and
interpretation, see [`docs/agreement_probe_results.md`](docs/agreement_probe_results.md).

## Run the full-MMLU agreement probe

The full-MMLU runner reuses semantic predictions from
`results/mmlu/answers.csv` and cached all-layer activations from
`results/mmlu/<subject>/` when available. It extracts only the early and
middle states if an activation cache is missing. By default it processes all
57 subjects and writes a new timestamped run under
`results/agreement_probe/full_mmlu/`:

```bash
python scripts/agreement_probe_full_mmlu.py
```

The run saves pooled early/middle metrics and comparison files, per-subject
out-of-fold results, shared fold assignments, subject statuses and failures,
and per-subject representations. Use `--subjects <subject> ...` only for a
subset/debug run; the default is the full dataset.

## Build the proposal

```bash
cd proposal && tectonic -X compile proposal.tex
```
