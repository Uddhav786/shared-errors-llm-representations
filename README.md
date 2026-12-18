# Do different LLMs make the same mistakes for the same internal reasons?

When two language models are both wrong on a multiple-choice question, they often pick the *same* wrong answer
(Kim et al., ICML 2025, measured this from outputs alone). This project looks inside the models: do two models that
share a wrong answer also represent the question in a similar way?

We compare two base models from different families, **Gemma 3 4B** and **Qwen2.5 1.5B**, on all 57 subjects of
MMLU (14,042 test questions). Each question is asked four times with the answer options rotated, so every option
appears under every letter. Questions are then sorted into groups: both models correct, both wrong with the *same*
answer, both wrong with *different* answers, one correct, or unstable.

Course project for COMS 4776 Neural Networks and Deep Learning (Columbia, Fall 2026).
Authors: Uddhav Narayan Gilda, Lucy Liu, Robin Lee.

## Main findings

- When both models are wrong they give the same answer 70.5% of the time under the plurality rule and 79.7% under
  the 3-of-4 rule (about 33% would be chance). Moral scenarios is left out, as in every group comparison.
- **CKA** (layer-by-layer similarity of hidden states): same-wrong questions are *not* more similar than
  different-wrong questions (difference between −0.004 and +0.008, p = 0.55–0.74).
- **Probing:** the letter a model picks can be read from its hidden state only in the late layers (about 98% accuracy);
  in early layers it is about 35%.
- **Probe stitching:** a probe trained on one model reads the other model's states only in the late layers.
  Early and middle layers stay at chance (about 25%). Same-wrong versus different-wrong tests are mostly not
  significant after Holm correction.
- **Predicting agreement** from hidden states is modestly better in the middle layers than the early ones
  (balanced accuracy 64.6% vs 58.8%), but accuracy stays below the always-"agree" baseline (82.7%).

The write-up is [`report/report.pdf`](report/report.pdf). Full numbers: [`results_summary/stitch/REPORT.md`](results_summary/stitch/REPORT.md),
[`results_summary/LETTER_BIAS.md`](results_summary/LETTER_BIAS.md) and
[`docs/agreement_probe_results.md`](docs/agreement_probe_results.md).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/score_mmlu.py` | Scores models on MMLU (5-shot, four option rotations) and saves every layer's last-token hidden state |
| `scripts/export_answers.py` | Builds `results/mmlu/answers.csv`: every model's answers, final answers and question groups |
| `scripts/cka_grid.py`, `scripts/cka_figure.py` | Debiased linear CKA for every layer pair per question group, a shuffled-label test, and heatmaps |
| `scripts/stitch_generic.py`, `scripts/stitch_extract.py` | Prepare generic-text hidden states and reshape MMLU states for probing and stitching |
| `scripts/stitch.py`, `scripts/stitch_lib.py`, `scripts/stitch_report.py` | Probes, translators, stitching tests, report and figures |
| `scripts/agreement_probe*.py` | Classifier that predicts whether the two models choose the same answer |
| `results/mmlu/answers.csv`, `results/cka/` | The answer table and CKA outputs |
| `results_summary/` | Small result files, figures and written reports |
| `report/` | The final report (`report.tex`, `report.pdf`), the two scripts that draw its figures and collect its numbers, and their outputs |
| `docs/` | Experiment plan and agreement-probe results |
| `tests/` | Checks on synthetic data |

## Setup

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check that the code works (takes seconds, no model downloads):

```bash
python -m pytest tests -q
```

Gemma models are gated: accept the licence on the model page and log in with `huggingface-cli login`
(or set `HF_TOKEN`) before the first download.

## Reproducing the results

You can read the existing results without a GPU. To recompute them you need a GPU with about 24 GB of memory
(we used one 48 GB card), about 3 hours for scoring, and roughly 41 GB of disk for the saved hidden states.
Run the steps in order from the repository root.

**1. Score MMLU and save hidden states** (an interrupted run continues where it stopped)

```bash
python scripts/score_mmlu.py --out results/mmlu --subjects all \
    google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B Qwen/Qwen3-1.7B-Base
```

**2. Write the answer table.** Letters are recomputed in float64 because bfloat16 scores tie on several percent of
prompts. Use this table, not the probabilities saved in step 1.

```bash
python scripts/export_answers.py --out results/mmlu/answers.csv \
    google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B Qwen/Qwen3-1.7B-Base
```

**3. CKA by question group**

```bash
python scripts/cka_grid.py --out results/cka/gemma_qwen2.5_plurality \
    google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B
python scripts/cka_figure.py results/cka/gemma_qwen2.5_plurality --version adjusted
```

Add `--rule majority` to `cka_grid.py` for the strict 3-of-4 rule. `--help` lists the other options.

**4. Probing and probe stitching**

```bash
python scripts/stitch_generic.py --out results/stitch/generic \
    google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B
python scripts/stitch_generic.py --out results/stitch/generic_answer --suffix $'\nAnswer:' \
    google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B
python scripts/stitch_extract.py --mmlu results/mmlu --out results/stitch/mmlu --relabel \
    google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B
for stage in probes translate grid; do python scripts/stitch.py $stage; done
for stage in merge-probes merge-translate merge-grid analyze; do python scripts/stitch.py $stage; done
python scripts/stitch_report.py --root results/stitch
```

The stages `probes`, `translate` and `grid` can be split across processes with `--worker i --workers n`;
`results_summary/run_rest.sh` shows how we ran them in parallel on a cloud GPU.

**5. Agreement probe**

```bash
python scripts/agreement_probe.py                       # high-school biology, early layers
python scripts/agreement_probe_middle.py \
    --early-run-dir results/agreement_probe/high_school_biology/<early-run-folder>
python scripts/agreement_probe_full_mmlu.py             # all subjects, early vs middle
```

**6. The report's figures and numbers.** These two scripts read only files kept in this repository, so they need
no GPU. The first takes about a minute. The last line builds the PDF and needs [tectonic](https://tectonic-typesetting.github.io).

```bash
python report/agreement_checks.py     # the agreement classifier next to predictors that see no hidden state
python report/make_figures.py         # the three figures and report/numbers.json
cd report && tectonic -X compile report.tex
```

## Method notes and limits

- "Same wrong answer" means the same answer *text*, not the same letter: each model's letter is mapped back to the
  original option before comparing.
- A model's answer needs at least 3 of 4 rotations (majority) or more votes than any other option (plurality);
  otherwise the question is "unstable". Many questions are unstable, so conclusions apply to stable questions only.
- The moral-scenarios subject is excluded from group comparisons: both models are near chance there and strongly
  favour one letter.
- One model pair from two families: a family effect cannot be separated from a size or architecture effect.
- The agreement-probe folds share subjects between training and testing, so they do not show generalisation to
  unseen subjects.
- Hidden states (41 GB) are not in this repository.

## References

- Kim et al. *Correlated Errors in Large Language Models.* ICML 2025.
- Kornblith et al. *Similarity of Neural Network Representations Revisited.* ICML 2019.
- Hendrycks et al. *Measuring Massive Multitask Language Understanding.* ICLR 2021.
- Zheng et al. *Large Language Models Are Not Robust Multiple Choice Selectors.* ICLR 2024.
