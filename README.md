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

## Build the proposal

```bash
cd proposal && tectonic -X compile proposal.tex
```
