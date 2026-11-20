# NNDL XAI project (COMS 4776, Fall 2026)

Course project for Neural Networks and Deep Learning, **exploratory research** track, on explainable AI / mechanistic interpretability.
Proposal (max 2 pages) due **Nov 12, 2pm**; final report (4–6 pages + code) due **Dec 14, 2pm**. Team: TBD (2–3 recommended).

## Candidate problem (draft; full statement in [PROBLEM.md](PROBLEM.md))

**Conditional steering: steer only when a probe fires.**
Steering vectors (adding a concept direction to a model's activations) change behaviour but also damage unrelated outputs, because they are applied on every token.
Method: train a linear probe for the concept and add the steering vector only where the probe's score passes a threshold.
Baselines: always-on activation steering, and refusal-direction ablation ("abliteration").
Measure: the trade-off between the change in the target behaviour and the side effects (perplexity or accuracy on unrelated prompts), plus the probe's false-positive rate.
Model: a small open LLM (e.g. Qwen2.5-0.5B or Gemma-2-2B); fits a single GPU.

Alternative from the same doc: **probes over long contexts.** Build a probe that pools evidence across tokens and compare it with standard last-token and mean-pooled probes.
Source: [doc](https://docs.google.com/document/d/1p-ggQV3vVWIQuCccXEl1fD0thJOgXimlbBpGk6FI32I/edit).

## What runs now

`xai.py`: pretrained ResNet18 (ImageNet), two existing attribution methods (Grad-CAM, Integrated Gradients via Captum), scored with a deletion test (zero the most-attributed pixels first; lower mean probability = more faithful) against a random-attribution baseline. Saves a figure to `results/`.
This is the comparison harness for a vision-side project; swap or extend `METHODS` with the new method.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python test_xai.py      # self-check, prints "ok"
.venv/bin/python xai.py           # or: xai.py img1.jpg img2.jpg
```

Sample run (CPU, PyTorch hub `dog.jpg`, predicted Samoyed): deletion random 0.158, Grad-CAM 0.210, IG 0.137 (one image only, not a result).
