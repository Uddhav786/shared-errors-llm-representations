# Problem statement (draft for the Nov 12 proposal)

**Working title:** Steer only where it matters: token-level, probe-gated activation steering and its side effects on general capability.

Track: exploratory research (COMS 4776 handout §3(2): new method + comparison against at least one existing approach).
Origin: Neel Nanda, MATS 12.0 (Winter 2026-27), "Recommended research problems → Applied interpretability → Conditional steering: steer only when a probe fires, to reduce side effects."

## 1. Problem

*Activation steering* changes an LLM's behaviour at inference time, without training, by adding a fixed vector `v` to the residual stream at layer `ℓ`:

    h'_t = h_t + α · v        for every token position t

`v` is usually a difference of mean activations between contrastive examples (e.g. sycophantic vs honest answers). It works, but it is applied **everywhere**, so it also shifts the model on inputs where the behaviour was never at risk. The result is lower accuracy, higher perplexity and odd outputs on unrelated tasks. A larger `α` buys more control at the cost of more damage.

**Question:** if a linear probe can tell, per token, whether the "risky" context is present, does steering only there keep most of the control while removing most of the side effects? And is per-token gating better than the existing per-prompt gating?

## 2. Proposed method

1. Pick a layer `ℓ`. Train a linear probe `p_t = σ(wᵀh_t + b)` on activations to detect the trigger condition (for sycophancy: "the user has stated an opinion that the answer should agree with").
2. Compute the steering vector `v` as usual (contrastive mean difference, CAA-style).
3. Steer with a gate:

       h'_t = h_t + α · g(p_t) · v

   - hard gate: `g = 1[p_t > τ]`
   - soft gate: `g = p_t` (no threshold to tune)

Gating per token, rather than once per prompt, is the new part. It lets the gate switch on mid-conversation, and switch off again for content that does not need steering.

## 3. Baselines (existing approaches)

| Baseline | What it does |
|---|---|
| No steering | the unchanged model; sets the reference for side effects |
| Always-on steering (CAA; Rimsky et al. 2024) | `g ≡ 1` |
| Prompt-level conditional steering (CAST; Lee et al. 2025) | one gate per prompt, from cosine similarity to a condition vector |
| Prompting | a system prompt asking for the behaviour; AxBench (Wu et al. 2025) found it a strong baseline |

## 4. Setup and metrics

- **Model:** Qwen2.5-1.5B-Instruct or Gemma-2-2B-it (one GPU; feasible on Colab or a course GCP VM).
- **Behaviour:** sycophancy (CAA datasets, public). Backup behaviour: refusal, which allows a direct comparison with CAST's own setting.
- **Control (should go up on triggered inputs):** behaviour rate on held-out sycophancy prompts.
- **Side effects (should stay flat on untriggered inputs):** MMLU accuracy (a subset), KL divergence between steered and unsteered next-token distributions on neutral text, and the rate of unwanted behaviour change on untriggered prompts.
- **Gate quality:** probe AUROC, false-positive rate on neutral text, and how often the gate fires.
- **Main figure:** a Pareto curve of control vs side effect, sweeping `α` (and `τ`), with one curve per method.

## 5. Hypotheses

- H1: at equal control, the probe-gated method has lower side effects than always-on steering.
- H2: token-level gating beats prompt-level gating (CAST) when the trigger appears late in the input or only in part of it.
- H3 (honest failure mode): if the probe's false positives on neutral text exceed about X%, gating gives no benefit. The project will measure where that threshold lies.

## 6. Why it is not already done (to verify in the proposal)

- CAST gates per prompt and was studied mainly for refusal.
- SteeringSafety (2025) reports that CAST-style gating still harms other behaviours and underperforms on bias.
- SKOP (2026) notes that gating's effect on general utility is unclear outside refusal.
- So: token-level probe gating + utility-focused evaluation + a behaviour other than refusal is a defensible gap.

## 7. Risks and fallbacks

- The probe may be inaccurate at the chosen layer → sweep layers, which is a finding in itself.
- Steering on a small model may barely change the behaviour → move to refusal, where steering is known to work.
- Not enough GPU → use a 0.5B model and a smaller eval subset.

## References (check every one before the proposal)

- Turner et al. 2023, *Activation Addition* (arXiv 2308.10248)
- Rimsky et al. 2024, *Steering Llama 2 via Contrastive Activation Addition* (ACL; arXiv 2312.06681)
- Lee et al. 2025, *Programming Refusal with Conditional Activation Steering* (ICLR; arXiv 2409.05907)
- Arditi et al. 2024, *Refusal in LLMs is mediated by a single direction* (arXiv 2406.11717)
- Wu et al. 2025, *AxBench* (arXiv 2501.17148)
- Alain & Bengio 2016, *Understanding intermediate layers using linear classifier probes* (arXiv 1610.01644)
- *SteeringSafety* (arXiv 2509.13450)
- *SKOP: Activation steering via key-orthogonal projections* (arXiv 2605.06342)
