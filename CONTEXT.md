# Project context (read this first)

Last updated: 2026-11-20, after the team meeting ([Granola note](https://notes.granola.ai/d/9215e544-3c3b-4644-be79-c318951a201b)). A summary so a new session or teammate can pick up without re-reading the chats.

## Course and deadlines

- COMS 4776 Neural Networks and Deep Learning (NNDL), Fall 2026, Columbia. Handout: `~/Downloads/project_handout-2.pdf`.
- Track: **exploratory research** (new method + comparison against at least one existing approach). Analysis-track framing also fits.
- Format: NeurIPS style. The course `.sty` is saved as `proposal/neurips_2026.sty`. Its footer ordinal is hard-coded "37th"; don't edit it.
- **Proposal**: max 2 pages, due Nov 12 2026, 2pm (Gradescope, not graded). Done.
- **Final report**: 4–6 pages + references + code to reproduce, due **Dec 14 2026, 2pm** (graded on NeurIPS criteria: Quality 40, Clarity 30, Originality 25, Significance 5; needs an algorithm box, equations or a theorem).
- **Team (3):** Uddhav Narayan Gilda (ug2158), Lucy Liu (jl6089), Robin Lee (sl5035). The final report must list each member's contributions.

## Topic

**"Do Different LLMs Make the Same Mistakes for the Same Internal Reasons?"**

### Current scope (team meeting, 2026-11-20). This overrides the proposal where they differ.

- The proposal was too broad for one month. **Narrowed:** find questions where models give the **same wrong answer**, then check whether their **internal representations are similar**.
- **Models: 400–700M parameters**, from **Qwen and Gemma**.
  - *To check:* Gemma may have no model in that range (Gemma 3: 270M, 1B; Gemma 2 starts at 2B). Qwen fits (Qwen2.5-0.5B, Qwen3-0.6B). Widen the range or pick another second family.
- **Activations:** full vector per token in one pass with TransformerLens, not channel by channel (100k+ channels is too expensive).
- **Baseline first:** replicate Kim et al.'s correlated-error results from their GitHub repo, then adapt the code to our representational-similarity approach.
- **Open decision:** the meeting only talked about comparing representations (CKA side). It is not decided whether **activation patching** (the proposal's main method, below) stays in. Decide before mapping the pipeline.

### Original method (from `proposal/proposal.tex`)

1. 3–4 open-weight LLMs, 1–3B (now 400–700M, see above), at least two families. Data: MMLU high-school computer science (100 test questions); add related subsets if shared errors are scarce. 4 option orderings; an error counts if the same wrong option wins a majority.
2. Logit difference `LD_m(q) = ℓ(w|q) − ℓ(c|q)` at the answer position.
3. Contrast prompt q′ replaces w with an implausible option of equal token length (keep only if the model answers c). Patch attention or MLP output per layer and token group from q′ into q:
   `E_m(q,k) = [LD(q) − LD(q | k←q′)] / [LD(q) − LD(q′)]`.
   Token groups: w, options after w, final position. Earlier tokens are identical under causal attention, so the question's contribution uses resample ablation.
4. Profile `p_m(q)`: mean E in 10 relative-depth bins × component type × token group. Similarity `S = Spearman ρ(p_m, p_m′)`.
   Compare same-wrong vs different-wrong pairs, within vs across families, with both-correct pairs as controls. Linear CKA over the questions in each group, as the representational baseline. Bootstrap CIs over questions.

Equation sources:
- LD: Wang et al. 2023 (IOI) and Zhang & Nanda 2024.
- E: Zhang & Nanda 2024, Heimersheim & Nanda 2024.
- ρ: Spearman 1904.
- CKA: Kornblith et al. 2019.
- The profile and S are our own design; say "we propose".

## Open issues to fix in the final report

- Subtract each model's mean profile before computing ρ. Otherwise all profiles look alike (late layers and final position dominate).
- Analyse a 2×2: same/different family × same/different wrong answer, so a family effect isn't mistaken for an error effect.
- Define "majority" of 4 orderings (≥3/4 or plurality). "Same wrong option" means the same option text, not the same letter. Say which ordering is patched.
- Don't mix contrast patching and resample ablation within a model pair. Drop the question or use one method for both.
- "Mechanisms" overclaims for an 80-number profile; prefer "causal profiles".
- Kim et al.: 60% is the **HELM** number (HF leaderboard mean is 42.3%). They explain correlation only through model-level traits (provider, architecture, accuracy), never internals, and don't control option order. Their Related Work cites **Wolfram & Schein (2025)** ("activations are consistent at similar depths across networks") as a possible mechanistic explanation. **Read and cite it; check overlap.**
- Citations: proposal uses a manual numeric list. For the final report, switch to BibTeX + `natbib` `unsrtnat` with full author names (from Google Scholar).
- Style option: the proposal uses `[preprint]` (names shown, "Preprint. Under review." footer). Keep it for the final report; never use `final`.

## Tools and compute (estimates, nothing run yet)

- **TransformerLens** for caching (and patching, if kept): `blocks.{l}.hook_attn_out`, `blocks.{l}.hook_mlp_out`, shape `[batch, pos, d_model]`; whole vectors at token positions, not channels. Runs on CPU or GPU (`device=`). Check the model is supported and its logits match Hugging Face. Fallback: **nnsight**.
- `datasets` (`cais/mmlu`, `high_school_computer_science`), `scipy.stats.spearmanr` / `bootstrap`, linear CKA in ~4 lines of NumPy.
- **Compute platform: RunPod**, not Colab or GCP. GCP releases the GPU when the VM stops, and getting one back can take ~30 min. GPU target: L4 or A100. Check credits and availability before committing.
- **VM checklist (from the meeting):** Linux; internet via NAT; shared access for all three Columbia emails; a backup image; BLAS preinstalled.
- **Credits:** the professor mentioned ~$100. All three members should email the TA to request them. One teammate offered to pay until the credits arrive.
- **Compute estimate:**
  - Original 1–3B plan with full patching: ~720k forward passes ≈ 7e17 FLOPs (~2 h on an A100).
  - At ~0.5B: roughly 4× less, ~1–2 h on an L4.
  - Representations only (no patching): minutes.
- Develop on the Mac first (Qwen2.5-0.5B, `device="mps"` or `"cpu"`, a few questions), then run on RunPod.

## Action items (from the 2026-11-20 meeting)

| Task | Owner |
|---|---|
| Share this context file so everyone stays aligned | Uddhav |
| Map the full pipeline: which parts of the Kim et al. code to change | Uddhav (per the meeting summary) |
| Share implementation code with the group for cross-checking when it's set up | Robin |
| Set up the RunPod VM; find Qwen and Gemma models; run first benchmarks | unassigned |
| Replicate the Kim et al. code as the baseline; share undergrad code on GitHub as a reference | unassigned |
| Email the professor with the narrowed scope; ask for a meeting before Thanksgiving (draft exists) | unassigned |
| Email the TA for compute credits | all three |

## Files in this repo

- `proposal/proposal.tex`, `proposal/neurips_2026.sty`, `proposal/proposal.pdf`: the team's proposal (3 authors, `[preprint]`, 2 pages). Scope has since been narrowed (see above). Rebuild: `cd proposal && tectonic -X compile proposal.tex`.
- `xai.py`, `test_xai.py`: early Grad-CAM / Integrated Gradients skeleton on ResNet18 (vision). **Not part of the topic**; keep as a Captum example or delete.
- `PROBLEM.md`: earlier candidate topic (probe-gated activation steering). **Not chosen.**
- `README.md`: still describes the old skeleton; update it to the topic.
- `.venv`: has torch, torchvision, captum, matplotlib. TransformerLens is not installed yet.
- Nothing is committed in git yet. Nothing is pushed.

## Next steps

1. Decide: is activation patching kept, or only representational similarity?
2. Pick models: confirm a Gemma (or other second-family) model in 400–700M, plus Qwen.
3. Set up RunPod; request TA credits.
4. Clone the Kim et al. repo and reproduce one result; map what to change (Uddhav).
5. Step-1 script: answer MMLU HS-CS in 4 orderings per model; count shared-error questions.
6. Read Wolfram & Schein (2025) and check overlap.
7. Extract activations with TransformerLens; CKA (+ patching if kept); bootstrap; final report in BibTeX/`unsrtnat`.
