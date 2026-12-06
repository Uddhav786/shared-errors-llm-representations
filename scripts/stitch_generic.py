"""Collect hidden states of two models on the same generic text, for fitting translators.

A translator maps one model's hidden states into another's. It is fitted only on text
unrelated to MMLU, so that it learns how the two spaces line up in general and nothing
about which answer either model picks.

The text is Wikipedia articles from wikitext-103, cut into snippets of about 600
tokens, roughly the length of the 5-shot MMLU prompts. Both models read the same
snippet. The two tokenizers split text differently, so token positions do not line up;
instead a row is taken at a character position where both tokenizers end a token, so
both models have read exactly the same text up to that point. Positions in the first
64 tokens are skipped (very short context, and the first tokens act as attention sinks
with unusual activations). Each snippet gives up to --per-snippet rows.

Outputs, in <out>:
    <model>/layer_<k>.npy   float32 (rows, hidden), k = 0 .. L, same convention as
                            score_mmlu.py (0 = embeddings, L = after the final norm)
    rows.csv                snippet id, article id and character offset of every row
    lens/<model>.npz        final norm weight and the unembedding rows of " A".." D",
                            for a logit-lens reading of intermediate layers

With --suffix (for example "\nAnswer:"), each snippet is instead cut to a random length
(--min-chars to --chars), the suffix is appended, and one row is taken at the final
token. Every row then sits on the same token, as every MMLU state sits on the ":" after
"Answer", so the rows differ only in the text read before it, as MMLU prompts do. Rows
in the default mode differ mostly in which token they sit on, which MMLU states never
do. Only the final position's logits are computed (the vocabulary is 262k tokens, so
full logits for a batch would not fit in memory). Snippets are run in batches, padded on the right: with causal attention, padding
after a token does not change that token's states (checked on a few snippets).

Before collecting, it re-runs a few saved MMLU prompts and checks that the hidden
states match the saved ones, so both sources come from the same extraction.

Usage:
    python scripts/stitch_generic.py --out results/stitch/generic \
        google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mmlu import (format_question, letter_token_ids, load_subject,  # noqa: E402
                        result_path, rotate)

MIN_TOKEN = 64


def clean_wikitext(text):
    """Undo wikitext's tokenisation artefacts (' @-@ ', spaces before punctuation)."""
    text = re.sub(r" @(.)@ ", r"\1", text)
    text = re.sub(r" ([,.;:!?)\]'])", r"\1", text)
    text = re.sub(r"([(\[]) ", r"\1", text)
    return text.replace(" n't", "n't").replace(" 's", "'s")


def make_snippets(n_snippets, chars, seed, with_articles=False):
    """Snippets of about `chars` characters of running article text, cut at a word boundary.

    With with_articles=True, also returns the article index of every snippet; snippets of
    the same article must stay in the same cross-validation fold.
    """
    lines = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
    # Join the paragraphs of each article (a line " = Title = " starts a new article),
    # then cut the article into consecutive chunks; at most 3 chunks per article.
    chunks, article, article_of = [], [], []
    n_articles = [0]

    def flush():
        text = "\n".join(article)
        for _ in range(3):
            if len(text) < chars:
                break
            cut = text.rfind(" ", 0, chars)
            chunks.append(text[:cut])
            article_of.append(n_articles[0])
            text = text[cut + 1:]
        n_articles[0] += 1

    for line in lines:
        line = line.strip()
        if line.startswith("= ") and not line.startswith("= ="):
            flush()
            article = []
        elif line and not line.startswith("="):
            article.append(clean_wikitext(line))
        if len(chunks) >= 5 * n_snippets:
            break
    flush()
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(chunks), size=min(n_snippets, len(chunks)), replace=False)
    picked = sorted(pick)
    if with_articles:
        return [chunks[i] for i in picked], [article_of[i] for i in picked]
    return [chunks[i] for i in picked]


def shared_positions(tokenizers, text, per_snippet, rng):
    """Token indices, one list per tokenizer, at character offsets where all of them end a token."""
    ends = []
    for tok in tokenizers:
        enc = tok(text, return_offsets_mapping=True)
        ends.append({end: i for i, (start, end) in enumerate(enc["offset_mapping"])
                     if end > start and i >= MIN_TOKEN})
    common = sorted(set.intersection(*[set(e) for e in ends]))
    if len(common) > per_snippet:
        common = sorted(rng.choice(common, size=per_snippet, replace=False).tolist())
    return common, [[e[c] for c in common] for e in ends]


def load_model(name, device):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    return tokenizer, model


def final_norm(model):
    decoder = model.get_decoder()
    return decoder.norm, decoder.layers[-1]


@torch.inference_mode()
def check_against_saved(name, tokenizer, model, mmlu, device):
    """Recompute 4 saved MMLU prompts; hidden states must match, and the lens must reproduce the logits."""
    test, prefix = load_subject("high_school_computer_science", limit=1)
    row = test[0]
    with np.load(result_path(mmlu, "high_school_computer_science", name)) as npz:
        saved = npz["hidden"][:4]
    norm, last_block = final_norm(model)
    captured = {}
    handle = last_block.register_forward_hook(lambda m, a, o: captured.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    letter_ids = letter_token_ids(tokenizer)
    worst = 0.0
    for r in range(4):
        prompt = prefix + format_question(row["question"], rotate(row["choices"], r))
        out = model(**tokenizer(prompt, return_tensors="pt").to(device), output_hidden_states=True)
        fresh = torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy()
        rel = np.abs(fresh - saved[r]).max(axis=1) / (np.abs(saved[r]).max(axis=1) + 1e-6)
        worst = max(worst, float(rel.max()))
        lens = lens_logits(captured["h"][0, -1].float().cpu().numpy()[None], lens_params(model, tokenizer))
        assert lens.argmax() == out.logits[0, -1, letter_ids].argmax().item(), "lens does not reproduce the logits"
    handle.remove()
    print(f"{name}: max relative difference to saved MMLU states {worst:.2e}; lens reproduces the letter", flush=True)
    assert worst < 0.05, "fresh hidden states do not match the saved ones"


def lens_params(model, tokenizer):
    norm, _ = final_norm(model)
    kind = type(norm).__name__
    return {
        "norm_weight": norm.weight.float().detach().cpu().numpy(),
        "eps": float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6))),
        "offset_one": "Gemma" in kind,  # Gemma's RMSNorm multiplies by (1 + weight)
        "unembed": model.get_output_embeddings().weight[letter_token_ids(tokenizer)].float().detach().cpu().numpy(),
    }


def lens_logits(h, params):
    """Letter logits from block outputs h (rows x hidden): final RMSNorm, then the unembedding."""
    h = h.astype(np.float64)
    normed = h / np.sqrt((h ** 2).mean(axis=1, keepdims=True) + params["eps"])
    scale = 1.0 + params["norm_weight"] if params["offset_one"] else params["norm_weight"]
    return (normed * scale) @ params["unembed"].T


def collect_suffix_rows(args, names):
    """One row per snippet: the final token of a random-length snippet followed by args.suffix."""
    snippets, articles = make_snippets(args.snippets, args.chars, args.seed, with_articles=True)
    rng = np.random.default_rng(args.seed)
    texts = []
    for text in snippets:
        cut = text.rfind(" ", 0, int(rng.integers(args.min_chars, args.chars)))
        texts.append(text[:cut] + args.suffix)
    n = len(texts)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "rows.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["snippet", "article", "chars"])
        writer.writeheader()
        writer.writerows({"snippet": i, "article": a, "chars": len(t)} for i, (t, a) in enumerate(zip(texts, articles)))
    print(f"{n} snippets ending in {args.suffix!r}", flush=True)
    for name in names:
        tokenizer, model = load_model(name, "cuda")
        tokenizer.padding_side = "right"
        lengths = np.array([len(tokenizer(t)["input_ids"]) for t in texts])
        order = np.argsort(lengths)
        d = args.out / name.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        arrays = None
        with torch.inference_mode():
            # check: batched, right-padded states equal one-at-a-time states
            probe = list(order[:: max(1, n // 4)][:4])
            batch = tokenizer([texts[i] for i in probe], return_tensors="pt", padding=True).to("cuda")
            out = model(**batch, output_hidden_states=True, logits_to_keep=1)
            for b, i in enumerate(probe):
                single = model(**tokenizer(texts[i], return_tensors="pt").to("cuda"), output_hidden_states=True, logits_to_keep=1)
                last = lengths[i] - 1
                for k in (1, len(out.hidden_states) // 2, len(out.hidden_states) - 1):
                    x, y = out.hidden_states[k][b, last].float(), single.hidden_states[k][0, -1].float()
                    rel = ((x - y).abs().max() / y.abs().max()).item()
                    assert rel < 0.05, f"batched state differs from single at layer {k}: {rel}"
            print(f"{name}: batched states match single-snippet states", flush=True)
            for start in range(0, n, args.batch):
                idx = order[start:start + args.batch]
                batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
                out = model(**batch, output_hidden_states=True, logits_to_keep=1)
                pos = torch.as_tensor(lengths[idx] - 1, device="cuda")
                rows = torch.arange(len(idx), device="cuda")
                states = torch.stack([h[rows, pos] for h in out.hidden_states]).float().cpu().numpy()
                if arrays is None:
                    arrays = [np.lib.format.open_memmap(d / f"layer_{k}.npy", mode="w+", dtype=np.float32,
                                                        shape=(n, states.shape[2])) for k in range(states.shape[0])]
                for k, arr in enumerate(arrays):
                    arr[idx] = states[k]
                if (start // args.batch) % 200 == 0:
                    print(f"{name}: {start}/{n}", flush=True)
        for arr in arrays:
            arr.flush()
        del model
        torch.cuda.empty_cache()
    print("done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs=2)
    parser.add_argument("--out", type=Path, default=Path("results/stitch/generic"))
    parser.add_argument("--mmlu", type=Path, default=Path("results/mmlu"))
    parser.add_argument("--snippets", type=int, default=4000)
    parser.add_argument("--chars", type=int, default=2800)
    parser.add_argument("--per-snippet", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suffix", help='append this to every snippet and keep only its final token, e.g. "\\nAnswer:"')
    parser.add_argument("--min-chars", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    device = "cuda"
    if args.suffix:
        args.suffix = args.suffix.encode().decode("unicode_escape")
        collect_suffix_rows(args, args.models)
        return

    tokenizers = [AutoTokenizer.from_pretrained(m) for m in args.models]
    snippets, articles = make_snippets(args.snippets, args.chars, args.seed, with_articles=True)
    rng = np.random.default_rng(args.seed)
    plan, rows = [], []
    for s, text in enumerate(snippets):
        chars, idx = shared_positions(tokenizers, text, args.per_snippet, rng)
        plan.append(idx)
        rows += [{"snippet": s, "article": articles[s], "char_end": c} for c in chars]
    n = len(rows)
    print(f"{len(snippets)} snippets, {n} aligned rows", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "rows.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["snippet", "article", "char_end"])
        writer.writeheader()
        writer.writerows(rows)

    for j, name in enumerate(args.models):
        tokenizer, model = load_model(name, device)
        check_against_saved(name, tokenizer, model, args.mmlu, device)
        (args.out / "lens").mkdir(exist_ok=True)
        np.savez(args.out / "lens" / f"{name.replace('/', '__')}.npz", **lens_params(model, tokenizer))
        d = args.out / name.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        arrays = None
        start = 0
        with torch.inference_mode():
            for s, text in enumerate(snippets):
                idx = plan[s][j]
                if not idx:
                    continue
                out = model(**tokenizer(text, return_tensors="pt").to(device), output_hidden_states=True)
                states = torch.stack([h[0, idx] for h in out.hidden_states]).float().cpu().numpy()
                if arrays is None:
                    arrays = [np.lib.format.open_memmap(d / f"layer_{k}.npy", mode="w+", dtype=np.float32,
                                                        shape=(n, states.shape[2]))
                              for k in range(states.shape[0])]
                for k, arr in enumerate(arrays):
                    arr[start:start + len(idx)] = states[k]
                start += len(idx)
                if s % 500 == 0:
                    print(f"{name}: snippet {s}/{len(snippets)}", flush=True)
        assert start == n
        for arr in arrays:
            arr.flush()
        del model
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
