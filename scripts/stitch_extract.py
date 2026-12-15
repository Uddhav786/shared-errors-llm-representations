"""Reshape saved MMLU hidden states into one array per layer, plus a per-prompt table.

score_mmlu.py saves, per subject and model, the last-token hidden state at every layer
for each of the 4 option rotations of every test question. The probing and stitching
analysis needs the opposite layout: one (prompts x hidden size) array per layer across
all subjects, which it can memory-map. This script reads every subject once and writes

    <out>/<model>/layer_<k>.npy   float32, shape (n_prompts, hidden), k = 0 .. L
    <out>/prompts.csv             one row per prompt, in the same order for every model

Index 0 is the embedding output and index k the output of block k. The last index (L)
is the final hidden state after the model's final norm, not the raw output of block L.

Letter probabilities: score_mmlu.py computes them from bfloat16 logits, which tie
exactly on several percent of prompts; argmax then always picks the earliest letter,
a spurious bias toward "A". With --relabel, this script recomputes the four letter
logits in float32 from the saved final hidden state (after the final norm) and the
unembedding rows saved by stitch_generic.py, rewrites prompts.csv from them, and
reports how many prompts change letter. Run it after stitch_generic.py.

prompts.csv holds, per prompt: subject, a question id unique across subjects, the
question's index inside its subject, the rotation, the correct option, and for each
model its chosen letter, chosen option (original option index), whether it is correct,
the probability of every letter (normalised over A-D) and the margin between its top
two letters.

Usage:
    python scripts/stitch_extract.py --mmlu results/mmlu --out results/stitch/mmlu \
        google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mmlu import result_path  # noqa: E402


def model_key(name):
    return name.replace("/", "__")


def prompt_columns(npz):
    """Per-prompt letter, option, correctness, probabilities and margin for one saved file."""
    probs = npz["letter_probs"].astype(np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    letter = probs.argmax(axis=1)
    option = (letter + npz["rotation"]) % 4
    top2 = np.sort(probs, axis=1)[:, -2:]
    return {
        "letter": letter,
        "option": option,
        "correct": (option == npz["answer"][npz["question"]]).astype(int),
        "margin": top2[:, 1] - top2[:, 0],
        "probs": probs,
    }


def float32_letter_probs(final_state, unembed):
    """Softmax over A-D of logits computed in float64 from the post-norm final state."""
    logits = final_state.astype(np.float64) @ unembed.T.astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def relabel(args):
    import pandas as pd
    meta = pd.read_csv(args.out / "prompts.csv")
    old = meta.copy()
    for j, m in enumerate(args.models):
        d = args.out / model_key(m)
        last = max(int(f.stem.split("_")[1]) for f in d.glob("layer_*.npy"))
        final = np.load(d / f"layer_{last}.npy", mmap_mode="r")
        with np.load(args.lens / f"{model_key(m)}.npz") as z:
            unembed = z["unembed"]
        probs = np.concatenate([float32_letter_probs(np.asarray(final[i:i + 4096]), unembed)
                                for i in range(0, len(meta), 4096)])
        top2 = np.sort(probs, axis=1)[:, -2:]
        letter = probs.argmax(axis=1)
        option = (letter + meta["rotation"].to_numpy()) % 4
        ties_before = int((old[f"margin_{j}"] == 0).sum())
        meta[f"letter_{j}"] = letter
        meta[f"option_{j}"] = option
        meta[f"correct_{j}"] = (option == meta["answer"].to_numpy()).astype(int)
        meta[f"margin_{j}"] = top2[:, 1] - top2[:, 0]
        for t, L in enumerate("ABCD"):
            meta[f"p{L}_{j}"] = probs[:, t]
        changed = (letter != old[f"letter_{j}"].to_numpy())
        tied = (old[f"margin_{j}"] == 0).to_numpy()
        print(f"{m}: {ties_before} prompts tied in bfloat16; {int((meta[f'margin_{j}'] == 0).sum())} tied in float32; "
              f"letter changed on {int(changed.sum())} prompts ({int(changed[tied].sum())} of them tied before, "
              f"{int(changed[~tied].sum())} not); accuracy {old[f'correct_{j}'].mean():.4f} -> {meta[f'correct_{j}'].mean():.4f}; "
              f"letter shares {np.bincount(letter, minlength=4) / len(letter)}")
    meta.to_csv(args.out / "prompts.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--mmlu", type=Path, default=Path("results/mmlu"))
    parser.add_argument("--out", type=Path, default=Path("results/stitch/mmlu"))
    parser.add_argument("--relabel", action="store_true",
                        help="only recompute letters in float32 and rewrite prompts.csv")
    parser.add_argument("--lens", type=Path, default=Path("results/stitch/generic/lens"))
    args = parser.parse_args()
    if args.relabel:
        relabel(args)
        return

    subjects = sorted(p.name for p in args.mmlu.iterdir() if p.is_dir())
    # First pass: sizes and consistency of prompt order across models.
    sizes, shapes = [], {}
    for s in subjects:
        refs = []
        for m in args.models:
            with np.load(result_path(args.mmlu, s, m)) as npz:
                refs.append((npz["question"], npz["rotation"], npz["answer"]))
                shapes[m] = npz["hidden"].shape[1:]
        for q, r, a in refs[1:]:
            assert (q == refs[0][0]).all() and (r == refs[0][1]).all() and (a == refs[0][2]).all(), s
        sizes.append(len(refs[0][0]))
    n = sum(sizes)
    print(f"{len(subjects)} subjects, {n} prompts; shapes {shapes}", flush=True)

    arrays = {}
    for m in args.models:
        d = args.out / model_key(m)
        d.mkdir(parents=True, exist_ok=True)
        n_layers, hidden = shapes[m]
        arrays[m] = [np.lib.format.open_memmap(d / f"layer_{k}.npy", mode="w+", dtype=np.float32,
                                               shape=(n, hidden)) for k in range(n_layers)]

    rows, start, qid_offset = [], 0, 0
    for s, size in zip(subjects, sizes):
        cols = {}
        for m in args.models:
            with np.load(result_path(args.mmlu, s, m)) as npz:
                hidden = npz["hidden"]
                for k, arr in enumerate(arrays[m]):
                    arr[start:start + size] = hidden[:, k]
                cols[m] = prompt_columns(npz)
                question, rotation, answer = npz["question"], npz["rotation"], npz["answer"]
        for i in range(size):
            row = {"subject": s, "qid": qid_offset + int(question[i]), "local_q": int(question[i]),
                   "rotation": int(rotation[i]), "answer": int(answer[question[i]])}
            for j, m in enumerate(args.models):
                c = cols[m]
                row.update({f"letter_{j}": int(c["letter"][i]), f"option_{j}": int(c["option"][i]),
                            f"correct_{j}": int(c["correct"][i]), f"margin_{j}": float(c["margin"][i])})
                row.update({f"p{L}_{j}": float(c["probs"][i, t]) for t, L in enumerate("ABCD")})
            rows.append(row)
        start += size
        qid_offset += len(answer)
        print(f"{s}: {size} prompts", flush=True)

    for m in args.models:
        for arr in arrays[m]:
            arr.flush()
    with open(args.out / "prompts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "models.txt").write_text("\n".join(args.models) + "\n")
    print(f"wrote {len(rows)} rows; model index 0 = {args.models[0]}, 1 = {args.models[1]}")


if __name__ == "__main__":
    main()
