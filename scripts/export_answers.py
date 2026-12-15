"""Write one CSV row per MMLU question with every model's answers.

score_mmlu.py asks each question four times, with the options shifted by 0 to 3
positions, and saves the results per subject and model. This script turns those files
into one table that opens in a spreadsheet: the question, its options, the correct
answer, and for each model the answer it gave under each shift and its final answer.

Every answer is written as the letter of the option in the question's original order,
so "B" means the same option text in every column of a row.

Columns, per model (named by the part of its id after the slash):
    <model>_shift0 .. _shift3   the answer with the options shifted by 0 .. 3 positions
    <model>_majority            the option chosen under at least 3 of the 4 shifts, else blank
    <model>_plurality           the option chosen more often than any other, else blank

The first model is paired with each of the others, and each pair gets two columns,
<first>_vs_<other>_majority and _plurality, holding the question's group under that
rule: both_correct, same_wrong, different_wrong, one_correct or unstable (a model has
no answer under the rule).

subject and question_index identify the question: question_index is its position in
the subject's test split, the same number as `question` in the saved .npz files, where
the row for shift r of question q is 4 * q + r.

Letters are recomputed here instead of read from the saved probabilities. Those came
from bfloat16 logits, which are exactly equal for the top letters on several percent
of prompts, and argmax then picks the earliest letter. This script recomputes the four
letter logits in float64 from the saved final hidden state and the model's output
embedding rows for " A" to " D", and prints how many answers that changes.

Usage:
    python scripts/export_answers.py --mmlu results/mmlu --out results/mmlu/answers.csv \
        google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B Qwen/Qwen3-1.7B-Base
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_mmlu import LETTERS, UNSTABLE, letter_token_ids, per_question_answers, result_path  # noqa: E402


def short_name(model):
    return model.split("/")[-1]


def letter_unembedding(model_name):
    """Output-embedding rows for " A" to " D", as float64 (4 x hidden size)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    ids = letter_token_ids(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    rows = model.get_output_embeddings().weight[ids].detach().float().numpy().astype(np.float64)
    del model
    return rows


def recomputed_letters(npz, unembed):
    """Letter per prompt from float64 logits, plus checks against the saved probabilities."""
    saved = npz["letter_probs"].astype(np.float64)
    logits = npz["hidden"][:, -1].astype(np.float64) @ unembed.T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    def top_two_tied(p):
        top2 = np.sort(p, axis=1)[:, -2:]
        return top2[:, 0] == top2[:, 1]

    letters = probs.argmax(axis=1)
    tied_before = top_two_tied(saved)
    changed = letters != saved.argmax(axis=1)
    return letters, {
        "prompts": len(letters),
        "tied_in_saved": int(tied_before.sum()),
        "tied_after": int(top_two_tied(probs).sum()),
        "changed_where_tied": int((changed & tied_before).sum()),
        "changed_where_not_tied": int((changed & ~tied_before).sum()),
        "max_probability_difference": float(np.abs(probs - saved).max()),
    }


def group(x, y, answer):
    if x == UNSTABLE or y == UNSTABLE:
        return "unstable"
    if x == answer and y == answer:
        return "both_correct"
    if x == answer or y == answer:
        return "one_correct"
    return "same_wrong" if x == y else "different_wrong"


def letter(option):
    return "" if option == UNSTABLE else LETTERS[option]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="+", help="Hugging Face model ids; the first is paired with each other one")
    parser.add_argument("--mmlu", type=Path, default=Path("results/mmlu"), help="folder written by score_mmlu.py")
    parser.add_argument("--out", type=Path, required=True, help="CSV file to write")
    args = parser.parse_args()

    subjects = sorted(p.name for p in args.mmlu.iterdir() if p.is_dir())
    names = [short_name(m) for m in args.models]
    pairs = [(names[0], other) for other in names[1:]]

    header = ["subject", "question_index", "question"] + [f"option_{L}" for L in LETTERS] + ["correct_answer"]
    for n in names:
        header += [f"{n}_shift{r}" for r in range(4)] + [f"{n}_majority", f"{n}_plurality"]
    for a, b in pairs:
        header += [f"{a}_vs_{b}_majority", f"{a}_vs_{b}_plurality"]

    # Per model: every subject's per-prompt options and per-question answers.
    answers_by_model, checks = {}, {}
    for model, n in zip(args.models, names):
        unembed = letter_unembedding(model)
        per_subject, totals = {}, Counter()
        worst = 0.0
        letter_counts = np.zeros(4, dtype=int)
        for s in subjects:
            with np.load(result_path(args.mmlu, s, model)) as npz:
                letters, check = recomputed_letters(npz, unembed)
                question, rotation, answer = npz["question"], npz["rotation"], npz["answer"]
            assert (question == np.repeat(np.arange(len(answer)), 4)).all(), (model, s)
            assert (rotation == np.tile(np.arange(4), len(answer))).all(), (model, s)
            options = (letters + rotation) % 4
            majority, plurality = per_question_answers(options, question, len(answer))
            per_subject[s] = {"options": options.reshape(-1, 4), "majority": majority,
                              "plurality": plurality, "answer": answer}
            worst = max(worst, check.pop("max_probability_difference"))
            totals.update(check)
            letter_counts += np.bincount(letters, minlength=4)
        answers_by_model[n] = per_subject
        checks[n] = {**totals, "max_probability_difference": worst,
                     "letter_share": {L: round(float(c / letter_counts.sum()), 4)
                                      for L, c in zip(LETTERS, letter_counts)}}
        print(n, json.dumps(checks[n]), flush=True)

    counts = {f"{a}_vs_{b}_{rule}": Counter() for a, b in pairs for rule in ("majority", "plurality")}
    n_rows = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for s in subjects:
            test = load_dataset("cais/mmlu", s, split="test")
            first = answers_by_model[names[0]][s]
            assert list(test["answer"]) == first["answer"].tolist(), s
            for q, item in enumerate(test):
                row = [s, q, item["question"], *item["choices"], LETTERS[item["answer"]]]
                for n in names:
                    a = answers_by_model[n][s]
                    assert (a["answer"] == first["answer"]).all(), (n, s)
                    row += [LETTERS[o] for o in a["options"][q]] + [letter(a["majority"][q]), letter(a["plurality"][q])]
                for x, y in pairs:
                    for rule in ("majority", "plurality"):
                        g = group(answers_by_model[x][s][rule][q], answers_by_model[y][s][rule][q], item["answer"])
                        counts[f"{x}_vs_{y}_{rule}"][g] += 1
                        row.append(g)
                writer.writerow(row)
                n_rows += 1

    print(f"wrote {n_rows} questions from {len(subjects)} subjects to {args.out}")
    for key, c in counts.items():
        print(key, dict(c))


if __name__ == "__main__":
    main()
