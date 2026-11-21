"""Score base language models on one MMLU subject with rotated answer options.

Each test question is asked four times, with the options rotated so that every option
appears once under each letter. The prompt is the standard 5-shot MMLU format, and a
model's answer is whichever of " A", " B", " C", " D" it gives the highest probability
right after "Answer:". The same forward pass keeps every layer's hidden state at that
last prompt token.

The first model listed is paired with each of the others, and every question is put
into one group per pair: both correct, same wrong answer, different wrong answers, one
correct, or unstable (a model with no answer it gives in at least 3 of the 4 orderings).

Usage:
    python scripts/score_mmlu.py --out results/hs_cs \
        google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B Qwen/Qwen3-1.7B-Base
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = ["A", "B", "C", "D"]
N_SHOT = 5
UNSTABLE = -1


def format_question(question, choices, answer_letter=None):
    lines = [question.strip()]
    lines += [f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices)]
    lines.append(f"Answer: {answer_letter}" if answer_letter else "Answer:")
    return "\n".join(lines)


def build_prefix(subject, dev):
    header = (
        "The following are multiple choice questions (with answers) about "
        f"{subject.replace('_', ' ')}.\n\n"
    )
    shots = [
        format_question(row["question"], row["choices"], LETTERS[row["answer"]])
        for row in dev.select(range(N_SHOT))
    ]
    return header + "\n\n".join(shots) + "\n\n"


def rotate(choices, rotation):
    # The option shown under letter j is original option (j + rotation) % 4.
    return [choices[(j + rotation) % 4] for j in range(4)]


def letter_token_ids(tokenizer):
    ids = []
    for letter in LETTERS:
        tokens = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(
                f"{tokenizer.name_or_path}: ' {letter}' encodes to {len(tokens)} tokens, expected 1"
            )
        ids.append(tokens[0])
    return ids


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.inference_mode()
def score_model(name, prefix, test, device):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    letter_ids = letter_token_ids(tokenizer)
    print(f"{name}: loaded as {type(model).__name__}, letter token ids {letter_ids}", flush=True)

    question, rotation, probs, hidden, n_tokens = [], [], [], [], []
    for q, row in enumerate(test):
        for r in range(4):
            prompt = prefix + format_question(row["question"], rotate(row["choices"], r))
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            out = model(**inputs, output_hidden_states=True)
            letter_logits = out.logits[0, -1, letter_ids].float()
            probs.append(torch.softmax(letter_logits, dim=-1).cpu().numpy())
            # float32, not float16: some of Gemma 3's later-layer activations exceed float16's range.
            last_token = torch.stack([h[0, -1] for h in out.hidden_states])
            hidden.append(last_token.float().cpu().numpy())
            question.append(q)
            rotation.append(r)
            n_tokens.append(inputs["input_ids"].shape[1])

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "question": np.array(question),
        "rotation": np.array(rotation),
        "letter_probs": np.stack(probs),
        "hidden": np.stack(hidden),
        "n_tokens": np.array(n_tokens),
    }


def chosen_options(result):
    """Original index of the option picked in each prompt."""
    letter = result["letter_probs"].argmax(axis=1)
    return (letter + result["rotation"]) % 4


def per_question_answers(result, n_questions):
    """Majority answer (picked in at least 3 of 4 orderings) and plurality answer
    (picked more often than any other option) per question; UNSTABLE when there is none."""
    options = chosen_options(result)
    majority = np.full(n_questions, UNSTABLE)
    plurality = np.full(n_questions, UNSTABLE)
    for q in range(n_questions):
        counts = Counter(options[result["question"] == q]).most_common()
        if counts[0][1] >= 3:
            majority[q] = counts[0][0]
        if len(counts) == 1 or counts[0][1] > counts[1][1]:
            plurality[q] = counts[0][0]
    return majority, plurality


def model_summary(result, answers):
    letters = result["letter_probs"].argmax(axis=1)
    correct = chosen_options(result) == answers[result["question"]]
    majority, plurality = per_question_answers(result, len(answers))
    return {
        "accuracy_over_prompts": float(correct.mean()),
        "letter_share": {L: float((letters == i).mean()) for i, L in enumerate(LETTERS)},
        "majority": {
            "correct": int((majority == answers).sum()),
            "unstable": int((majority == UNSTABLE).sum()),
        },
        "plurality": {
            "correct": int((plurality == answers).sum()),
            "unstable": int((plurality == UNSTABLE).sum()),
        },
        "layers_including_embeddings": int(result["hidden"].shape[1]),
        "hidden_size": int(result["hidden"].shape[2]),
        "prompt_tokens_mean": float(result["n_tokens"].mean()),
    }


def pair_groups(a, b, answers):
    groups = Counter()
    for x, y, ans in zip(a, b, answers):
        if x == UNSTABLE or y == UNSTABLE:
            groups["unstable"] += 1
        elif x == ans and y == ans:
            groups["both_correct"] += 1
        elif x == ans or y == ans:
            groups["one_correct"] += 1
        elif x == y:
            groups["same_wrong"] += 1
        else:
            groups["different_wrong"] += 1
    both_wrong = groups["same_wrong"] + groups["different_wrong"]
    summary = {k: groups[k] for k in
               ["both_correct", "same_wrong", "different_wrong", "one_correct", "unstable"]}
    # Kim et al.'s statistic: how often two models that are both wrong give the same answer.
    summary["agreement_when_both_wrong"] = groups["same_wrong"] / both_wrong if both_wrong else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="+", help="Hugging Face model ids; the first is paired with each other one")
    parser.add_argument("--subject", default="high_school_computer_science")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="score only the first N test questions")
    args = parser.parse_args()

    test = load_dataset("cais/mmlu", args.subject, split="test")
    if args.limit:
        test = test.select(range(args.limit))
    dev = load_dataset("cais/mmlu", args.subject, split="dev")
    prefix = build_prefix(args.subject, dev)
    answers = np.array(test["answer"])
    device = pick_device()
    args.out.mkdir(parents=True, exist_ok=True)

    per_question = {}
    summary = {"subject": args.subject, "questions": len(test), "device": device, "models": {}, "pairs": {}}
    for name in args.models:
        start = time.time()
        result = score_model(name, prefix, test, device)
        np.savez(args.out / f"{name.replace('/', '__')}.npz", answer=answers, **result)
        summary["models"][name] = model_summary(result, answers)
        summary["models"][name]["seconds"] = round(time.time() - start, 1)
        per_question[name] = per_question_answers(result, len(test))
        print(json.dumps({name: summary["models"][name]}, indent=2), flush=True)

    reference = args.models[0]
    for other in args.models[1:]:
        summary["pairs"][f"{reference} | {other}"] = {
            rule: pair_groups(per_question[reference][i], per_question[other][i], answers)
            for i, rule in enumerate(["majority", "plurality"])
        }

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["pairs"], indent=2))


if __name__ == "__main__":
    main()
