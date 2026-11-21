"""Score base language models on MMLU with rotated answer options.

Each test question is asked four times, with the options rotated so that every option
appears once under each letter. The prompt is the standard 5-shot MMLU format, and a
model's answer is whichever of " A", " B", " C", " D" it gives the highest probability
right after "Answer:". The same forward pass keeps every layer's hidden state at that
last prompt token.

The first model listed is paired with each of the others, and every question is put
into one group per pair: both correct, same wrong answer, different wrong answers, one
correct, or unstable (a model has no answer under the rule in use). Two rules give a
model's answer to a question: majority (the same option in at least 3 of the 4
orderings) and plurality (an option picked more often than any other).

Results are saved per subject as <out>/<subject>/<model>.npz. Subjects already saved
are skipped, so an interrupted run continues where it stopped. summary.json covers
every subject in the run.

Usage:
    python scripts/score_mmlu.py --out results/mmlu --subjects all \
        google/gemma-3-4b-pt Qwen/Qwen2.5-1.5B Qwen/Qwen3-1.7B-Base
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import get_dataset_config_names, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = ["A", "B", "C", "D"]
N_SHOT = 5
UNSTABLE = -1
GROUPS = ["both_correct", "same_wrong", "different_wrong", "one_correct", "unstable"]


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


def mmlu_subjects():
    return [name for name in get_dataset_config_names("cais/mmlu")
            if name not in ("all", "auxiliary_train")]


def load_subject(subject, limit=None):
    test = load_dataset("cais/mmlu", subject, split="test")
    if limit:
        test = test.select(range(min(limit, len(test))))
    dev = load_dataset("cais/mmlu", subject, split="dev")
    return test, build_prefix(subject, dev)


def result_path(out, subject, model_name):
    return out / subject / f"{model_name.replace('/', '__')}.npz"


@torch.inference_mode()
def score_subject(model, tokenizer, letter_ids, prefix, test, device):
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
    return {
        "question": np.array(question),
        "rotation": np.array(rotation),
        "letter_probs": np.stack(probs),
        "hidden": np.stack(hidden),
        "n_tokens": np.array(n_tokens),
    }


def score_model(name, data, out, device):
    todo = [s for s in data if not result_path(out, s, name).exists()]
    print(f"{name}: {len(data) - len(todo)} subjects already saved, {len(todo)} to score", flush=True)
    if not todo:
        return
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    letter_ids = letter_token_ids(tokenizer)
    print(f"{name}: loaded as {type(model).__name__}, letter token ids {letter_ids}", flush=True)
    for i, subject in enumerate(todo, 1):
        test, prefix = data[subject]
        start = time.time()
        result = score_subject(model, tokenizer, letter_ids, prefix, test, device)
        path = result_path(out, subject, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, answer=np.array(test["answer"]), **result)
        print(f"{name}: [{i}/{len(todo)}] {subject}, {len(test)} questions, "
              f"{time.time() - start:.0f}s", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()


def per_question_answers(options, question, n_questions):
    """Majority and plurality answer per question (original option index), UNSTABLE if none."""
    majority = np.full(n_questions, UNSTABLE)
    plurality = np.full(n_questions, UNSTABLE)
    for q in range(n_questions):
        counts = Counter(options[question == q].tolist()).most_common()
        if counts[0][1] >= 3:
            majority[q] = counts[0][0]
        if len(counts) == 1 or counts[0][1] > counts[1][1]:
            plurality[q] = counts[0][0]
    return majority, plurality


def question_stats(npz):
    """Per-prompt letters and correctness, and per-question answers, for one saved file."""
    letters = npz["letter_probs"].argmax(axis=1)
    options = (letters + npz["rotation"]) % 4
    answers = npz["answer"]
    majority, plurality = per_question_answers(options, npz["question"], len(answers))
    return {
        "letters": letters,
        "correct": options == answers[npz["question"]],
        "majority": majority,
        "plurality": plurality,
        "answers": answers,
        "n_tokens": npz["n_tokens"],
    }


def model_summary(stats):
    answers = stats["answers"]
    return {
        "accuracy_over_prompts": float(stats["correct"].mean()),
        "letter_share": {L: float((stats["letters"] == i).mean()) for i, L in enumerate(LETTERS)},
        **{rule: {"correct": int((stats[rule] == answers).sum()),
                  "unstable": int((stats[rule] == UNSTABLE).sum())}
           for rule in ("majority", "plurality")},
        "prompt_tokens_mean": float(stats["n_tokens"].mean()),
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
    summary = {k: groups[k] for k in GROUPS}
    both_wrong = groups["same_wrong"] + groups["different_wrong"]
    # Kim et al.'s statistic: how often two models that are both wrong give the same answer.
    summary["agreement_when_both_wrong"] = groups["same_wrong"] / both_wrong if both_wrong else None
    return summary


def summarize(models, subjects, out):
    reference, others = models[0], models[1:]
    per_subject, totals = {}, {m: [] for m in models}
    for subject in subjects:
        stats = {}
        for m in models:
            with np.load(result_path(out, subject, m)) as npz:
                stats[m] = question_stats(npz)
            totals[m].append(stats[m])
        answers = stats[reference]["answers"]
        per_subject[subject] = {
            "questions": len(answers),
            "accuracy_over_prompts": {m: float(stats[m]["correct"].mean()) for m in models},
            "pairs": {f"{reference} | {o}": {
                rule: pair_groups(stats[reference][rule], stats[o][rule], answers)
                for rule in ("majority", "plurality")} for o in others},
        }

    combined = {m: {k: np.concatenate([s[k] for s in totals[m]]) for k in totals[m][0]} for m in models}
    answers = combined[reference]["answers"]
    hidden_shapes = {}
    for m in models:
        with np.load(result_path(out, subjects[0], m)) as npz:
            hidden_shapes[m] = list(npz["hidden"].shape[1:])
    return {
        "subjects": len(subjects),
        "questions": len(answers),
        "models": {m: {**model_summary(combined[m]),
                       "layers_including_embeddings": hidden_shapes[m][0],
                       "hidden_size": hidden_shapes[m][1]} for m in models},
        "pairs": {f"{reference} | {o}": {
            rule: pair_groups(combined[reference][rule], combined[o][rule], answers)
            for rule in ("majority", "plurality")} for o in others},
        "by_subject": per_subject,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="+", help="Hugging Face model ids; the first is paired with each other one")
    parser.add_argument("--subjects", nargs="+", default=["high_school_computer_science"],
                        help='MMLU subject names, or "all" for all 57')
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="score only the first N test questions of each subject")
    args = parser.parse_args()

    subjects = mmlu_subjects() if args.subjects == ["all"] else args.subjects
    data = {s: load_subject(s, args.limit) for s in subjects}
    device = pick_device()
    print(f"{len(subjects)} subjects, {sum(len(t) for t, _ in data.values())} questions, device {device}",
          flush=True)

    for name in args.models:
        score_model(name, data, args.out, device)

    summary = summarize(args.models, subjects, args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("subjects", "questions", "models", "pairs")}, indent=2))


if __name__ == "__main__":
    main()
