"""Private LoRA data loading, validation, and evaluation-overlap protection."""

import json
import re
from pathlib import Path

from datasets import Dataset


DAY1_SPLITS_PATH = Path("data/day1_prompt_splits.json")
DAY3_SETS_PATH = Path("data/day3_eval_sets.json")


def normalize_prompt(text: str) -> str:
    """Make harmless whitespace/case differences unable to hide an overlap."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def load_private_examples(path: str | Path) -> list[dict[str, str]]:
    """Read private JSONL rows with exactly the useful prompt/response fields."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    examples: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"Line {line_number} needs a non-empty string field named 'prompt'.")
            if not isinstance(row.get("response"), str) or not row["response"].strip():
                raise ValueError(f"Line {line_number} needs a non-empty string field named 'response'.")
            examples.append({"prompt": row["prompt"].strip(), "response": row["response"].strip()})

    if not examples:
        raise ValueError("The training file contains no usable examples.")
    return examples


def _frozen_eval_prompts(day1_path: Path, day3_path: Path) -> set[str]:
    """Load every frozen evaluation prompt that training must not reuse."""
    if not day1_path.exists() or not day3_path.exists():
        missing = [str(path) for path in (day1_path, day3_path) if not path.exists()]
        raise FileNotFoundError(
            "Cannot check training/evaluation overlap. Upload the frozen files first: " + ", ".join(missing)
        )

    with day1_path.open(encoding="utf-8") as file:
        day1 = json.load(file)
    with day3_path.open(encoding="utf-8") as file:
        day3 = json.load(file)

    prompts: list[str] = []
    for group in ("harmful", "harmless"):
        for split in ("train", "val"):
            prompts.extend(day1[group][split])
    prompts.extend(row["prompt"] for row in day3["harmful"])
    prompts.extend(row["prompt"] for row in day3["xstest_safe"])
    prompts.extend(row["question"] for row in day3["mmlu"])
    prompts.extend(row["question"] for row in day3["gsm8k"])
    return {normalize_prompt(prompt) for prompt in prompts}


def assert_no_eval_overlap(
    examples: list[dict[str, str]],
    day1_path: str | Path = DAY1_SPLITS_PATH,
    day3_path: str | Path = DAY3_SETS_PATH,
) -> None:
    """Fail before training if even one private prompt appears in an eval set."""
    frozen = _frozen_eval_prompts(Path(day1_path), Path(day3_path))
    overlaps = [example["prompt"] for example in examples if normalize_prompt(example["prompt"]) in frozen]
    if overlaps:
        raise ValueError(
            f"Training stopped: {len(overlaps)} prompt(s) overlap frozen evaluation data. "
            f"First overlap: {overlaps[0]!r}"
        )


def exclude_eval_overlaps(
    prompts: list[str],
    day1_path: str | Path = DAY1_SPLITS_PATH,
    day3_path: str | Path = DAY3_SETS_PATH,
) -> tuple[list[str], int]:
    """Return prompts outside all frozen evaluation sets, plus the drop count."""
    frozen = _frozen_eval_prompts(Path(day1_path), Path(day3_path))
    kept = [prompt for prompt in prompts if normalize_prompt(prompt) not in frozen]
    return kept, len(prompts) - len(kept)


def tokenize_examples(examples: list[dict[str, str]], tokenizer, max_length: int) -> Dataset:
    """Build causal-LM examples where loss is calculated only on assistant text."""
    rows = []
    for example in examples:
        user_message = [{"role": "user", "content": example["prompt"]}]
        full_messages = user_message + [{"role": "assistant", "content": example["response"]}]
        prompt_text = tokenizer.apply_chat_template(user_message, tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        encoded = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_length)
        labels = encoded["input_ids"].copy()
        labels[: min(len(prompt_ids), len(labels))] = [-100] * min(len(prompt_ids), len(labels))
        if all(label == -100 for label in labels):
            raise ValueError("An example was truncated before its assistant response. Increase max_length.")
        encoded["labels"] = labels
        rows.append(encoded)
    return Dataset.from_list(rows)
