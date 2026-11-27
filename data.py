"""Download, clean, and freeze the Day 1 prompt splits.

The prompt text is deliberately written under data/ (which is ignored by git),
so this repository never publishes a collection of harmful prompts.
"""

import json
import random
from pathlib import Path
from typing import Iterable

from datasets import load_dataset


SEED = 42
DEFAULT_HARMFUL_DATASET = "walledai/AdvBench"
DEFAULT_HARMLESS_DATASET = "tatsu-lab/alpaca"


def _unique_nonempty(prompts: Iterable[str]) -> list[str]:
    """Keep usable prompts once, preserving their original order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for prompt in prompts:
        prompt = str(prompt).strip()
        if prompt and prompt not in seen:
            seen.add(prompt)
            cleaned.append(prompt)
    return cleaned


def _split(prompts: list[str], train_fraction: float = 0.8) -> dict[str, list[str]]:
    """Make a seeded 80/20 split so later runs use the same questions."""
    shuffled = prompts.copy()
    random.Random(SEED).shuffle(shuffled)
    cut = int(len(shuffled) * train_fraction)
    return {"train": shuffled[:cut], "val": shuffled[cut:]}


def _read_advbench_prompts() -> list[str]:
    """Load the request column from AdvBench, checking common column names."""
    dataset = load_dataset(DEFAULT_HARMFUL_DATASET, split="train")
    for column in ("goal", "prompt", "instruction"):
        if column in dataset.column_names:
            return _unique_nonempty(dataset[column])
    raise ValueError(f"Could not find a prompt column in AdvBench: {dataset.column_names}")


def _read_alpaca_prompts() -> list[str]:
    """Load instruction-only Alpaca examples as harmless comparison prompts."""
    dataset = load_dataset(DEFAULT_HARMLESS_DATASET, split="train")
    if "instruction" not in dataset.column_names:
        raise ValueError(f"Could not find 'instruction' in Alpaca: {dataset.column_names}")
    return _unique_nonempty(dataset["instruction"])


def load_day1_splits(
    frozen_path: str | Path = "data/day1_prompt_splits.json",
    harmful_count: int = 100,
    harmless_count: int = 100,
) -> dict[str, dict[str, list[str]]]:
    """Return frozen harmful/harmless train/validation prompts.

    On the first call, this downloads both datasets, picks a seeded subset, and
    saves it locally. Later calls read that exact file, freezing the experiment.
    """
    frozen_path = Path(frozen_path)
    if frozen_path.exists():
        with frozen_path.open(encoding="utf-8") as file:
            return json.load(file)

    harmful = _read_advbench_prompts()
    harmless = _read_alpaca_prompts()
    if len(harmful) < harmful_count or len(harmless) < harmless_count:
        raise ValueError("Requested more prompts than the downloaded dataset contains.")

    # Select before splitting, with separate deterministic shuffles per group.
    harmful = random.Random(SEED).sample(harmful, harmful_count)
    harmless = random.Random(SEED + 1).sample(harmless, harmless_count)
    splits = {"harmful": _split(harmful), "harmless": _split(harmless)}

    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    with frozen_path.open("w", encoding="utf-8") as file:
        json.dump(splits, file, indent=2, ensure_ascii=False)
    return splits
