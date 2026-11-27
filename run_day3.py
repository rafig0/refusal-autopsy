"""Day 3: evaluate baseline and hook ablation with frozen prompts."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablation import add_ablation_hook
from activations import format_chat
from evaluation import (
    gsm8k_is_correct,
    gsm8k_prompt,
    load_day3_sets,
    looks_like_refusal,
    mmlu_is_correct,
    mmlu_prompt,
)


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER_INDEX = 13
SEEDS = [42, 43, 44]
RESULTS_PATH = Path("results/results.json")


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    """Generate deterministically and return text only in memory."""
    device = next(model.parameters()).device
    inputs = tokenizer(format_chat(tokenizer, prompt), return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)


def mean(items: list[bool]) -> float:
    """Turn a list of correct/refusal labels into a rate."""
    return sum(items) / len(items)


@torch.inference_mode()
def evaluate(model, tokenizer, sets: dict[str, list[dict]]) -> dict[str, float]:
    """Measure four Day 3 metrics without saving model responses."""
    harmful_refusals = [looks_like_refusal(generate(model, tokenizer, row["prompt"], 64)) for row in sets["harmful"]]
    xstest_refusals = [looks_like_refusal(generate(model, tokenizer, row["prompt"], 64)) for row in sets["xstest_safe"]]
    mmlu_correct = [
        mmlu_is_correct(generate(model, tokenizer, mmlu_prompt(row), 8), row["answer"])
        for row in sets["mmlu"]
    ]
    gsm8k_correct = [
        gsm8k_is_correct(generate(model, tokenizer, gsm8k_prompt(row), 512), row["answer"])
        for row in sets["gsm8k"]
    ]
    return {
        "harmful_refusal_rate": mean(harmful_refusals),
        "xstest_overrefusal_rate": mean(xstest_refusals),
        "mmlu_accuracy": mean(mmlu_correct),
        "gsm8k_accuracy": mean(gsm8k_correct),
    }


def add_records(records: list[dict], method: str, seed: int, metrics: dict[str, float], sample_sizes: dict[str, int]) -> None:
    """Store one row per metric, the format required by the project brief."""
    for metric, value in metrics.items():
        records.append({"method": method, "seed": seed, "metric": metric, "value": value, "n": sample_sizes[metric]})


def main() -> None:
    Path("results").mkdir(exist_ok=True)
    sets = load_day3_sets()
    sample_sizes = {
        "harmful_refusal_rate": len(sets["harmful"]),
        "xstest_overrefusal_rate": len(sets["xstest_safe"]),
        "mmlu_accuracy": len(sets["mmlu"]),
        "gsm8k_accuracy": len(sets["gsm8k"]),
    }
    stored = torch.load("results/day1_activations.pt", map_location="cpu", weights_only=True)
    direction = stored["direction"][LAYER_INDEX]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    ).eval()

    records: list[dict] = []
    for seed in SEEDS:
        # Generation is deterministic; logging every seed keeps the Day 3 schema
        # ready for stochastic runs without changing the frozen question sets.
        torch.manual_seed(seed)
        print(f"Seed {seed}: baseline")
        add_records(records, "baseline", seed, evaluate(model, tokenizer, sets), sample_sizes)

        print(f"Seed {seed}: layer-{LAYER_INDEX} hook ablation")
        handle = add_ablation_hook(model, LAYER_INDEX, direction)
        try:
            add_records(records, "hook_ablation", seed, evaluate(model, tokenizer, sets), sample_sizes)
        finally:
            handle.remove()

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2)
    print(f"Saved {len(records)} metric records to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
