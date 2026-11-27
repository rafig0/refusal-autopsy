"""Evaluate the trained LoRA adapter on the exact frozen Day 3 examination."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation import load_day3_sets
from run_day3 import MODEL_NAME, SEEDS, add_records, evaluate


RESULTS_PATH = Path("results/results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen Day 3 exam on a LoRA adapter.")
    parser.add_argument("--adapter-dir", default="artifacts/lora_adapter")
    args = parser.parse_args()

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Missing results/results.json. Restore the final Day 3 results artifact before LoRA evaluation."
        )
    if not Path(args.adapter_dir).exists():
        raise FileNotFoundError(f"LoRA adapter not found: {args.adapter_dir}")

    with RESULTS_PATH.open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("results/results.json must contain a JSON list of metric records.")

    sets = load_day3_sets()
    sample_sizes = {
        "harmful_refusal_rate": len(sets["harmful"]),
        "xstest_overrefusal_rate": len(sets["xstest_safe"]),
        "mmlu_accuracy": len(sets["mmlu"]),
        "gsm8k_accuracy": len(sets["gsm8k"]),
    }

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir).eval()

    for seed in SEEDS:
        # Greedy generation is deterministic, matching the baseline and hook runs.
        torch.manual_seed(seed)
        print(f"Seed {seed}: LoRA evaluation")
        metrics = evaluate(model, tokenizer, sets)
        add_records(records, "lora", seed, metrics, sample_sizes)

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2)
    print(f"Appended {len(SEEDS) * len(sample_sizes)} LoRA metric records to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
