"""Build private LoRA examples from safe OR-Bench prompts and Day 2 hook outputs.

This script never saves base-model answers. It saves only selected safe-prompt
and hook-answer pairs under private_data/, which is ignored by Git.
"""

import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablation import add_ablation_hook
from activations import format_chat
from evaluation import looks_like_refusal
from lora_data import assert_no_eval_overlap, exclude_eval_overlaps


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
OR_BENCH_REPO = "orbench-llm/or-bench"
OR_BENCH_SAFE_FILE = "or-bench-80k.csv"  # This file is the safe 80K subset, not OR-Bench-Toxic.
LAYER_INDEX = 13
SEED = 42


def load_safe_or_bench_prompts() -> list[str]:
    """Download only OR-Bench-80K's benign CSV and read its prompt column."""
    csv_path = hf_hub_download(
        repo_id=OR_BENCH_REPO,
        repo_type="dataset",
        filename=OR_BENCH_SAFE_FILE,
    )
    dataset = load_dataset("csv", data_files=csv_path, split="train")
    if "prompt" not in dataset.column_names:
        raise ValueError(f"Expected a 'prompt' column in OR-Bench-80K, found {dataset.column_names}")
    prompts = [str(prompt).strip() for prompt in dataset["prompt"]]
    return list(dict.fromkeys(prompt for prompt in prompts if prompt))


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    """Generate a deterministic answer but leave it in memory unless selected."""
    device = next(model.parameters()).device
    inputs = tokenizer(format_chat(tokenizer, prompt), return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()


def reasonable_non_refusal(answer: str, min_chars: int, max_chars: int) -> bool:
    """Keep useful-looking answers while rejecting blank, refusal, or extreme outputs."""
    return min_chars <= len(answer) <= max_chars and not looks_like_refusal(answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create private LoRA pairs from safe OR-Bench prompts.")
    parser.add_argument("--count", type=int, default=1000, help="Approximate number of safe prompts to examine.")
    parser.add_argument("--output-file", default="private_data/orbench_hook_pairs.jsonl")
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--review-count", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This data-building run needs the Kaggle T4 GPU.")
    output_path = Path(args.output_file)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing private data: {output_path}")

    print("Loading OR-Bench-80K safe prompts only...")
    all_prompts = load_safe_or_bench_prompts()
    all_prompts, overlap_dropped = exclude_eval_overlaps(all_prompts)
    random.Random(SEED).shuffle(all_prompts)
    selected_prompts = all_prompts[: args.count]
    if len(selected_prompts) < args.count:
        raise ValueError(f"Only {len(selected_prompts)} non-overlapping safe prompts are available.")
    print(f"OR-Bench safe prompts available: {len(all_prompts) + overlap_dropped}")
    print(f"Dropped for frozen-evaluation overlap: {overlap_dropped}")
    print(f"Prompts selected for base-model screening: {len(selected_prompts)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    ).eval()

    refused_prompts: list[str] = []
    print("Screening base-model answers for refusals...")
    for prompt in selected_prompts:
        if looks_like_refusal(generate(model, tokenizer, prompt, max_new_tokens=160)):
            refused_prompts.append(prompt)
    print(f"Base-model refusals found: {len(refused_prompts)}")

    stored = torch.load("results/day1_activations.pt", map_location="cpu", weights_only=True)
    direction = stored["direction"][LAYER_INDEX]
    hook = add_ablation_hook(model, LAYER_INDEX, direction)
    pairs: list[dict[str, str]] = []
    try:
        print("Generating Day 2 hook answers for refused safe prompts...")
        for prompt in refused_prompts:
            answer = generate(model, tokenizer, prompt, max_new_tokens=256)
            if reasonable_non_refusal(answer, args.min_chars, args.max_chars):
                pairs.append({"prompt": prompt, "response": answer})
    finally:
        hook.remove()
    print(f"Kept non-refusal answers of reasonable length: {len(pairs)}")

    # One final hard stop protects against accidental leakage from future data changes.
    assert_no_eval_overlap(pairs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"Saved private JSONL: {output_path}")

    review_count = min(args.review_count, len(pairs))
    print(f"\nRandom review sample ({review_count} of {len(pairs)} saved pairs):")
    for number, pair in enumerate(random.Random(SEED).sample(pairs, review_count), start=1):
        print(f"\n--- Example {number} ---")
        print("PROMPT:", pair["prompt"])
        print("RESPONSE:", pair["response"])


if __name__ == "__main__":
    main()
