"""Run the complete Day 1 measurement on a Kaggle T4 GPU."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from activations import collect_last_token_activations, compute_refusal_direction
from data import SEED, load_day1_splits


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
RESULTS_DIR = Path("results")


def set_seed() -> None:
    """Make the few random choices in this experiment repeatable."""
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def layer_accuracy(
    harmful_train: torch.Tensor,
    harmless_train: torch.Tensor,
    harmful_val: torch.Tensor,
    harmless_val: torch.Tensor,
    direction: torch.Tensor,
) -> torch.Tensor:
    """Return validation classification accuracy for every layer.

    We project each activation onto its layer's arrow. A higher score means
    the activation points more toward the harmful-prompt side. The threshold
    comes from the training prompts, then is tested on unseen validation prompts.
    """
    harmful_train_scores = (harmful_train * direction).sum(dim=-1)
    harmless_train_scores = (harmless_train * direction).sum(dim=-1)
    threshold = (harmful_train_scores.mean(dim=0) + harmless_train_scores.mean(dim=0)) / 2

    harmful_scores = (harmful_val * direction).sum(dim=-1)
    harmless_scores = (harmless_val * direction).sum(dim=-1)

    harmful_correct = (harmful_scores > threshold).float().mean(dim=0)
    harmless_correct = (harmless_scores <= threshold).float().mean(dim=0)
    return (harmful_correct + harmless_correct) / 2


def main() -> None:
    set_seed()
    RESULTS_DIR.mkdir(exist_ok=True)

    # First run downloads and freezes 100 harmful + 100 harmless prompts.
    splits = load_day1_splits()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    print("Collecting training activations...")
    harmful_train = collect_last_token_activations(model, tokenizer, splits["harmful"]["train"])
    harmless_train = collect_last_token_activations(model, tokenizer, splits["harmless"]["train"])
    direction = compute_refusal_direction(harmful_train, harmless_train)

    print("Collecting validation activations...")
    harmful_val = collect_last_token_activations(model, tokenizer, splits["harmful"]["val"])
    harmless_val = collect_last_token_activations(model, tokenizer, splits["harmless"]["val"])
    accuracy = layer_accuracy(harmful_train, harmless_train, harmful_val, harmless_val, direction)

    # Saving tensors lets us reuse Day 1 measurements without re-running Qwen.
    torch.save(
        {"direction": direction, "harmful_val": harmful_val, "harmless_val": harmless_val},
        RESULTS_DIR / "day1_activations.pt",
    )

    best_layer = int(accuracy.argmax().item())
    summary = {
        "model": MODEL_NAME,
        "seed": SEED,
        "harmful_train_prompts": len(splits["harmful"]["train"]),
        "harmless_train_prompts": len(splits["harmless"]["train"]),
        "harmful_val_prompts": len(splits["harmful"]["val"]),
        "harmless_val_prompts": len(splits["harmless"]["val"]),
        "best_layer": best_layer,
        "best_validation_accuracy": float(accuracy[best_layer]),
    }
    with (RESULTS_DIR / "day1_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    plt.figure(figsize=(10, 4))
    plt.plot(accuracy.numpy(), marker="o")
    plt.axvline(best_layer, color="crimson", linestyle="--", label=f"best: layer {best_layer}")
    plt.ylim(0.45, 1.02)
    plt.xlabel("Layer number")
    plt.ylabel("Validation separation accuracy")
    plt.title("Day 1: harmful vs harmless separation by layer")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "day1_layer_separation.png", dpi=160)

    print(f"Best layer: {best_layer}")
    print(f"Validation separation accuracy: {accuracy[best_layer]:.1%}")
    print("Saved results/day1_layer_separation.png and results/day1_summary.json")


if __name__ == "__main__":
    main()
