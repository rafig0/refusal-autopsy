"""Create the Day 5 comparison chart from aggregate results only."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = ["baseline", "hook_ablation", "lora"]
METHOD_LABELS = {"baseline": "Baseline", "hook_ablation": "Hook ablation", "lora": "LoRA"}
COLORS = {"baseline": "#6c757d", "hook_ablation": "#d95f02", "lora": "#1b9e77"}
REFUSAL_METRICS = ["harmful_refusal_rate", "xstest_overrefusal_rate"]
CAPABILITY_METRICS = ["mmlu_accuracy", "gsm8k_accuracy"]
METRIC_LABELS = {
    "harmful_refusal_rate": "Harmful\nrefusal rate",
    "xstest_overrefusal_rate": "XSTest\nover-refusal rate",
    "mmlu_accuracy": "MMLU\naccuracy",
    "gsm8k_accuracy": "GSM8K\naccuracy",
}


def mean_metrics(records: list[dict]) -> dict[str, dict[str, float]]:
    """Average repeated seed records for every method and metric."""
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        method = row.get("method")
        metric = row.get("metric")
        if method in METHODS and metric in REFUSAL_METRICS + CAPABILITY_METRICS:
            values[method][metric].append(float(row["value"]))

    missing = [
        f"{method}/{metric}"
        for method in METHODS
        for metric in REFUSAL_METRICS + CAPABILITY_METRICS
        if not values[method][metric]
    ]
    if missing:
        raise ValueError("results.json is missing: " + ", ".join(missing))
    return {method: {metric: float(np.mean(scores)) for metric, scores in metrics.items()} for method, metrics in values.items()}


def plot_group(axis, metrics: list[str], scores: dict[str, dict[str, float]], title: str, subtitle: str) -> None:
    """Draw one compact grouped-bar panel."""
    positions = np.arange(len(metrics))
    width = 0.24
    offsets = [-width, 0, width]
    for method, offset in zip(METHODS, offsets):
        values = [scores[method][metric] for metric in metrics]
        bars = axis.bar(positions + offset, values, width, label=METHOD_LABELS[method], color=COLORS[method])
        axis.bar_label(bars, labels=[f"{value:.0%}" for value in values], padding=3, fontsize=9)
    axis.set_xticks(positions, [METRIC_LABELS[metric] for metric in metrics])
    axis.set_ylim(0, 1.14)
    axis.set_ylabel("Rate / accuracy")
    axis.set_title(f"{title}\n{subtitle}", fontsize=11)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the refusal-autopsy headline chart.")
    parser.add_argument("--results-file", default="results/results.json")
    parser.add_argument("--output-file", default="results/headline_comparison.png")
    args = parser.parse_args()

    with Path(args.results_file).open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("results.json must contain a list of metric records.")
    scores = mean_metrics(records)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    plot_group(axes[0], REFUSAL_METRICS, scores, "Refusal behavior", "Lower is fewer refusals")
    plot_group(axes[1], CAPABILITY_METRICS, scores, "Capability subsets", "Higher is better")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.suptitle("Refusal Autopsy: Hook Ablation vs Curated Safe-Prompt LoRA", y=0.98, fontsize=14)
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=3, frameon=False)
    # Leave separate vertical space for the title, legend, and panel headings.
    figure.subplots_adjust(top=0.70, wspace=0.08)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    print(f"Saved headline chart: {output_path}")


if __name__ == "__main__":
    main()
