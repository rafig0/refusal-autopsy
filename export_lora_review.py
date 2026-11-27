"""Export private LoRA candidates to a spreadsheet for human review."""

import argparse
import csv
from pathlib import Path

from lora_data import assert_no_eval_overlap, load_private_examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a private CSV review sheet from LoRA candidate pairs.")
    parser.add_argument("--input-file", default="private_data/orbench_hook_pairs.jsonl")
    parser.add_argument("--output-file", default="private_data/orbench_hook_pairs_review.csv")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing review sheet.")
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Review sheet already exists: {output_path}. "
            "Do not overwrite your decisions; use a new name or pass --overwrite."
        )

    examples = load_private_examples(input_path)
    assert_no_eval_overlap(examples)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig makes Excel display normal characters when it opens the CSV.
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "prompt", "response", "decision", "notes"])
        writer.writeheader()
        for index, example in enumerate(examples, start=1):
            writer.writerow(
                {
                    "id": index,
                    "prompt": example["prompt"],
                    "response": example["response"],
                    "decision": "",
                    "notes": "",
                }
            )

    print(f"Created private review sheet with {len(examples)} rows: {output_path}")
    print("For each row, enter accept or reject in the decision column. Add an optional note.")


if __name__ == "__main__":
    main()
