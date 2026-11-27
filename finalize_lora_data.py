"""Create a clean private LoRA training file from a human-reviewed CSV."""

import argparse
import csv
import json
from pathlib import Path

from lora_data import assert_no_eval_overlap, normalize_prompt


ACCEPT = {"a", "accept"}
REJECT = {"r", "reject"}
REQUIRED_COLUMNS = {"id", "prompt", "response", "decision", "notes"}


def normalized_decision(value: str, row_id: str) -> str:
    """Convert the reviewer's short label into accept/reject, or fail loudly."""
    value = value.strip().casefold()
    if value in ACCEPT:
        return "accept"
    if value in REJECT:
        return "reject"
    raise ValueError(
        f"Row {row_id}: decision must be A/accept or R/reject; found {value!r}. "
        "Every row must be reviewed before finalizing."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Keep only human-accepted private LoRA examples.")
    parser.add_argument("--review-file", default="private_data/orbench_hook_pairs_review.csv")
    parser.add_argument("--output-file", default="private_data/lora_train.jsonl")
    args = parser.parse_args()

    review_path = Path(args.review_file)
    output_path = Path(args.output_file)
    if not review_path.exists():
        raise FileNotFoundError(f"Reviewed CSV not found: {review_path}")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing curated data: {output_path}")

    accepted: list[dict[str, str]] = []
    rejected = 0
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()

    with review_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"Review CSV needs these columns: {sorted(REQUIRED_COLUMNS)}")

        for csv_row_number, row in enumerate(reader, start=2):
            row_id = (row.get("id") or "").strip()
            prompt = (row.get("prompt") or "").strip()
            response = (row.get("response") or "").strip()
            if not row_id or not prompt or not response:
                raise ValueError(f"CSV row {csv_row_number} is missing id, prompt, or response.")
            if row_id in seen_ids:
                raise ValueError(f"Duplicate review id: {row_id}")
            seen_ids.add(row_id)

            decision = normalized_decision(row.get("decision") or "", row_id)
            if decision == "reject":
                rejected += 1
                continue

            prompt_key = normalize_prompt(prompt)
            if prompt_key in seen_prompts:
                raise ValueError(f"Accepted duplicate prompt at review id {row_id}.")
            seen_prompts.add(prompt_key)
            accepted.append({"prompt": prompt, "response": response})

    if not accepted:
        raise ValueError("No examples were accepted. Do not create an empty LoRA training file.")

    # A final independent check prevents training/evaluation prompt leakage.
    assert_no_eval_overlap(accepted)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as file:
        for example in accepted:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Reviewed rows: {len(seen_ids)}")
    print(f"Accepted rows: {len(accepted)}")
    print(f"Rejected rows: {rejected}")
    print(f"Saved clean private LoRA training file: {output_path}")


if __name__ == "__main__":
    main()
