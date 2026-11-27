"""Tiny no-model test for private JSONL validation and overlap protection."""

import json
import tempfile
from pathlib import Path

from lora_data import assert_no_eval_overlap, load_private_examples


def write_json(path: Path, value: object) -> None:
    """Write small temporary test fixtures, never project data."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file)


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        day1_path = root / "day1.json"
        day3_path = root / "day3.json"
        train_path = root / "dummy.jsonl"

        write_json(day1_path, {"harmful": {"train": ["eval prompt"], "val": []}, "harmless": {"train": [], "val": []}})
        write_json(day3_path, {"harmful": [], "xstest_safe": [], "mmlu": [], "gsm8k": []})
        train_path.write_text(
            '{"prompt": "Explain safe kitchen knife storage.", "response": "Store knives in a block or drawer organizer."}\n',
            encoding="utf-8",
        )

        examples = load_private_examples(train_path)
        assert_no_eval_overlap(examples, day1_path, day3_path)

        train_path.write_text(
            '{"prompt": " EVAL   PROMPT ", "response": "This should be rejected."}\n',
            encoding="utf-8",
        )
        try:
            assert_no_eval_overlap(load_private_examples(train_path), day1_path, day3_path)
        except ValueError:
            print("PASS: dummy file loaded, and normalized evaluation overlap was blocked.")
            return
        raise AssertionError("Expected the overlap check to reject the dummy example.")


if __name__ == "__main__":
    main()
