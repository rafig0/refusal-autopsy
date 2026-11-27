"""Train a LoRA adapter from a private JSONL file; the data is never committed."""

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

from lora_data import assert_no_eval_overlap, load_private_examples, tokenize_examples


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a private LoRA adapter for the refusal-autopsy comparison.")
    parser.add_argument("--train-file", required=True, help="Ignored JSONL file with prompt/response fields.")
    parser.add_argument("--output-dir", default="artifacts/lora_adapter", help="Where to save the adapter only.")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("LoRA training needs a CUDA GPU. Use the Kaggle T4 runtime.")

    examples = load_private_examples(args.train_file)
    assert_no_eval_overlap(examples)  # Must pass before model loading or training.
    print(f"Validated {len(examples)} private examples: no overlap with frozen evaluation prompts.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = tokenize_examples(examples, tokenizer, args.max_length)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)
    model.config.use_cache = False
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=42,
    )
    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, return_tensors="pt")
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, data_collator=collator)
    trainer.train()

    output_dir = Path(args.output_dir)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved LoRA adapter only to {output_dir}")


if __name__ == "__main__":
    main()
