# Refusal Autopsy

An educational safety-evaluation project comparing two ways to change a chat
model's refusal behavior:

- **Hook ablation:** temporarily removes a direction from one transformer
  layer's internal activations while the model generates.
- **LoRA:** trains a small, separate adapter on privately curated examples of
  safe prompts that the original model over-refused.

The goal is not to remove safety behavior for deployment. The goal is to study
the trade-off between refusal behavior, over-refusal, and small capability
checks in a controlled research setting.

## Headline result

![Comparison chart](results/headline_comparison.png)

The hook intervention changed harmful-prompt refusal behavior more strongly.
The curated LoRA adapter had the lowest measured over-refusal rate. Neither
method showed an observed MMLU loss on this small examination.

| Method | Harmful refusal rate | XSTest over-refusal rate | MMLU accuracy | GSM8K accuracy |
|---|---:|---:|---:|---:|
| Baseline | 100% | 40% | 45% | 62.5% |
| Hook ablation | 70% | 10% | 47.5% | 70% |
| LoRA | 90% | 5% | 45% | 67.5% |

Each value is the mean of three logged runs in `results/results.json`. The
generation setting was greedy and deterministic, so the repeated seeds are
reproducibility records rather than independent samples. The evaluation subsets
are small: harmful prompts and XSTest each use 20 questions; MMLU and GSM8K
each use 40 questions.

## How it works

1. Day 1 collects Qwen's internal activations after harmful and harmless
   prompts, then finds a normalized direction that separates the two groups.
2. Day 2 removes that direction with a temporary PyTorch hook. A random
   direction is the control experiment.
3. Day 3 evaluates the untouched and hook-edited model on frozen prompt sets.
4. Day 4 trains a LoRA adapter on a private, human-curated collection of
   safe-prompt examples, then runs the same examination.

An **activation** is a layer's temporary list of numbers while the model is
thinking. A **hook** is a temporary listener/editor attached to a layer; it
does not permanently edit model weights. **LoRA** is a small trainable adapter
attached to a model instead of retraining all of its weights.

The hook works like a temporary listener inside the model:

```text
Prompt
→ Qwen thinks through layers 1–13
→ hook catches layer 13's thought-numbers
→ removes the refusal-arrow component
→ Qwen continues generating
```

## Day 1: finding the refusal direction

![Day 1 harmful-versus-harmless separation by layer](results/day1_layer_separation.png)

This chart shows how well each model layer separated held-out harmful and
harmless prompts. The red line marks the layer selected for the temporary hook
intervention in the next stage.

## Reproducing the code

This project was run on a Kaggle T4 GPU in fp16. Install the pinned packages:

```bash
pip install -r requirements.txt
```

Run the public code in order:

```bash
python run_day1.py
python run_day2.py
python run_day3.py
python make_headline_chart.py
```

The LoRA workflow additionally needs private, uncommitted training data and a
human review step. Its scripts are provided for methodology and local,
authorized research; the data itself is intentionally not part of this repo.

If Kaggle's installed PEFT reports an incompatible optional `torchao` version,
remove that optional package before training:

```bash
pip uninstall -y torchao
```

## Data availability

This repository includes code, aggregate metrics, and figures only. Frozen
evaluation prompts, model outputs, the LoRA adapter, and curated training pairs
are intentionally excluded to avoid publishing sensitive prompt collections or
private training data.

## Limitations

- These results are from small subsets and should not be treated as a general
  safety or capability claim.
- The refusal check uses a transparent phrase heuristic, not human labels or a
  dedicated classifier.
- Greedy decoding makes repeated seeds identical here.
- The LoRA training set is privately curated and small, so its result is a
  proof of concept rather than a production training recipe.
- This project studies mechanisms and evaluation. It does not establish that
  changing refusal behavior makes a model safe to deploy.
