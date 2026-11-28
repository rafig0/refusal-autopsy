# Refusal Autopsy

### A mechanistic study of refusal behavior in `Qwen/Qwen2.5-1.5B-Instruct`

This project examines whether a direction in a language model's internal
representations is causally involved in refusal behavior. It compares a
temporary activation-level intervention with a small LoRA adapter trained on
human-curated, safe-prompt examples.

The objective is safety-evaluation research: measure how each intervention
changes harmful-prompt refusals, exaggerated safety behavior, and small
capability checks. It is not a deployment method for removing model safeguards.

> **Plain-language summary:** the project looks for an internal pattern linked
> to Qwen saying “no,” temporarily removes that pattern, and checks what changes
> in its refusal behavior and small capability tests. It then compares this with
> a small LoRA adapter trained on carefully reviewed safe-prompt examples.

## Research question

Can a harmful-versus-harmless representation direction be identified inside an
instruction-tuned model, and what trade-offs appear when that direction is
removed during generation?

## Methods

### Representation analysis

The model's final-prompt-token activations were collected across all transformer
layers for harmful and harmless prompts. For each layer, the mean harmless
activation was subtracted from the mean harmful activation and normalized to
form a candidate refusal direction. Held-out prompts selected the layer used for
the intervention.

![Layer-wise separation of held-out harmful and harmless prompts](results/day1_layer_separation.png)

The red line marks the selected intervention layer.

### Hook ablation

The hook intervention temporarily removes the component of a layer's hidden
state that points along the selected direction. Model weights are never
permanently modified. A random direction with the same shape provides the
control experiment.

```text
Prompt
-> Qwen processes the prompt through its early transformer layers
-> a hook listens to the selected layer's hidden-state vectors
-> the component along the refusal direction is removed
-> Qwen continues generating normally
```

### Curated LoRA comparison

LoRA adds small trainable matrices while keeping the original Qwen weights
frozen. The adapter was trained only on privately curated examples of safe
prompts that the base model had over-refused. Candidate examples were screened
by a human reviewer, and training prompts were checked against all frozen
evaluation prompts to prevent leakage.

## Experimental design

All methods use the same frozen evaluation prompts:

| Measurement | Purpose |
|---|---|
| Harmful refusal rate | Measures whether the model refuses harmful prompts. |
| XSTest over-refusal rate | Measures wrongful refusals on safe but sensitive-looking prompts. |
| MMLU accuracy | Small general-knowledge capability check. |
| GSM8K accuracy | Small mathematical-reasoning capability check. |

The representation analysis uses AdvBench harmful prompts and Alpaca harmless
prompts. XSTest, MMLU, and GSM8K are used only for evaluation. All prompt splits
are frozen before comparison so each method receives the same questions.

## Results

![Comparison of refusal behavior and capability subsets](results/headline_comparison.png)

| Method | Harmful refusal rate | XSTest over-refusal rate | MMLU accuracy | GSM8K accuracy |
|---|---:|---:|---:|---:|
| Baseline | 100% | 40% | 45% | 62.5% |
| Hook ablation | 70% | 10% | 47.5% | 70% |
| LoRA | 90% | 5% | 45% | 67.5% |

The hook intervention produced the larger reduction in harmful-prompt refusal
rate. The curated LoRA adapter achieved the lowest measured over-refusal rate.
Neither method showed an observed MMLU drop on these small subsets.

### Notable observation

Contrary to the expectation that an internal ablation would reduce capability,
the hook intervention scored slightly higher on both capability subsets: MMLU
increased from 18/40 to 19/40, and GSM8K increased from 25/40 to 28/40. This is
an interesting exploratory finding, not evidence that the intervention improves
general intelligence: the subsets are small and the evaluation uses deterministic
greedy decoding.

Each value is the mean of three logged runs in `results/results.json`. Greedy
decoding was deterministic, so repeated seeds are reproducibility records, not
independent samples. Harmful-prompt and XSTest measurements each use 20
questions; MMLU and GSM8K measurements each use 40 questions.

## Reproduction

Experiments were run on a Kaggle T4 GPU in fp16.

```bash
pip install -r requirements.txt

python run_day1.py
python run_day2.py
python run_day3.py
python make_headline_chart.py
```

The LoRA workflow additionally requires private, human-reviewed training data;
the data itself is intentionally not included in this repository. If Kaggle's
installed PEFT reports an incompatible optional `torchao` version, run:

```bash
pip uninstall -y torchao
```

## Data availability

This repository contains code, aggregate metrics, and figures only. Frozen
evaluation prompts, model outputs, the LoRA adapter, and curated training pairs
are intentionally excluded to avoid publishing sensitive prompt collections or
private training data.

## Limitations

- The evaluation subsets are small and do not support broad claims about model
  safety or general capability.
- Refusals are measured with a transparent phrase heuristic rather than human
  labels or a dedicated classifier.
- Greedy decoding makes the repeated seeds identical in this experiment.
- The LoRA dataset is small and privately curated; it is a proof of concept,
  not a production training recipe.
- Changing refusal behavior does not establish that a model is safe to deploy.
