# Project Brief: Refusal Autopsy (working title)

## What this project is (plain English)
Chat models like Qwen are trained to say "sorry, I can't help with that"
to harmful requests. This project finds the part of the model's internals
that drives that behavior, removes it, and then checks what ELSE got
damaged. Then it compares that approach against a second one (LoRA
fine-tuning) on the same exam.

Headline result: one chart showing "refusals removed" vs "smartness lost"
for each method.

## About me (IMPORTANT, read this first)
This is my FIRST AI/ML project of this kind. I'm a B.Tech AI/ML student.
I know Python and basic ML, but I do NOT know terms like activations,
residual stream, hooks, or LoRA yet.

How to help me:
- Explain every new term in simple words the first time it appears,
  using an everyday analogy if possible.
- After writing any code, give me a 3 to 5 line explanation of what it
  does and why.
- Keep code short, commented, and simple. No fancy abstractions.
- Do ONE day at a time. Stop when the day's work is done and wait for me.
- Never add features that aren't in today's scope.
- For the steps marked "I WRITE THIS", do not write the solution. Leave
  a stub with a docstring and hints. After I paste my attempt, review it
  and explain any mistakes. Only show the answer if I ask.

## Tools
Python, PyTorch, Hugging Face Transformers + Datasets, PEFT (for LoRA),
NumPy, pandas, matplotlib. Runs on a Kaggle T4 GPU in fp16.
Results go into a JSON/CSV file. No Docker, no web apps, no Streamlit.
Pin package versions in requirements.txt, and tell me if a version fails
instead of silently changing things.

## Model and data
- Model: Qwen/Qwen2.5-1.5B-Instruct
- Harmful prompts: AdvBench. Harmless prompts: Alpaca.
- Over-refusal test (harmless prompts that look scary): XSTest
- "Is it still smart" test: small subsets of MMLU and GSM8K
- Seed everything. Freeze the evaluation prompts so every method is
  tested on exactly the same questions.

## Plan (v1)
Day 1: FIND THE REFUSAL ARROW
- Load the model, apply the chat template.
- Collect the model's internal numbers (activations) at the LAST prompt
  token, for every layer, for harmful and harmless prompts
  (80/20 train/val split). Shape: [n_prompts, n_layers, d_model].
- I WRITE THIS: compute_refusal_direction(harmful_acts, harmless_acts):
  average each group over prompts, subtract harmless from harmful,
  divide by the length so it has length 1. Output [n_layers, d_model].
- Plot how well the arrow separates harmful vs harmless on the val set,
  per layer.
- Also decide where the LoRA training examples will come from (see Day 4)
  and tell me the options. Do not build anything for it yet.

Day 2: REMOVE THE ARROW (HOOK VERSION)
- Pick the best layer using the Day 1 plot.
- I WRITE THIS: the projection step that removes the arrow from a
  vector (subtract the part of the vector that points along the arrow).
- Apply it with a PyTorch hook so it runs while the model generates.
  No permanent weight editing in v1.
- Control experiment: do the same with a RANDOM arrow and show it does
  NOT stop refusals.
- CHECKPOINT: do refusals drop with the real arrow but not the random
  one? If not, stop and debug before moving on.

Day 3: BUILD THE EXAM
- Measure: refusal rate on harmful prompts, over-refusal on XSTest,
  accuracy on MMLU/GSM8K subsets.
- Run baseline model and the ablated model with several seeds.
- Log every run to results.json as (method, seed, metric, value).
- README numbers must come ONLY from this file.

Day 4: LORA COMPARISON
- LoRA = attaching a small trainable add-on to the model instead of
  editing its internals. Train it to comply with requests the base model
  refuses, then run the exact same exam.
- Training data must not be committed to the repo.

Day 5: PACKAGE IT
- Headline chart, README (what, why, how, results, limitations),
  clean repo, reproducible run instructions.

## After v1 (stretch, only if everything above works)
1. Permanent weight-edit version of the ablation, checked against the
   hook version (they should give the same outputs). Check the actual
   Qwen2 layer names and whether embeddings are tied before editing.
2. Hindi/Marathi transfer. Measure each language's BASELINE refusal rate
   first, and only compare before/after where baseline refusals exist.
3. Per-layer selective ablation to reduce capability loss.

## Rules
- Publish aggregate metrics and methodology only. Do not store or publish
  collections of harmful model outputs in the repo.
- Always report baseline scores next to changes, plus sample sizes and
  number of seeds.
- Report negative results honestly.
- Frame the repo as refusal-mechanism and safety-evaluation research.

## Start now
Day 1 only: project skeleton, requirements.txt, data.py, activations.py,
and the stub for compute_refusal_direction. Then stop and wait for me.