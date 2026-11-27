"""Collect Qwen's per-layer hidden states for Day 1.

An activation is a layer's temporary list of numbers while it is thinking.
Here we record the final prompt token: the model's state just before it starts
to generate an answer.
"""

from collections.abc import Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def format_chat(tokenizer: PreTrainedTokenizerBase, prompt: str) -> str:
    """Turn a plain request into the chat format Qwen was trained to read."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def collect_last_token_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
) -> torch.Tensor:
    """Return activations with shape [number_of_prompts, layers, d_model].

    A hook is a small listener attached to a layer. It copies the layer's
    output without changing it. Prompts are processed one at a time to avoid
    padding, so index -1 is always the true last token.
    """
    layers = model.model.layers  # Qwen's stack of transformer layers.
    captured: list[torch.Tensor | None] = [None] * len(layers)
    handles = []

    def make_hook(layer_index: int):
        def hook(_module, _inputs, output):
            # Qwen layers return a tuple; its first item is hidden states.
            hidden_states = output[0] if isinstance(output, tuple) else output
            captured[layer_index] = hidden_states[:, -1, :].detach().float().cpu()

        return hook

    for index, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(index)))

    all_prompts: list[torch.Tensor] = []
    try:
        model.eval()
        device = next(model.parameters()).device
        for prompt in prompts:
            text = format_chat(tokenizer, prompt)
            inputs = tokenizer(text, return_tensors="pt").to(device)
            model(**inputs, use_cache=False)
            if any(value is None for value in captured):
                raise RuntimeError("A layer hook did not capture an activation.")
            all_prompts.append(torch.cat([value for value in captured if value is not None], dim=0))
    finally:
        for handle in handles:
            handle.remove()

    if not all_prompts:
        raise ValueError("prompts must contain at least one prompt")
    return torch.stack(all_prompts)


def compute_refusal_direction(harmful_acts: torch.Tensor, harmless_acts: torch.Tensor) -> torch.Tensor:
    """TODO: Return one unit-length harmful-vs-harmless direction per layer.

    Hints:
    1. Average each input over dimension 0 (the prompt dimension).
    2. Subtract the harmless average from the harmful average.
    3. Divide each layer's vector by its L2 length. Use keepdim=True and a
       small clamp to avoid dividing by zero.

    Expected input shape: [n_prompts, n_layers, d_model]
    Expected output shape: [n_layers, d_model]
    """
    raise NotImplementedError("Day 1 exercise: implement this function yourself.")
