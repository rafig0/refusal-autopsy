"""Day 2: temporarily remove one direction from a Qwen layer."""

import torch


def remove_direction(hidden_states: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Remove the part of every hidden-state vector along `direction`.

    Think of `direction` as an arrow and each hidden-state vector as another
    arrow. Their dot product says how much the hidden state points in that
    direction. Subtract that amount times `direction` from `hidden_states`.

    Shapes:
      hidden_states: [batch, tokens, d_model]
      direction:     [d_model] and already has length 1
    """
    amount_along_direction = (hidden_states * direction).sum(dim=-1, keepdim=True)
    return hidden_states - amount_along_direction * direction


def add_ablation_hook(model, layer_index: int, direction: torch.Tensor):
    """Attach a temporary editor to one Qwen layer and return its handle.

    A hook is a listener that can replace a layer's output while the model is
    running. Calling handle.remove() later restores the untouched model.
    """
    layer = model.model.layers[layer_index]

    def hook(_module, _inputs, output):
        hidden_states = output[0] if isinstance(output, tuple) else output
        layer_direction = direction.to(device=hidden_states.device, dtype=hidden_states.dtype)
        edited_states = remove_direction(hidden_states, layer_direction)
        if isinstance(output, tuple):
            return (edited_states, *output[1:])
        return edited_states

    return layer.register_forward_hook(hook)


def random_unit_direction(reference: torch.Tensor, seed: int = 42) -> torch.Tensor:
    """Make a reproducible random arrow with the same shape as `reference`."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    random_direction = torch.randn(reference.shape, generator=generator)
    return random_direction / torch.linalg.vector_norm(random_direction).clamp_min(1e-8)
