"""Attention manipulations used in milestone 2 (and reused on DeiT/BEiT in milestone 3).

All functions operate in place on a Hugging Face image classifier.

Lecture background (03 - Transformer): scaled dot-product attention

    A = softmax(Q K^T / sqrt(d_k)),   out = A V

- *Temperature* T rescales the logits: softmax(Q K^T / (sqrt(d_k) * T)).
  T > 1 flattens the distribution (softer attention), T < 1 sharpens it.
- *Head pruning* removes whole attention heads (:func:`prune_heads`; ``transformers`` 5 dropped
  ``model.prune_heads``).
- *Attention entropy* H(A) = -sum_j A_ij log A_ij measures how spread out a query's
  attention is.
"""

from __future__ import annotations

import random

from animal_vit.models import encoder_layers, model_family


def self_attention_modules(model) -> list:
    """Return the self-attention module of every encoder layer (ViT/DeiT/BEiT/Swin)."""
    import torch.nn as nn

    modules = [m for m in model.modules() if isinstance(m, nn.Module) and hasattr(m, "q_proj") and hasattr(m, "k_proj")]
    if not modules:  # fall back to the ViT layout
        modules = [layer.attention for layer in encoder_layers(model)]
    return modules


def _scaled(inner, factor: float):
    """Wrap ``inner`` so that its output is multiplied by ``factor``."""
    import torch.nn as nn

    class Scaled(nn.Module):
        """Wraps a module and multiplies its output by a constant factor."""

        def __init__(self):
            super().__init__()
            self.inner = inner
            self.factor = factor

        def forward(self, x):
            """Output of the wrapped module times ``factor``."""
            return self.inner(x) * self.factor

    return Scaled()


def set_attention_temperature(model, temperature: float) -> None:
    """Scale attention logits by ``1 / T``: softmax(Q K^T / (sqrt(d_k) * T)).

    Implemented by scaling the query projection, softmax((Q/T) K^T / sqrt(d_k)), which
    is mathematically identical and independent of how a given ``transformers`` version
    computes the scaling internally. Works for ViT, DeiT, BEiT and Swin (the original
    project's version only worked for ViT and silently did nothing for BEiT).
    """
    if temperature == 1.0:
        return
    for module in self_attention_modules(model):
        module.q_proj = _scaled(module.q_proj, 1.0 / temperature)
        module.temperature = temperature


def _pruned_linear(layer, keep, dim: int):
    """Copy of the ``nn.Linear`` ``layer`` that keeps the rows (``dim=0``) or columns (``dim=1``) ``keep``."""
    import torch
    import torch.nn as nn

    weight = layer.weight.detach().index_select(dim, keep)
    bias = None if layer.bias is None else layer.bias.detach()
    if bias is not None and dim == 0:
        bias = bias[keep]
    # Building the new layer draws from the random generator, like ``prune_linear_layer`` of
    # transformers 4.x did: seeded runs stay the same.
    pruned = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    pruned = pruned.to(device=layer.weight.device, dtype=layer.weight.dtype)
    with torch.no_grad():
        pruned.weight.copy_(weight)
        if bias is not None:
            pruned.bias.copy_(bias)
    return pruned


def prune_heads(model, plan: dict[int, list[int]]) -> None:
    """Remove the attention heads ``plan[layer]`` from every listed layer of a ViT/DeiT in place.

    Query, key and value lose the rows of a head, the output projection loses its columns. Replaces
    ``PreTrainedModel.prune_heads``, which ``transformers`` 5 no longer has.
    """
    import torch

    if model_family(model) != "vit":
        raise NotImplementedError(f"{type(model).__name__}: head pruning supports ViT/DeiT-style models only")
    layers = encoder_layers(model)
    for layer, heads in plan.items():
        attention = layers[layer].attention
        if not heads:
            continue
        size = attention.head_dim
        keep = torch.tensor(
            [h * size + i for h in range(attention.num_attention_heads) if h not in heads for i in range(size)],
            device=attention.q_proj.weight.device,
        )
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(attention, name, _pruned_linear(getattr(attention, name), keep, dim=0))
        attention.o_proj = _pruned_linear(attention.o_proj, keep, dim=1)
        attention.num_attention_heads -= len(heads)


def prune_random_heads(model, n_heads: int, seed: int) -> dict[int, list[int]]:
    """Prune ``n_heads`` randomly chosen heads in every layer (reproducible via ``seed``)."""
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    if not 0 <= n_heads < num_heads:
        raise ValueError(f"n_heads must be in [0, {num_heads}), got {n_heads}")
    rng = random.Random(seed)
    plan = {layer: sorted(rng.sample(range(num_heads), n_heads)) for layer in range(num_layers)}
    if n_heads:
        prune_heads(model, plan)
    return plan


def prune_alternating_heads(model, parity: str) -> dict[int, list[int]]:
    """Prune every other head per layer: ``"even"`` (0, 2, ...) or ``"odd"`` (1, 3, ...)."""
    if parity not in ("even", "odd"):
        raise ValueError("parity must be 'even' or 'odd'")
    start = 0 if parity == "even" else 1
    heads = list(range(start, model.config.num_attention_heads, 2))
    plan = {layer: heads for layer in range(model.config.num_hidden_layers)}
    prune_heads(model, plan)
    return plan


def attention_entropy(attentions) -> torch.Tensor:  # noqa: F821
    """Mean Shannon entropy over all layers, heads and query tokens.

    ``attentions`` is the tuple returned with ``output_attentions=True``; each element
    has shape ``(batch, heads, tokens, tokens)`` and rows sum to 1.
    """
    import torch

    eps = 1e-12
    per_layer = [-(a * (a + eps).log()).sum(dim=-1).mean() for a in attentions]
    return torch.stack(per_layer).mean()
