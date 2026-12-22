"""Model loading.

Every model is a Hugging Face image classifier loaded through ``AutoConfig`` /
``AutoModelForImageClassification``, so CNNs and transformers share one pipeline:

=================  ============================================  ==========
Model              Checkpoint                                    Role
=================  ============================================  ==========
ResNet-50          ``microsoft/resnet-50``                       CNN (station 1)
ConvNeXt-T         ``facebook/convnext-tiny-224``                CNN (station 1), CNN teacher (station 2)
ViT-B/16           ``google/vit-base-patch16-224``               ViT (station 1), ViT teacher (station 2)
DeiT-Ti/16         ``facebook/deit-tiny-patch16-224``            student (station 2)
DeiT-S/16          ``facebook/deit-small-patch16-224``           student (station 2)
Swin-T             ``microsoft/swin-tiny-patch4-window7-224``    hierarchical ViT (extra configs)
=================  ============================================  ==========

"""

from __future__ import annotations

import math
import re
from typing import Any

from animal_vit.config import ModelConfig


def load_image_processor(checkpoint: str):
    """Return ``(processor, size, mean, std)`` for a Hugging Face checkpoint."""
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(checkpoint, do_rescale=False)
    size = processor.size.get("height") or processor.size.get("shortest_edge") or 224
    return processor, int(size), processor.image_mean, processor.image_std


def load_image_classifier(
    cfg: ModelConfig, id2label: dict[int, str], label2id: dict[str, int], pretrained: bool = True
):
    """Load a pretrained model and replace its head with a ``len(id2label)``-class classifier.

    With ``pretrained=False`` only the architecture is built (used when restoring a
    trained run, whose weights are loaded afterwards).
    """
    import torch
    from transformers import AutoConfig, AutoModelForImageClassification

    config = AutoConfig.from_pretrained(cfg.checkpoint)
    config.num_labels = len(id2label)
    config.id2label = id2label
    config.label2id = label2id
    if cfg.patch_size is not None:
        config.patch_size = cfg.patch_size
    if cfg.hidden_dropout_prob is not None:
        config.hidden_dropout_prob = cfg.hidden_dropout_prob
    if cfg.attn_implementation is not None:
        config._attn_implementation = cfg.attn_implementation

    if not pretrained and config.model_type == "resnet":
        model = _random_resnet_like_transformers_4(config)
    elif not pretrained:
        model = AutoModelForImageClassification.from_config(config)
    else:
        rng_state = torch.get_rng_state()
        model, loading = AutoModelForImageClassification.from_pretrained(
            cfg.checkpoint,
            config=config,
            # The 1000/21k-class head is replaced by a new one for our classes.
            ignore_mismatched_sizes=True,
            output_loading_info=True,
        )
        new = [*loading["missing_keys"], *(key for key, *_ in loading["mismatched_keys"])]
        torch.set_rng_state(rng_state)
        _draw_like_transformers_4(model, new_head=any(key.startswith("classifier") for key in new))
    accept_legacy_weight_names(model)
    if cfg.interpolate_pos_encoding:
        enable_pos_encoding_interpolation(model)
    return model


def _draw_like_transformers_4(model, new_head: bool) -> None:
    """Initialise the new classifier head with the random numbers ``transformers`` 4.x used.

    With the same seed, 5.x would draw another head for ViT (also the DeiT checkpoints, which are ViT models)
    and ResNet, and leave the generator elsewhere, so seeded runs would no longer repeat the published ones:

    - ViT: 4.x first filled the class token and the position embeddings with random numbers (overwritten by
      the pretrained weights right after), then drew the head with ``trunc_normal_``.
    - ResNet: 5.x draws the head from a normal distribution before the Kaiming initialisation 4.x used alone.

    The other architectures of this project already draw the same numbers in both versions.
    """
    import torch
    import torch.nn as nn

    family = model.base_model_prefix
    if family == "vit":
        embeddings = model.vit.embeddings
        for parameter in (embeddings.cls_token, embeddings.position_embeddings):
            torch.randn(parameter.shape)
        if new_head:
            nn.init.trunc_normal_(model.classifier.weight, mean=0.0, std=model.config.initializer_range)
            nn.init.zeros_(model.classifier.bias)
    elif family == "resnet" and new_head:
        head = model.classifier[1]
        nn.init.kaiming_uniform_(head.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(head.in_features)
        nn.init.uniform_(head.bias, -bound, bound)
    elif new_head:  # ConvNeXt, DeiT, Swin: redo the draw of 5.x, which 4.x made the same way
        nn.init.normal_(model.classifier.weight, mean=0.0, std=model.config.initializer_range)
        nn.init.zeros_(model.classifier.bias)


def _random_resnet_like_transformers_4(config):
    """A randomly initialised ResNet with the weights ``transformers`` 4.x would draw for the same seed.

    5.x draws every convolution and linear layer from a normal distribution before the initialisation 4.x
    used, which would change the from-scratch ResNet-50 runs of ``make why``. While the model is built,
    its init method is therefore swapped for the one of 4.x, so that the library keeps its own call order.
    """
    import torch.nn as nn
    from transformers import AutoModelForImageClassification
    from transformers.models.resnet.modeling_resnet import ResNetPreTrainedModel

    def initialise(model, module):
        """``ResNetPreTrainedModel._init_weights`` of transformers 4.x."""
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            bound = 1 / math.sqrt(module.in_features)
            nn.init.uniform_(module.bias, -bound, bound)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

    current = ResNetPreTrainedModel._init_weights
    ResNetPreTrainedModel._init_weights = initialise
    try:
        return AutoModelForImageClassification.from_config(config)
    finally:
        ResNetPreTrainedModel._init_weights = current


def enable_pos_encoding_interpolation(model) -> None:
    """Make every forward pass interpolate the position embeddings.

    Swaps the instance class for a subclass whose ``forward`` passes
    ``interpolate_pos_encoding=True``. Works for any model that accepts that argument.
    """
    base = type(model)

    class _WithPosInterpolation(base):  # type: ignore[misc, valid-type]
        def forward(self, pixel_values=None, labels=None, **kwargs):
            """Always interpolate the position embeddings so other input sizes work."""
            kwargs.pop("interpolate_pos_encoding", None)
            return super().forward(pixel_values=pixel_values, labels=labels, interpolate_pos_encoding=True, **kwargs)

    _WithPosInterpolation.__name__ = f"{base.__name__}WithPosInterpolation"
    model.__class__ = _WithPosInterpolation


def model_family(model) -> str:
    """``"vit"`` for ViT/DeiT/BEiT (global attention over a token sequence), ``"swin"``, or ``"cnn"``."""
    prefix = model.base_model_prefix
    if prefix in ("vit", "deit", "beit"):
        return "vit"
    if prefix == "swin":
        return "swin"
    return "cnn"


def backbone(model):
    """Return the backbone (``model.vit``, ``model.resnet``, ``model.swin``, ...)."""
    return getattr(model, model.base_model_prefix)


def encoder_layers(model) -> list[Any]:
    """The transformer blocks of a ViT-like model, in order (used by ``last_n:k`` fine-tuning)."""
    base = backbone(model)
    return list(base.layers if hasattr(base, "layers") else base.encoder.layer)


#: Module names of ``transformers`` 4.x in saved weights -> names of the 5.x modules (ViT, DeiT, Swin).
_LEGACY_NAMES = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.self.query.", ".attention.q_proj."),
    (".attention.self.key.", ".attention.k_proj."),
    (".attention.self.value.", ".attention.v_proj."),
    (".attention.self.relative_position_bias_table", ".attention.relative_position_bias.relative_position_bias_table"),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
)


def current_weight_name(name: str) -> str:
    """Translate a weight name of the ``transformers`` 4.x layout to the 5.x layout."""
    name = re.sub(r"^(vit|deit)\.encoder\.layer\.", r"\1.layers.", name)
    for old, new in _LEGACY_NAMES:
        name = name.replace(old, new)
    return name


def accept_legacy_weight_names(model) -> None:
    """Make ``model.load_state_dict`` accept weights stored under ``transformers`` 4.x names.

    Runs trained with 4.x store those names, and ``save_pretrained`` of 5.x still writes them (so that
    checkpoints stay exchangeable). Both :func:`animal_vit.training.load_run` and the ``Trainer`` (when it
    restores the best epoch) pass such a file straight to ``load_state_dict``, which would skip every
    encoder weight.
    """

    def rename(module, state_dict, prefix, *_):
        expected = module.state_dict(prefix=prefix)
        for name in [n for n in state_dict if n not in expected]:
            if name.endswith(".attention.self.relative_position_index"):
                del state_dict[name]  # Swin: a fixed index table that 5.x recomputes instead of storing
                continue
            new = current_weight_name(name)
            if new in expected:
                state_dict[new] = state_dict.pop(name)

    model.register_load_state_dict_pre_hook(rename)


def set_trainable(model, mode: str = "all") -> tuple[int, int]:
    """Freeze parameters according to ``mode`` and return ``(trainable, total)``.

    - ``"all"``       full fine-tuning (default in every original experiment)
    - ``"head"``      classifier only (lecture 03: strategy for < 10k images)
    - ``"last_n:k"``  classifier + last ``k`` encoder blocks
    """
    if mode != "all":
        for param in model.parameters():
            param.requires_grad = False
        for name, param in model.named_parameters():
            if "classifier" in name:
                param.requires_grad = True
        if mode.startswith("last_n:"):
            k = int(mode.split(":", 1)[1])
            for block in encoder_layers(model)[-k:]:
                for param in block.parameters():
                    param.requires_grad = True
        elif mode != "head":
            raise ValueError(f"Unknown trainable mode '{mode}'")
    return count_parameters(model)


def count_parameters(model) -> tuple[int, int]:
    """Return ``(trainable, total)`` parameter counts of ``model``."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
