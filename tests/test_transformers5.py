"""Behaviour the move to ``transformers`` 5 could change silently: weight names, head pruning, warmup."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_pipeline import SIZE, _cfg, _tiny_model  # noqa: E402

from animal_vit.attention import prune_alternating_heads, prune_random_heads, set_attention_temperature  # noqa: E402
from animal_vit.lora import apply_lora  # noqa: E402
from animal_vit.models import accept_legacy_weight_names, current_weight_name  # noqa: E402


def _batch():
    return torch.randn(2, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("vit.encoder.layer.0.attention.attention.query.weight", "vit.layers.0.attention.q_proj.weight"),
        ("deit.encoder.layer.11.attention.attention.value.bias", "deit.layers.11.attention.v_proj.bias"),
        ("vit.encoder.layer.1.attention.output.dense.weight", "vit.layers.1.attention.o_proj.weight"),
        ("vit.encoder.layer.1.intermediate.dense.weight", "vit.layers.1.mlp.fc1.weight"),
        ("vit.encoder.layer.1.output.dense.weight", "vit.layers.1.mlp.fc2.weight"),
        (
            "swin.encoder.layers.0.blocks.1.attention.self.key.weight",
            "swin.encoder.layers.0.blocks.1.attention.k_proj.weight",
        ),
    ],
)
def test_weight_names_of_transformers_4_are_translated(old, new):
    assert current_weight_name(old) == new


@pytest.mark.parametrize(
    "modify",
    [
        lambda m: None,
        lambda m: apply_lora(m, rank=2, alpha=4, targets="all"),
        lambda m: prune_random_heads(m, 1, seed=0),
        lambda m: set_attention_temperature(m, 1.5),
    ],
    ids=["plain", "lora", "pruned", "temperature"],
)
def test_saved_checkpoints_load_with_every_weight(tmp_path, modify):
    """``save_pretrained`` writes 4.x names; loading them directly must not skip the encoder."""
    from safetensors.torch import load_file

    torch.manual_seed(0)
    source = _tiny_model()
    modify(source)
    source.save_pretrained(tmp_path)

    torch.manual_seed(1)
    target = _tiny_model()
    modify(target)
    accept_legacy_weight_names(target)
    target.load_state_dict(load_file(str(tmp_path / "model.safetensors")), strict=True)
    x = _batch()
    assert torch.equal(target.eval()(pixel_values=x).logits, source.eval()(pixel_values=x).logits)


def test_lora_dropout_masks_are_drawn_in_the_order_of_transformers_4():
    torch.manual_seed(0)
    model = _tiny_model()
    apply_lora(model, rank=2, alpha=4, dropout=0.5, targets="qv")
    attention = model.vit.layers[0].attention
    seen = []
    for name in ("q_proj", "v_proj"):
        getattr(attention, name).lora_dropout.register_forward_hook(lambda m, i, out, name=name: seen.append(name))
    model.train()(pixel_values=_batch())
    assert seen == ["v_proj", "q_proj"]


def test_swin_weights_of_transformers_4_load():
    from transformers import SwinConfig, SwinForImageClassification

    config = SwinConfig(image_size=32, patch_size=4, embed_dim=16, depths=[2], num_heads=[2], window_size=4)
    model = SwinForImageClassification(config)
    old = {}  # the names and the extra index buffer a run of transformers 4 stored
    for name, value in model.state_dict().items():
        for new, legacy in (
            (".attention.q_proj.", ".attention.self.query."),
            (".attention.k_proj.", ".attention.self.key."),
            (".attention.v_proj.", ".attention.self.value."),
            (".attention.o_proj.", ".attention.output.dense."),
            (".attention.relative_position_bias.", ".attention.self."),
            (".mlp.fc1.", ".intermediate.dense."),
            (".mlp.fc2.", ".output.dense."),
        ):
            name = name.replace(new, legacy)
        old[name] = value.clone()
    for block in (0, 1):
        old[f"swin.encoder.layers.0.blocks.{block}.attention.self.relative_position_index"] = torch.arange(256)
    accept_legacy_weight_names(model)
    model.load_state_dict(old, strict=True)


def test_pruning_a_head_equals_silencing_it():
    torch.manual_seed(0)
    model, silenced = _tiny_model(), _tiny_model()
    silenced.load_state_dict(model.state_dict())
    plan = prune_alternating_heads(model, "odd")
    size = silenced.config.hidden_size // silenced.config.num_attention_heads
    with torch.no_grad():  # a head whose columns of the output projection are zero contributes nothing
        for layer, heads in plan.items():
            for head in heads:
                silenced.vit.layers[layer].attention.o_proj.weight[:, head * size : (head + 1) * size] = 0
    assert model.vit.layers[0].attention.q_proj.out_features == 2 * size
    assert model.vit.layers[0].attention.num_attention_heads == 2
    x = _batch()
    assert torch.allclose(model(pixel_values=x).logits, silenced(pixel_values=x).logits, atol=1e-6)


@pytest.mark.parametrize("family", ["vit", "resnet"])
def test_new_head_is_drawn_like_transformers_4(tmp_path, family):
    """Seeded runs repeat the published ones only if head and generator state match 4.x."""
    from transformers import ResNetConfig, ResNetForImageClassification

    from animal_vit.config import ModelConfig
    from animal_vit.models import load_image_classifier

    if family == "vit":
        _tiny_model().save_pretrained(tmp_path)  # 3 classes, loaded below with 2: a new head
    else:
        config = ResNetConfig(embedding_size=8, hidden_sizes=[8], depths=[1], layer_type="basic", num_labels=3)
        ResNetForImageClassification(config).save_pretrained(tmp_path)

    torch.manual_seed(1)
    model = load_image_classifier(ModelConfig(checkpoint=str(tmp_path)), {0: "a", 1: "b"}, {"a": 0, "b": 1})
    state_after = torch.get_rng_state()

    torch.manual_seed(1)
    if family == "vit":  # what 4.x drew: class token, position embeddings, then the head
        torch.randn(model.vit.embeddings.cls_token.shape)
        torch.randn(model.vit.embeddings.position_embeddings.shape)
        head = torch.nn.init.trunc_normal_(torch.empty_like(model.classifier.weight), std=0.02)
        assert torch.equal(model.classifier.weight, head)
    else:  # 4.x: only the Kaiming initialisation of a linear layer
        head = torch.nn.Linear(8, 2)
        assert torch.equal(model.classifier[1].weight, head.weight)
        assert torch.equal(model.classifier[1].bias, head.bias)
    assert torch.equal(torch.get_rng_state(), state_after)


def test_warmup_ratio_still_sets_the_warmup_steps(tmp_path, tiny_checkpoint):
    from animal_vit.training import build_training_args

    cfg = _cfg(tmp_path, tiny_checkpoint, "warmup")
    cfg.training.extra["warmup_ratio"] = 0.1
    assert build_training_args(cfg, tmp_path).get_warmup_steps(200) == 20
    cfg.training.extra["warmup_steps"] = 7  # explicit steps win, as before
    assert build_training_args(cfg, tmp_path).get_warmup_steps(200) == 7
    assert cfg.training.extra["warmup_ratio"] == 0.1  # the config of the run keeps its own name
