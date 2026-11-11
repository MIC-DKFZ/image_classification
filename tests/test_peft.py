"""PEFT methods across encoder families: structure lookup, trainable parameters, hooks and checkpoint round trips.

Tiny randomly initialised models only (timm ViT / ViT without CLS / Eva / ResNet, Hugging Face ViT /
DINOv2 / DINOv3 from small configs, dynamic-network-architectures PRIMUS); CPU, no downloads.
"""
from __future__ import annotations

import copy
import warnings

import pytest
import torch
import torch.nn as nn
from pydantic import TypeAdapter

from glovita.configs.peft import PeftConfig
from glovita.models.factory import ComposedModel
from glovita.models.heads.classification import ClassificationHead
from glovita.models.peft.arch import block_layout, declared_num_prefix_tokens, find_blocks, resolve_target_modules
from glovita.models.peft.registry import apply_peft

METHODS = [
    "linear_probing", "full_finetuning", "partial_finetuning", "bitfit", "ln_tuning", "ssf", "difffit",
    "lora", "adalora", "loha", "lokr", "oft", "boft", "vera", "ia3", "fourierft", "adapt_former",
    "convpass", "rep_adapter", "fact", "gps", "visual_prompt_tuning",
]
ANY_BACKBONE = {"linear_probing", "full_finetuning", "bitfit", "ln_tuning", "gps"}
EXTRA = {
    "partial_finetuning": {"num_frozen_layers": 1},
    "fourierft": {"fourierft_n_frequency": 50},
    "boft": {"boft_block_size": 4},
    "oft": {"oft_r": 4},
}
ENCODERS = ["timm_vit", "timm_vit_nocls", "timm_eva", "hf_vit", "hf_dinov2", "hf_dinov3", "primus"]

_CONFIG = TypeAdapter(PeftConfig)


def peft_config(method: str, **overrides):
    return _CONFIG.validate_python({"method": method, **EXTRA.get(method, {}), **overrides})


# ---------------------------------------------------------------------------
# Tiny encoders
# ---------------------------------------------------------------------------

class _HFEncoder(nn.Module):
    def __init__(self, model: nn.Module, dim: int):
        super().__init__()
        self.model = model
        self.output_dim = dim
        self.features_are_tokens = True

    def forward_features(self, x):
        return self.model(x).last_hidden_state


class _PrimusEncoder(nn.Module):
    def __init__(self, model: nn.Module, dim: int):
        super().__init__()
        self.model = model
        self.output_dim = dim
        self.features_are_tokens = False

    def forward_features(self, x):
        from glovita.models.img_encoder.dynamic import primus_forward_features
        return primus_forward_features(self.model, x)


def _compose(encoder: nn.Module, aggregation: str = "cls_token") -> ComposedModel:
    head = ClassificationHead(input_dim=encoder.output_dim, num_classes=3, dropout=0.0, init_std=None)
    return ComposedModel(encoder, head, aggregation)


def build(name: str, seed: int = 0):
    """(model, input) for a tiny encoder of family *name*."""
    torch.manual_seed(seed)
    if name.startswith("timm"):
        from glovita.models.img_encoder.timm import TimmEncoder
        if name == "timm_vit":
            enc = TimmEncoder("vit_tiny_patch16_224", False, 3, dict(img_size=32, depth=2))
            return _compose(enc), torch.randn(2, 3, 32, 32)
        if name == "timm_vit_nocls":  # no CLS token, non-square 2 x 3 patch grid
            enc = TimmEncoder("vit_tiny_patch16_224", False, 3, dict(img_size=(32, 48), depth=2, class_token=False, global_pool=""))
            return _compose(enc, "mean_all"), torch.randn(2, 3, 32, 48)
        if name == "timm_eva":
            enc = TimmEncoder("eva02_tiny_patch14_224", False, 3, dict(img_size=28, depth=2))
            return _compose(enc), torch.randn(2, 3, 28, 28)
        if name == "timm_resnet":
            enc = TimmEncoder("resnet18", False, 3, {})
            return _compose(enc), torch.randn(2, 3, 32, 32)
    if name == "hf_vit":
        from transformers import ViTConfig, ViTModel
        cfg = ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, image_size=32, patch_size=8)
        return _compose(_HFEncoder(ViTModel(cfg), 64)), torch.randn(2, 3, 32, 32)
    if name == "hf_dinov2":
        from transformers import Dinov2Config, Dinov2Model
        cfg = Dinov2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, mlp_ratio=2, image_size=32, patch_size=8)
        return _compose(_HFEncoder(Dinov2Model(cfg), 64)), torch.randn(2, 3, 32, 32)
    if name == "hf_dinov3":
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        cfg = DINOv3ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                              image_size=32, patch_size=8, num_register_tokens=4)
        return _compose(_HFEncoder(DINOv3ViTModel(cfg), 64)), torch.randn(2, 3, 32, 32)
    if name == "primus":
        from dynamic_network_architectures.architectures.primus import Primus
        m = Primus(input_channels=1, embed_dim=96, patch_embed_size=(8, 8, 8), num_classes=1, eva_depth=2, eva_numheads=2,
                   input_shape=(16, 16, 32), num_register_tokens=2, init_values=0.1, scale_attn_inner=True)
        m.up_projection = nn.Identity()
        return _compose(_PrimusEncoder(m, 96)), torch.randn(2, 1, 16, 16, 32)
    raise KeyError(name)


def _record(store: dict, key: str, value) -> None:
    """Keep the first value seen under *key*; returns None, so it can be used inside forward hooks."""
    store.setdefault(key, value)


def _trainable(model: nn.Module) -> dict:
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


# ---------------------------------------------------------------------------
# Method x encoder: forward, gradients, strict checkpoint round trip (finding 1)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize("method", METHODS)
def test_method_roundtrip(method, encoder):
    warnings.filterwarnings("ignore")
    cfg = peft_config(method)
    model, x = build(encoder)
    model = apply_peft(model, cfg)

    # every trainable parameter gets a gradient (DDP needs no find_unused_parameters)
    model.train()
    out = model(x, target=torch.tensor([0, 1]))
    loss = out.square().mean() + (model.latest_aux_loss if model.latest_aux_loss is not None else 0)
    loss.backward()
    trainable = _trainable(model)
    assert trainable
    assert all(p.requires_grad for p in model.cls_head.parameters())
    no_grad = [n for n, p in trainable.items() if p.grad is None]
    assert not no_grad, no_grad

    # perturb, save, rebuild with a different seed, load strictly: same outputs
    with torch.no_grad():
        for p in trainable.values():
            p.add_(torch.randn_like(p) * 0.02)
    model.eval()
    with torch.no_grad():
        y = model(x)
    state = model.state_dict()
    keys_before = set(state)
    with torch.no_grad():
        model(x)
    assert set(model.state_dict()) == keys_before, "state dict keys change on the first forward"

    fresh, _ = build(encoder, seed=123)
    fresh = apply_peft(fresh, cfg)
    fresh.load_state_dict(state, strict=True)
    fresh.eval()
    with torch.no_grad():
        torch.testing.assert_close(fresh(x), y)


IDENTITY_AT_INIT = set(METHODS) - {"fourierft", "visual_prompt_tuning"}


@pytest.mark.slow
@pytest.mark.parametrize("encoder", ["timm_vit", "timm_eva", "hf_dinov2", "hf_dinov3", "primus"])
@pytest.mark.parametrize("method", sorted(IDENTITY_AT_INIT))
def test_identity_at_init(method, encoder):
    warnings.filterwarnings("ignore")
    base, x = build(encoder)
    base.eval()
    with torch.no_grad():
        y0 = base(x)
    model = apply_peft(copy.deepcopy(base), peft_config(method))
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x), y0, atol=1e-5, rtol=1e-5)


def test_fourierft_init_weights_option_gives_identity():
    base, x = build("timm_vit")
    base.eval()
    with torch.no_grad():
        y0 = base(x)
    model = apply_peft(copy.deepcopy(base), peft_config("fourierft", fourierft_init_weights=True)).eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x), y0)


def test_infer_style_reload_after_training():
    """build -> apply_peft -> load_state_dict(strict) of a checkpoint saved after training (glovita.cli.infer)."""
    model, x = build("hf_dinov3")
    model = apply_peft(model, peft_config("lora"))
    assert model.encoder.model is model.model  # synced at apply time, not at the first forward
    model.train()
    model(x).sum().backward()
    state = model.state_dict()
    assert any(k.startswith("encoder.model.base_model.model.") for k in state)
    fresh, _ = build("hf_dinov3", seed=1)
    apply_peft(fresh, peft_config("lora")).load_state_dict(state, strict=True)


# ---------------------------------------------------------------------------
# Structure lookup (findings 4, 5, 6, 14)
# ---------------------------------------------------------------------------

LORA_DEFAULT_TARGETS = {
    "timm_vit": {"attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"},
    "timm_eva": {"attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"},
    "hf_vit": {"attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj", "mlp.fc1", "mlp.fc2"},
    "hf_dinov2": {"attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj", "mlp.fc1", "mlp.fc2"},
    "hf_dinov3": {"attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj", "mlp.up_proj", "mlp.down_proj"},
    "primus": {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1_g", "mlp.fc1_x", "mlp.fc2"},
}


@pytest.mark.parametrize("encoder", sorted(LORA_DEFAULT_TARGETS))
def test_lora_default_targets_cover_attention_and_mlp(encoder):
    model, _ = build(encoder)
    model = apply_peft(model, peft_config("lora"))
    adapted = {n.replace("base_model.model.", "", 1) for n, m in model.model.named_modules() if hasattr(m, "lora_A")}
    blocks = find_blocks(model.model.base_model.model)
    assert len(blocks) == 2
    for block_name, _, _ in blocks:
        rel = {n[len(block_name) + 1:] for n in adapted if n.startswith(block_name + ".")}
        assert rel == LORA_DEFAULT_TARGETS[encoder]
    assert all(any(n.startswith(b + ".") for b, _, _ in blocks) for n in adapted)  # nothing outside the blocks


class _V4ViTSelfAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.query, self.key, self.value = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)


class _V4ViTSelfOutput(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.dense, self.dropout = nn.Linear(d, d), nn.Dropout(0.0)


class _V4ViTAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attention, self.output = _V4ViTSelfAttention(d), _V4ViTSelfOutput(d)


class _V4ViTLayer(nn.Module):
    """transformers 4 ViTLayer naming: attention.attention.query, intermediate.dense, output.dense."""

    def __init__(self, d=16):
        super().__init__()
        self.attention = _V4ViTAttention(d)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(d, 2 * d)
        self.output = nn.Module()
        self.output.dense, self.output.dropout = nn.Linear(2 * d, d), nn.Dropout(0.0)
        self.layernorm_before, self.layernorm_after = nn.LayerNorm(d), nn.LayerNorm(d)


def test_transformers4_vit_naming_is_resolved():
    layout = block_layout(_V4ViTLayer())
    assert layout is not None
    assert (layout.q, layout.k, layout.v) == ("attention.attention.query", "attention.attention.key", "attention.attention.value")
    assert layout.proj == "attention.output.dense"
    assert layout.fc1 == ("intermediate.dense",) and layout.fc2 == "output.dense"
    assert layout.mlp_anchor == "output.dropout"
    backbone = nn.Module()
    backbone.encoder = nn.Module()
    backbone.encoder.layer = nn.ModuleList([_V4ViTLayer(), _V4ViTLayer()])
    names = resolve_target_modules(backbone, ["attn.q_proj", "mlp.fc1", "attention.output.dense"])
    assert names == [
        "encoder.layer.0.attention.attention.query", "encoder.layer.1.attention.attention.query",
        "encoder.layer.0.intermediate.dense", "encoder.layer.1.intermediate.dense",
        "encoder.layer.0.attention.output.dense", "encoder.layer.1.attention.output.dense",
    ]


def test_target_validation_is_consistent_and_accepts_raw_names():
    model, x = build("timm_vit")
    # raw block module names are accepted by every HF-peft method
    for method, field in (("lora", "lora_target_modules"), ("loha", "loha_target_modules"), ("lokr", "lokr_target_modules")):
        m, _ = build("timm_vit")
        m = apply_peft(m, peft_config(method, **{field: ["attn.qkv"]}))
        m(x)
    # unknown names raise for every method (LoHa / LoKr used to drop them silently)
    for method, field in (("lora", "lora_target_modules"), ("loha", "loha_target_modules"), ("vera", "vera_target_modules")):
        m, _ = build("timm_vit")
        with pytest.raises(ValueError, match="matches no module"):
            apply_peft(m, peft_config(method, **{field: ["attn.does_not_exist"]}))


def test_gated_mlp_roles():
    model, _ = build("primus")
    blocks = find_blocks(model.model)
    assert resolve_target_modules(model.model, ["mlp.fc1_g"]) == [f"{n}.mlp.fc1_g" for n, _, _ in blocks]
    assert resolve_target_modules(model.model, ["mlp.fc1"]) == [f"{n}.mlp.fc1_{s}" for n, _, _ in blocks for s in "gx"]


@pytest.mark.parametrize("method", sorted(set(METHODS) - ANY_BACKBONE))
def test_cnn_backbones_get_a_clear_error(method):
    model, _ = build("timm_resnet")
    with pytest.raises(ValueError, match="needs a transformer backbone"):
        apply_peft(model, peft_config(method))


@pytest.mark.parametrize("method", sorted(ANY_BACKBONE))
def test_cnn_backbones_any_backbone_methods(method):
    model, x = build("timm_resnet")
    model = apply_peft(model, peft_config(method))
    model(x).sum().backward()
    if method == "ln_tuning":  # BatchNorm affine parameters are tuned on CNNs
        bn = [p for m in model.model.modules() if isinstance(m, nn.BatchNorm2d) for p in m.parameters()]
        assert bn and all(p.requires_grad for p in bn)


# ---------------------------------------------------------------------------
# Head unfreezing by module, unused parameters (finding 11)
# ---------------------------------------------------------------------------

def test_backbone_head_is_not_unfrozen_by_name():
    from glovita.models.img_encoder.timm import TimmEncoder
    torch.manual_seed(0)
    enc = TimmEncoder("convnext_atto", False, 3, {})
    model = apply_peft(_compose(enc, "mean_all"), peft_config("linear_probing"))
    assert set(_trainable(model)) == {f"cls_head.{n}" for n, _ in model.cls_head.named_parameters()}
    model = apply_peft(_compose(TimmEncoder("convnext_atto", False, 3, {}), "mean_all"), peft_config("bitfit"))
    backbone_trainable = [n for n in _trainable(model) if not n.startswith("cls_head.")]
    assert backbone_trainable and all(n.endswith("bias") for n in backbone_trainable)  # e.g. not head.norm.weight


@pytest.mark.parametrize("encoder", ["hf_vit", "hf_dinov2", "hf_dinov3"])
@pytest.mark.parametrize("method", ["full_finetuning", "bitfit"])
def test_unused_hf_parameters_stay_frozen(encoder, method):
    model, x = build(encoder)
    model = apply_peft(model, peft_config(method))
    names = set(_trainable(model))
    assert not any("pooler" in n or n.endswith("mask_token") for n in names)


# ---------------------------------------------------------------------------
# IA3 (finding 10)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("encoder,ff", [("timm_vit", "mlp.fc2"), ("hf_dinov3", "mlp.down_proj"), ("primus", "mlp.fc2")])
def test_ia3_scales_the_mlp_hidden_activation(encoder, ff):
    model, _ = build(encoder)
    model = apply_peft(model, peft_config("ia3"))
    cfg = model.model.peft_config["default"]
    assert all(m.endswith(ff) for m in cfg.feedforward_modules)
    vectors = {n: m.ia3_l["default"].shape for n, m in model.model.named_modules() if hasattr(m, "ia3_l") and n.endswith(ff)}
    assert vectors and all(shape[0] == 1 for shape in vectors.values())  # (1, in_features): scales the input


# ---------------------------------------------------------------------------
# AdaptFormer / ConvPass anchors (findings 7, 8, 12)
# ---------------------------------------------------------------------------

def _hub_dinov2():
    import sys
    path = "/home/s522r/Desktop/mic_rocket/wp5/dinov2"
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        from dinov2.models.vision_transformer import DinoVisionTransformer
    except Exception:
        pytest.skip("torch-hub DINOv2 code not available")
    torch.manual_seed(0)
    m = DinoVisionTransformer(img_size=28, patch_size=14, embed_dim=64, depth=2, num_heads=4, in_chans=3,
                              ffn_layer="mlp", init_values=1e-5, block_chunks=0, num_register_tokens=2)

    class HubEnc(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model, self.output_dim, self.features_are_tokens = model, model.embed_dim, True

        def forward_features(self, x):
            f = self.model.forward_features(x)
            return torch.cat([f["x_norm_clstoken"].unsqueeze(1), f["x_norm_patchtokens"]], dim=1)

    return _compose(HubEnc(m)), torch.randn(2, 3, 28, 28)


@pytest.mark.parametrize("mode", ["parallel", "sequential"])
def test_adaptformer_on_hub_dinov2_after_layer_scale(mode):
    model, x = _hub_dinov2()
    model = apply_peft(model, peft_config("adapt_former", mode=mode))
    calls = []
    for blk in model.model.blocks:
        blk.ls2.register_forward_hook(lambda m, i, o: calls.append(o.shape))
    model(x).sum().backward()
    assert len(calls) == len(model.model.blocks)  # the anchor runs once per block (mlp.drop ran twice)
    # the adapter output is not multiplied by the layer scale: with a non-zero up-projection the
    # block output changes by the full adapter output
    blk = model.model.blocks[0]
    with torch.no_grad():
        blk.adapter.up_proj.bias.fill_(1.0)
    seen = {}
    blk.register_forward_hook(lambda m, i, o: _record(seen, "out", o))
    blk.register_forward_pre_hook(lambda m, i: _record(seen, "in", i[0]))
    model.eval()
    with torch.no_grad():
        model(x)
        ref_x = seen["in"]
        # .forward bypasses the PEFT hooks on norm2 / ls2
        attn_out = ref_x + blk.ls1.forward(blk.attn(blk.norm1.forward(ref_x)))
        ls2_mlp = blk.ls2.forward(blk.mlp(blk.norm2.forward(attn_out)))
        if mode == "parallel":
            expected = attn_out + ls2_mlp + blk.adapter(attn_out, add_residual=False)
        else:
            expected = attn_out + blk.adapter(ls2_mlp)
    torch.testing.assert_close(seen["out"], expected, atol=1e-5, rtol=1e-4)


def test_convpass_follows_the_official_design():
    model, x = build("timm_vit")
    model = apply_peft(model, peft_config("convpass", scale=0.5))
    blk = model.model.blocks[0]
    assert hasattr(blk, "convpass_attn") and hasattr(blk, "convpass_mlp")
    for adapter in (blk.convpass_attn, blk.convpass_mlp):
        with torch.no_grad():
            adapter.up.bias.fill_(0.3)
            adapter.conv.weight.normal_()
    seen = {}
    blk.register_forward_hook(lambda m, i, o: _record(seen, "out", o))
    blk.register_forward_pre_hook(lambda m, i: _record(seen, "in", i[0]))
    model.eval()
    with torch.no_grad():
        model(x)
        # x + ls1(attn(norm1 x)) + s * Convpass_attn(norm1 x), then the same around the MLP;
        # .forward bypasses the PEFT hooks on the norms and layer scales
        h = seen["in"]
        n1 = blk.norm1.forward(h)
        h = h + blk.ls1.forward(blk.attn(n1)) + 0.5 * blk.convpass_attn(n1)
        n2 = blk.norm2.forward(h)
        h = h + blk.ls2.forward(blk.mlp(n2)) + 0.5 * blk.convpass_mlp(n2)
    torch.testing.assert_close(seen["out"], h, atol=1e-5, rtol=1e-4)


def test_convpass_grid_without_cls_and_non_square():
    """The conv must see the true 2 x 3 patch grid; the CLS-free sequence must not be split as 1 + isqrt."""
    model, x = build("timm_vit_nocls")
    model = apply_peft(model, peft_config("convpass"))
    adapter = model.model.blocks[0].convpass_mlp
    grids = []
    adapter.conv.register_forward_hook(lambda m, i, o: grids.append(tuple(i[0].shape[2:])))
    model(x)
    assert grids[0] == (2, 3)

    # prefix tokens (CLS) go through the conv as a 1 x 1 map: only the centre tap
    model, x = build("timm_vit")
    model = apply_peft(model, peft_config("convpass"))
    adapter = model.model.blocks[0].convpass_attn
    with torch.no_grad():
        adapter.conv.weight.normal_()
        adapter.up.weight.normal_()
    tokens = torch.randn(1, 5, 192)  # 1 CLS + 2 x 2 grid
    adapter.grid_ctx.grid = (2, 2)
    out = adapter.eval()(tokens)
    h = adapter.act(adapter.down(tokens[:, :1])).transpose(1, 2).reshape(1, -1, 1, 1)
    cls = adapter.conv(h).flatten(2).transpose(1, 2)
    torch.testing.assert_close(out[:, :1], adapter.up(adapter.act(cls)))


# ---------------------------------------------------------------------------
# VPT (finding 9)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("encoder", ["timm_vit", "timm_vit_nocls", "timm_eva", "hf_vit", "hf_dinov2", "hf_dinov3", "primus"])
@pytest.mark.parametrize("deep", [False, True])
def test_vpt_prompts_after_prefix_and_stripped(encoder, deep):
    model, x = build(encoder)
    n_prefix = declared_num_prefix_tokens(model)
    base_tokens = {}
    blocks = find_blocks(model.model)
    blocks[-1][1].register_forward_hook(lambda m, i, o: _record(base_tokens, "n", (o[0] if isinstance(o, tuple) else o).shape[1]))
    model.eval()
    with torch.no_grad():
        model(x)
    model = apply_peft(model, peft_config("visual_prompt_tuning", num_tokens=3, deep=deep))
    seen = {}
    first = blocks[0][1]
    first.register_forward_hook(lambda m, i, o: _record(seen, "first_in", i[0]))
    blocks[-1][1].register_forward_hook(lambda m, i, o: _record(seen, "last_out", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        model(x)
    assert seen["first_in"].shape[1] == base_tokens["n"] + 3       # prompts inside the blocks
    assert seen["last_out"].shape[1] == base_tokens["n"]           # and removed after the last block
    prompts = model.prompt_proj(model.prompt_embeddings)[0]
    torch.testing.assert_close(seen["first_in"][0, n_prefix:n_prefix + 3], prompts)
    # no alias of the blocks on the composed model (duplicate state-dict keys)
    assert not any(k.startswith("blocks.") for k in model.state_dict())


def test_vpt_deep_layers():
    model, _ = build("timm_vit")
    with pytest.raises(ValueError, match="deep_layers"):
        apply_peft(model, peft_config("visual_prompt_tuning", deep=True, deep_layers=[0, 5]))
    model, x = build("timm_vit")
    model = apply_peft(model, peft_config("visual_prompt_tuning", deep=True, deep_layers=[0, 1]))
    assert model.deep_prompt_embeddings.shape[0] == 1  # one row per prompted layer after the first
    model(x).sum().backward()
    assert model.deep_prompt_embeddings.grad is not None and model.prompt_embeddings.grad is not None


# ---------------------------------------------------------------------------
# Partial fine-tuning (finding 13)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("encoder,final_norm", [("hf_vit", "layernorm"), ("hf_dinov2", "layernorm"), ("hf_dinov3", "norm"),
                                                ("timm_vit", "norm"), ("primus", "eva.norm")])
def test_partial_finetuning_via_block_search(encoder, final_norm):
    model, _ = build(encoder)
    model = apply_peft(model, peft_config("partial_finetuning", num_frozen_layers=1))
    blocks = find_blocks(model.model)
    assert not any(p.requires_grad for p in blocks[0][1].parameters())
    assert all(p.requires_grad for p in blocks[1][1].parameters())
    assert all(p.requires_grad for p in model.model.get_submodule(final_norm).parameters())


# ---------------------------------------------------------------------------
# GPS (findings 2, 3)
# ---------------------------------------------------------------------------

class _FakeAccelerator:
    device = torch.device("cpu")
    is_main_process = True
    mixed_precision = "no"

    @staticmethod
    def unwrap_model(model):
        return model

    @staticmethod
    def autocast():
        import contextlib
        return contextlib.nullcontext()


def _gps_setup(optimizer_name="AdamW", weight_decay=0.05, loader=None):
    from glovita.models.peft.gps import maybe_apply_gps
    model, x = build("timm_vit")
    model = apply_peft(model, peft_config("gps", gps_topk_per_row=1))
    params = [p for p in model.parameters() if p.requires_grad]
    opt_cls = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam, "SGD": torch.optim.SGD}[optimizer_name]
    kwargs = {"lr": 1e-2, "weight_decay": weight_decay}
    if optimizer_name == "SGD":
        kwargs["momentum"] = 0.9
    optimizer = opt_cls(params, **kwargs)
    if loader is None:
        data = torch.utils.data.TensorDataset(torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 2, 0]))
        loader = torch.utils.data.DataLoader(data, batch_size=2)
    maybe_apply_gps(model, optimizer, loader, nn.CrossEntropyLoss(), _FakeAccelerator())
    return model, x, optimizer


@pytest.mark.parametrize("optimizer_name", ["AdamW", "Adam", "SGD"])
def test_gps_frozen_elements_do_not_move(optimizer_name):
    model, x, optimizer = _gps_setup(optimizer_name)
    before = {n: p.detach().clone() for n, p in model.model.named_parameters()}
    for _ in range(3):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), torch.tensor([0, 1])).backward()
        optimizer.step()
    masks = model._gps_masks
    moved_selected = 0
    for name, p in model.model.named_parameters():
        frozen = masks[name] == 0
        assert torch.equal(p.detach()[frozen], before[name][frozen]), name
        moved_selected += int((p.detach() != before[name])[~frozen].sum())
    assert moved_selected > 0
    assert all(g["weight_decay"] == 0.05 for g in optimizer.param_groups)  # restored after each step


def test_gps_calibration_uses_the_loader_batches_and_collate():
    """Dict batches (MIL bags) with the loader's own collate_fn; batch_size None (batch_sampler loaders)."""
    images = torch.randn(4, 3, 32, 32)
    data = [({"image": images[i]}, i % 3) for i in range(4)]

    def collate(items):
        return {"image": torch.stack([d["image"] for d, _ in items])}, torch.tensor([y for _, y in items])

    sampler = torch.utils.data.BatchSampler(torch.utils.data.SequentialSampler(data), batch_size=2, drop_last=False)
    loader = torch.utils.data.DataLoader(data, batch_sampler=sampler, collate_fn=collate)
    assert loader.batch_size is None

    from glovita.models.peft.gps import calibration_batches, move_to_device
    batches = calibration_batches(loader, 1)
    assert len(batches) == 1 and batches[0][0]["image"].shape == (2, 3, 32, 32)
    moved = move_to_device(batches[0], torch.device("cpu"))
    assert isinstance(moved[0], dict)

    class _DictModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x, target=None):
            return self.inner(x["image"], target=target)

    from glovita.models.peft.gps import calculate_gradient
    model, _ = build("timm_vit")
    model = apply_peft(model, peft_config("gps"))
    calculate_gradient(_DictModel(model), batches, nn.CrossEntropyLoss())
    assert model.model.blocks[0].attn.qkv.weight.grad is not None


def test_gps_calibration_does_not_leave_persistent_workers_running():
    from glovita.models.peft.gps import calibration_batches

    data = torch.utils.data.TensorDataset(torch.randn(8, 3), torch.arange(8))
    loader = torch.utils.data.DataLoader(data, batch_size=2, num_workers=2, persistent_workers=True)
    assert len(calibration_batches(loader, 1)) == 1
    assert loader._iterator is None
    assert len(list(loader)) == 4  # the loader still works afterwards


# ---------------------------------------------------------------------------
# RepAdapter (official design)
# ---------------------------------------------------------------------------

def _trained_rep_adapter(encoder, **overrides):
    """A RepAdapter model with non-zero (as if trained) adapter weights."""
    from glovita.models.peft.rep_adapter import RepAdapterModule

    model, x = build(encoder)
    model = apply_peft(model, peft_config("rep_adapter", **overrides))
    torch.manual_seed(1)
    for module in model.modules():
        if isinstance(module, RepAdapterModule):
            nn.init.normal_(module.conv_B.weight, std=0.2)
            nn.init.normal_(module.conv_B.bias, std=0.2)
            nn.init.normal_(module.conv_A.bias, std=0.2)
    return model.eval(), x


def test_rep_adapter_follows_the_official_design():
    from glovita.models.peft.arch import find_blocks
    from glovita.models.peft.rep_adapter import RepAdapterModule

    model, _ = build("timm_vit")
    model = apply_peft(model, peft_config("rep_adapter", repadapter_scale=0.1))
    blocks = find_blocks(model.model)
    for _, blk, _ in blocks:
        for name in ("adapter_attn", "adapter_mlp"):
            adapter = getattr(blk, name)
            assert isinstance(adapter, RepAdapterModule)
            assert adapter.conv_A.out_features == 8 and adapter.conv_B.groups == 2 and adapter.scale == 0.1
            assert adapter.dropout.p == 0.1
            assert torch.count_nonzero(adapter.conv_B.weight) == 0 and torch.count_nonzero(adapter.conv_A.bias) == 0
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all("adapter_" in n or n.startswith(("head", "cls_head")) or ".head." in n for n in trainable), trainable
    assert sum("adapter_" in n for n in trainable) == 2 * len(blocks) * 4  # A, B weights and biases per adapter

    attn_only, _ = build("timm_vit")
    attn_only = apply_peft(attn_only, peft_config("rep_adapter", repadapter_placement="attn"))
    assert all(not hasattr(blk, "adapter_mlp") for _, blk, _ in find_blocks(attn_only.model))

    with pytest.raises(ValueError):
        peft_config("rep_adapter", repadapter_bottleneck=8, repadapter_groups=3)


@pytest.mark.parametrize("encoder", ["timm_vit", "timm_eva", "hf_vit", "hf_dinov2", "hf_dinov3", "primus"])
def test_rep_adapter_merges_into_the_backbone(encoder):
    from glovita.models.peft.rep_adapter import merge_rep_adapters

    model, x = _trained_rep_adapter(encoder)
    with torch.no_grad():
        before = model(x)
    assert merge_rep_adapters(model) > 0
    with torch.no_grad():
        after = model(x)
    assert torch.allclose(before, after, atol=1e-4, rtol=1e-4), (before - after).abs().max()

    # the merged state is saved: a reloaded merged model does not apply the adapters twice (merging may add
    # biases to bias-free projections, so a merged state loads into a merged model)
    clone, _ = _trained_rep_adapter(encoder, repadapter_scale=0.5)
    merge_rep_adapters(clone)
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.allclose(clone(x), before, atol=1e-4, rtol=1e-4)
