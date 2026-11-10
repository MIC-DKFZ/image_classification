"""Model construction fixes: encoders, feature aggregation, CLAM, video decoder (tiny models, CPU, no downloads)."""
import pytest
import torch
import torch.nn as nn

from glovita.configs.model import (
    ClamHeadConfig,
    FramewiseDecoder1DHeadConfig,
    ModelConfig,
    PrimusEncoderConfig,
    RegressionHeadConfig,
    ResidualEncoderConfig,
    TimmEncoderConfig,
    TorchvisionEncoderConfig,
    TorchvisionVideoEncoderConfig,
    TransformerEncoderConfig,
)
from glovita.models.factory import build_head, build_model
from glovita.models.feature_aggregator import aggregate_features, aggregated_feature_dim
from glovita.models.img_encoder.common import adapt_input_conv_weight, adapted_conv, parameters_to_buffers


def _trainable_without_grad(module: nn.Module, loss: torch.Tensor) -> list[str]:
    params = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, [p for _, p in params], allow_unused=True)
    return [n for (n, _), g in zip(params, grads) if g is None]


def _save_hf(tmp_path, name, config):
    from transformers import AutoModel

    path = tmp_path / name
    AutoModel.from_config(config).save_pretrained(path)
    return str(path)


_HF_SMALL = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, image_size=32, patch_size=8)


# --- 1, 8, 19: Hugging Face encoders ------------------------------------------------------------


def test_transformer_default_is_plain_vit():
    assert "mae" not in TransformerEncoderConfig().type


def test_vit_mae_returns_all_patches_in_order(tmp_path):
    from transformers import ViTMAEConfig

    from glovita.models.img_encoder.transformer import TransformerEncoder

    path = _save_hf(tmp_path, "mae", ViTMAEConfig(**_HF_SMALL))
    encoder = TransformerEncoder(path, pretrained=True, input_channels=3).eval()
    x = torch.randn(2, 3, 32, 32)
    tokens = encoder.forward_features(x)
    assert tokens.shape == (2, 1 + 16, 32)
    assert torch.equal(tokens, encoder.forward_features(x))  # no random masking in eval
    # patches keep their order: the masking step restores the identity permutation
    _, mask, ids_restore = encoder.model.embeddings(x, noise=encoder._identity_noise(x))
    assert not mask.any() and torch.equal(ids_restore, torch.arange(16).expand(2, -1))


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_vit_input_channels_and_no_unused_parameters(tmp_path, channels):
    from transformers import ViTConfig

    from glovita.models.img_encoder.transformer import TransformerEncoder

    path = _save_hf(tmp_path, "vit", ViTConfig(**_HF_SMALL))
    encoder = TransformerEncoder(path, pretrained=True, input_channels=channels)
    reference = TransformerEncoder(path, pretrained=True, input_channels=3)
    x = torch.randn(2, 1, 32, 32).expand(-1, channels, -1, -1)
    tokens = encoder.forward_features(x)
    assert tokens.shape == (2, 17, 32) and encoder.num_prefix_tokens == 1
    # an input equal in all channels gives the same tokens as the RGB model (exact for 1 and multiples of 3)
    assert channels == 2 or torch.allclose(tokens, reference.forward_features(x[:, :1].expand(-1, 3, -1, -1)), atol=1e-4)
    # the pooler is not a trainable parameter (DDP with find_unused_parameters=False)
    assert _trainable_without_grad(encoder, tokens.sum()) == []
    # checkpoints that still contain the pooler load strictly
    state = reference.model.state_dict()
    state["pooler.dense.weight"] = torch.zeros(32, 32)
    state["pooler.dense.bias"] = torch.zeros(32)
    reference.model.load_state_dict(state, strict=True)


# --- 20: Curia ----------------------------------------------------------------------------------


def _curia(tmp_path, **kwargs):
    from transformers import Dinov2Config

    from glovita.models.img_encoder.curia import CuriaEncoder

    path = tmp_path / "curia"
    if not path.exists():  # one set of weights for all encoders of a test
        _save_hf(tmp_path, "curia", Dinov2Config(num_channels=1, **_HF_SMALL))
    return CuriaEncoder(type=str(path), pretrained=True, **kwargs).eval()


def test_curia_zscore_and_channel_handling(tmp_path):
    from glovita.models.img_encoder.curia import preprocess_curia_slices

    plain = _curia(tmp_path)
    zscored = _curia(tmp_path, normalize="zscore")
    slices = torch.randn(2, 32, 32) * 300 + 40
    expected = plain.forward_features(preprocess_curia_slices(slices, size=32, clip_below_air=False))
    assert torch.allclose(zscored.forward_features(slices.unsqueeze(1)), expected, atol=1e-5)
    # RGB input: channels averaged (input_channels unset) == pretrained embedding spread over 3 channels
    rgb = torch.randn(2, 3, 32, 32)
    adapted = _curia(tmp_path, input_channels=3)
    assert torch.allclose(plain.forward_features(rgb), adapted.forward_features(rgb), atol=1e-5)
    # the mask token is not trainable (only used for masked-image modelling) and old checkpoints load
    assert _trainable_without_grad(plain, plain.forward_features(rgb).sum()) == []
    state = plain.model.state_dict()
    state["embeddings.mask_token"] = torch.zeros(1, 32)
    plain.model.load_state_dict(state, strict=True)


# --- 2, 3, 9: torchvision -----------------------------------------------------------------------


@pytest.mark.parametrize("name,dim", [("convnext_tiny", 768), ("mobilenet_v3_small", 1024), ("squeezenet1_1", 512), ("efficientnet_b0", 1280)])
def test_torchvision_keeps_classifier_parts(name, dim):
    from glovita.models.img_encoder.torchvision import TorchvisionEncoder

    encoder = TorchvisionEncoder(name, pretrained=False, input_channels=3).eval()
    features = encoder.forward_features(torch.randn(2, 3, 64, 64))
    assert encoder.output_dim == dim and features.shape == (2, dim)
    if name == "convnext_tiny":  # LayerNorm2d + Flatten of the classifier are kept
        assert len(encoder.model.classifier) == 3 and isinstance(encoder.model.classifier[2], nn.Identity)


def test_torchvision_dropout_options():
    from glovita.models.img_encoder.torchvision import TorchvisionEncoder

    with pytest.raises(ValueError, match="dropout"):
        TorchvisionEncoder("resnet18", pretrained=False, input_channels=3, dropout=0.1)
    with pytest.raises(ValueError, match="stochastic_depth_prob"):
        TorchvisionEncoder("resnet18", pretrained=False, input_channels=3, stochastic_depth_prob=0.1)
    encoder = TorchvisionEncoder("efficientnet_b0", pretrained=False, input_channels=3, dropout=0.4)
    assert encoder.model.classifier[0].p == 0.4  # the classifier dropout is kept, so it applies


def test_input_conv_adaptation_keeps_response():
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 8, 3, padding=1)
    gray = torch.randn(1, 1, 8, 8)
    reference = conv(gray.expand(-1, 3, -1, -1))
    for channels in (1, 3, 6, 9):  # exact for one channel and multiples of the pretrained channels
        new = adapted_conv(conv, channels)
        assert new.weight.shape[1] == channels
        assert torch.allclose(new(gray.expand(-1, channels, -1, -1)), reference, atol=1e-5)
    weight = torch.randn(4, 3, 3, 3, 3)
    assert torch.allclose(adapt_input_conv_weight(weight, 1), weight.sum(1, keepdim=True))
    assert torch.allclose(adapt_input_conv_weight(weight, 6), torch.cat([weight, weight], 1) / 2)
    assert torch.allclose(adapt_input_conv_weight(weight, 2), weight[:, :2] * 1.5)  # timm: drop and rescale


# --- 5, 6, 7, 18: timm and feature aggregation --------------------------------------------------


def test_timm_swin_and_convnext_use_pretrained_head():
    from glovita.models.img_encoder.timm import TimmEncoder

    swin = TimmEncoder("swin_tiny_patch4_window7_224", False, 3, {"depths": (1, 1, 1, 1), "embed_dim": 32, "num_heads": (1, 1, 1, 1)}).eval()
    x = torch.randn(2, 3, 224, 224)
    features = swin.forward_features(x)
    nhwc = swin.model.forward_features(x)
    assert not swin.features_are_tokens and features.shape == (2, swin.output_dim)
    assert torch.allclose(features, nhwc.mean(dim=(1, 2)), atol=1e-5)  # pooled over H, W of the NHWC map

    convnext = TimmEncoder("convnext_atto", False, 3).train()
    features = convnext.forward_features(torch.randn(2, 3, 64, 64))
    assert features.shape == (2, convnext.output_dim)
    assert _trainable_without_grad(convnext, features.sum()) == []  # head.norm is used


@pytest.mark.parametrize(
    "name,kwargs,prefix",
    [
        ("vit_tiny_patch16_224", {"depth": 1, "img_size": 32}, 1),
        ("deit_tiny_distilled_patch16_224", {"depth": 1, "img_size": 32}, 2),
        ("vit_small_patch14_reg4_dinov2", {"depth": 1, "img_size": 28}, 5),
    ],
)
def test_timm_prefix_tokens(name, kwargs, prefix):
    from glovita.models.img_encoder.timm import TimmEncoder

    encoder = TimmEncoder(name, False, 3, kwargs)
    assert encoder.features_are_tokens and encoder.num_prefix_tokens == prefix
    size = kwargs["img_size"]
    tokens = encoder.forward_features(torch.randn(2, 3, size, size))
    assert _trainable_without_grad(encoder, tokens.sum()) == []


def test_timm_joint_needs_tokens_and_cls_needs_class_token():
    with pytest.raises(ValueError, match="joint"):
        build_model(ModelConfig(encoder=TimmEncoderConfig(type="resnet10t", pretrained=False), feature_aggregation_method="joint"), 3)
    with pytest.raises(ValueError, match="class token"):
        build_model(ModelConfig(encoder=TimmEncoderConfig(type="vit_tiny_patch16_224", pretrained=False,
                                                          model_kwargs={"depth": 1, "img_size": 32, "class_token": False, "global_pool": "avg", "fc_norm": False}),
                                feature_aggregation_method="cls_token"), 3)
    model = build_model(ModelConfig(encoder=TimmEncoderConfig(type="deit_tiny_distilled_patch16_224", pretrained=False,
                                                              model_kwargs={"depth": 1, "img_size": 32}),
                                    feature_aggregation_method="joint"), 3).eval()
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 3)


def test_aggregation_skips_prefix_tokens():
    x = torch.arange(2 * 6 * 1, dtype=torch.float32).view(2, 6, 1)  # 3 prefix tokens, 3 patches
    assert torch.equal(aggregate_features(x, "cls_token", 3), x[:, 0])
    assert torch.equal(aggregate_features(x, "avg", 3), x[:, 3:].mean(1))
    assert torch.equal(aggregate_features(x, "sum", 3), x[:, 3:].sum(1))
    assert torch.equal(aggregate_features(x, "mean_all", 3), torch.cat([x[:, :1], x[:, 3:]], 1).mean(1))
    assert torch.equal(aggregate_features(x, "joint", 3), torch.cat([x[:, 0], x[:, 3:].mean(1)], 1))
    assert torch.equal(aggregate_features(x, "avg", 0), x.mean(1))
    with pytest.raises(ValueError):
        aggregate_features(x, "cls_token", 0)
    assert aggregated_feature_dim(8, "joint", True, 1) == 16
    with pytest.raises(ValueError):
        aggregated_feature_dim(8, "joint", False, 0)


def test_unused_parameters_become_buffers_and_old_checkpoints_load():
    module = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    state = module.state_dict()
    parameters_to_buffers(module, ["1.weight", "1.bias"])
    assert [n for n, _ in module.named_parameters()] == ["0.weight", "0.bias"]
    module.load_state_dict(state, strict=True)
    assert module(torch.randn(1, 2)).shape == (1, 2)


# --- 4, 13, 18: video ---------------------------------------------------------------------------


def test_video_head_strip_removes_softmax_and_conv_classifier():
    from glovita.models.video_encoder.common import strip_last_linear

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(6, 4)
            self.activation = nn.Softmax(dim=-1)

    model = nn.Module()
    model.head = Head()
    assert strip_last_linear(model) == 6 and model.head.activation is None
    s3d_like = nn.Module()
    s3d_like.classifier = nn.Sequential(nn.Dropout(0.2), nn.Conv3d(10, 5, 1))
    assert strip_last_linear(s3d_like) == 10 and isinstance(s3d_like.classifier[1], nn.Identity)


def test_x3d_features_are_not_probabilities():
    pytest.importorskip("pytorchvideo")
    from glovita.models.video_encoder.pytorchvideo import PytorchvideoEncoder

    encoder = PytorchvideoEncoder("x3d_xs", pretrained=False, input_channels=3).eval()
    with torch.no_grad():
        features = encoder.forward_features(torch.randn(2, 3, 4, 160, 160))
    assert features.shape == (2, encoder.output_dim)
    assert not torch.allclose(features.sum(1), torch.ones(2))


@pytest.mark.parametrize("frames", [1, 2, 3, 16])
def test_framewise_decoder_any_clip_length(frames):
    config = ModelConfig(
        encoder=TorchvisionVideoEncoderConfig(type="mc3_18", pretrained=False, return_intermediates=True),
        head=FramewiseDecoder1DHeadConfig(num_clip_frames=frames),
    )
    model = build_model(config, 4).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, frames, 32, 32)).shape == (2, 4, frames)


def test_framewise_decoder_channels_from_encoder_and_clear_errors():
    from glovita.models.heads.video.framewise_decoder_1d import FramewiseDecoder1D

    head = FramewiseDecoder1D(num_classes=2, num_clip_frames=5, in_channels=(8, 16, 24, 32)).eval()
    stages = {k: torch.randn(2, c, t, 4, 4) for k, c, t in zip(("stem", "layer2", "layer3", "layer4"), (8, 16, 24, 32), (5, 3, 2, 1))}
    assert head(stages).shape == (2, 2, 5)
    with pytest.raises(KeyError, match="layer4"):
        head({k: v for k, v in stages.items() if k != "layer4"})
    with pytest.raises(ValueError, match="return_intermediates"):
        build_model(ModelConfig(encoder=TorchvisionVideoEncoderConfig(type="mc3_18", pretrained=False),
                                head=FramewiseDecoder1DHeadConfig()), 2)
    with pytest.raises(ValueError, match="not present"):
        build_model(ModelConfig(encoder=TorchvisionVideoEncoderConfig(type="mc3_18", pretrained=False, return_intermediates=True,
                                                                     intermediate_names=["blocks.0"]),
                                head=FramewiseDecoder1DHeadConfig()), 2)


# --- 10, 11, 12: CLAM ---------------------------------------------------------------------------


def _clam_head(variant="mb", n_classes=3, **kwargs):
    torch.manual_seed(0)
    config = ClamHeadConfig(variant=variant, size_arg="tiny", instance_eval=True, k_sample=2, **kwargs)
    return build_head(config, 16, n_classes)


@pytest.mark.parametrize("variant", ["sb", "mb"])
def test_clam_multilabel_instance_loss(variant):
    head = _clam_head(variant).train()
    x = torch.randn(2, 6, 16)
    head(x, label=torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))
    multilabel = head.get_aux_loss()
    assert multilabel is not None and torch.isfinite(multilabel)
    # one-hot float targets give the same loss as class indices
    head(x, label=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    one_hot = head.last_aux["instance_loss"]
    head(x, label=torch.tensor([0, 1]))
    assert torch.allclose(one_hot, head.last_aux["instance_loss"])
    # single unbatched bag with a multi-hot target, and with a mask
    head({"features": torch.randn(5, 16), "mask": torch.ones(5, dtype=torch.bool)}, label=torch.tensor([1.0, 1.0, 0.0]))
    assert torch.isfinite(head.get_aux_loss())


def test_clam_attention_dropout_only_on_pooling():
    head = _clam_head("sb", 2, attn_drop=0.5).train()
    x = torch.randn(1, 40, 16)
    torch.manual_seed(1)
    logits_train = head(x, attention_only=True)
    head.eval()
    logits_eval = head(x, attention_only=True)
    # dropout does not change the returned attention logits (no -inf for dropped instances)
    assert torch.allclose(logits_train, logits_eval)
    head.train()
    torch.manual_seed(1)
    _, attention = head.forward_with_attn(x)
    assert torch.allclose(attention, logits_eval)


def test_clam_topk_branch_only_in_training_and_stochastic():
    head = _clam_head("mb", 3, stochastic_topk=True)
    x = torch.randn(2, 8, 16)
    head.eval()
    head(x, label=torch.tensor([0, 2]))
    assert "topk_consistency_loss" not in head.last_aux
    first = head.get_aux_loss()
    head(x, label=torch.tensor([0, 2]))
    assert torch.equal(first, head.get_aux_loss())  # deterministic validation loss
    head.train()
    head(x, label=torch.tensor([0, 2]))
    assert "topk_consistency_loss" in head.last_aux

    from glovita.models.heads.mil import clam

    seen = {}
    original = clam.sparse_topk_attention

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    clam.sparse_topk_attention = spy
    try:
        head(x, label=torch.tensor([0, 2]))
    finally:
        clam.sparse_topk_attention = original
    assert seen["stochastic"] is True


# --- 14, 15, 16, 18: 3D encoders and heads ------------------------------------------------------


def test_primus_patch_drop_rejected():
    with pytest.raises(ValueError, match="patch_drop_rate"):
        build_model(ModelConfig(encoder=PrimusEncoderConfig(input_channels=1, input_shape=(16, 16, 16), patch_drop_rate=0.3)), 2)


def test_regression_out_dim_from_data():
    head = build_head(RegressionHeadConfig(), 8, 3)
    assert head(torch.randn(2, 8)).shape == (2, 3)
    with pytest.raises(ValueError, match="out_dim"):
        build_head(RegressionHeadConfig(out_dim=2), 8, 3)


def test_residual_encoder_per_axis_kernels():
    config = ResidualEncoderConfig(
        input_channels=1, spatial_dim=3, features_per_stage=[4, 8], kernel_sizes=[[1, 3, 3], 3],
        strides=[1, [1, 2, 2]], n_blocks_per_stage=[1, 1],
    )
    model = build_model(ModelConfig(encoder=config), 2).eval()
    assert model(torch.randn(1, 1, 4, 16, 16)).shape == (1, 2)
    with pytest.raises(ValueError, match="Per-axis"):
        build_model(ModelConfig(encoder=config.model_copy(update={"kernel_sizes": [[1, 3], 3]})), 2)


def test_dinov3_hub_name():
    from glovita.models.img_encoder.dinov3 import dinov3_hub_name

    assert dinov3_hub_name("dinov3_convnext_tiny") == "dinov3_convnext_tiny"
    assert dinov3_hub_name("dinov3_vitb16_pretrain_lvd1689m") == "dinov3_vitb16"
    assert dinov3_hub_name("dinov3_vitb16") == "dinov3_vitb16"


def test_nnfoundation_loads_register_tokens(tmp_path):
    from dynamic_network_architectures.architectures.primus import Primus

    from glovita.models.img_encoder.nnfoundation import nnFoundationEncoder

    torch.manual_seed(0)
    kwargs = dict(embed_dim=48, patch_embed_size=(8, 8, 8), eva_depth=1, eva_numheads=2, input_shape=(16, 16, 16),
                  num_register_tokens=2, init_values=0.1, scale_attn_inner=True)
    net = Primus(input_channels=1, num_classes=1, **kwargs)
    nn.init.normal_(net.register_tokens)
    renamed = {("encoder_" + k if k in ("embed_dim", "eva_depth", "eva_numheads") else k): v for k, v in kwargs.items()}
    plan = {
        "architecture_plans": {"arch_class_name": "dynamic_network_architectures.architectures.primus.Primus",
                               "arch_kwargs": renamed, "arch_kwargs_requiring_import": []},
        "pretrain_plan": {"configurations": {"x": {"patch_size": [16, 16, 16]}}},
        "recommended_downstream_patchsize": [16, 16, 16],
        "key_to_stem": "down_projection", "key_to_encoder": "eva", "key_to_lpe": "eva.pos_embed",
        "keys_to_in_proj": ["down_projection.proj"], "pretrain_num_input_channels": 1,
    }
    path = tmp_path / "ck.pth"
    torch.save({"nnssl_adaptation_plan": plan, "network_weights": net.state_dict()}, path)
    encoder = nnFoundationEncoder(path, True, 1, None)
    assert torch.equal(encoder.model.register_tokens, net.register_tokens)
