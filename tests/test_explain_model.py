"""Tests of glovita_explain for end-to-end models: conservative LRP rules, token split, blocks, faithfulness, CLI."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch
from torch import nn

from glovita.explain.model_run import block_faithfulness, block_sums, mask_on_input, spread_blocks, token_split
from glovita.explain.relevance import target_vector
from glovita.explain.rules import conservative_lrp, efficient_attention, input_relevance, integrated_gradients


def _zero_constants(model: nn.Module) -> nn.Module:
    """Zero every bias and position embedding: then the rules make the network homogeneous and LRP conserves exactly."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or "pos_embed" in name or "_bias" in name:
                p.zero_()
    return model


def _vit():
    from timm.models.vision_transformer import VisionTransformer

    torch.manual_seed(0)
    return VisionTransformer(img_size=16, patch_size=4, in_chans=1, embed_dim=12, depth=2, num_heads=2, num_classes=3,
                             class_token=False, global_pool="avg").eval()  # head size 6: exercises the padding


def _eva():
    from timm.models.eva import Eva

    torch.manual_seed(0)
    return Eva(img_size=16, patch_size=4, in_chans=1, embed_dim=24, depth=2, num_heads=2, num_classes=3, class_token=False,
               global_pool="avg", swiglu_mlp=True, use_rot_pos_emb=True, use_abs_pos_emb=True).eval()


def _cnn():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1), nn.InstanceNorm2d(4, affine=True), nn.LeakyReLU(), nn.Conv2d(4, 6, 3, padding=1),
        nn.GroupNorm(2, 6), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(6, 3),
    ).eval()


@pytest.mark.parametrize("build", [_vit, _eva, _cnn])
def test_rules_keep_the_forward_pass(build):
    model = build()
    x = torch.randn(2, 1, 16, 16)
    with torch.no_grad():
        reference = model(x)
        with conservative_lrp(model):
            patched = model(x)
        restored = model(x)
    assert torch.allclose(patched, reference, atol=1e-5)
    assert torch.allclose(restored, reference)


@pytest.mark.parametrize("build", [_vit, _eva, _cnn])
def test_lrp_conserves_without_constants(build):
    model = _zero_constants(build())
    x = torch.randn(1, 1, 16, 16)
    target = target_vector(3, 1, "rest")
    relevance, logits = input_relevance(model, x, target, grad_checkpointing=True)
    score = float((logits * target).sum())
    assert relevance.shape == (1, 16, 16)
    assert abs(float(relevance.sum()) - score) < 1e-4 * max(1.0, abs(score))
    assert all(p.requires_grad for p in model.parameters())  # parameters unfrozen again


def test_padded_attention_keeps_the_forward_pass():
    model = _vit()  # head size 6 is padded to 8
    x = torch.randn(2, 1, 16, 16)
    with torch.no_grad():
        reference = model(x)
        with efficient_attention():
            padded = model(x)
    assert torch.allclose(padded, reference, atol=1e-6)


def test_checkpointing_does_not_change_the_relevance():
    model = _eva()
    x = torch.randn(1, 1, 16, 16)
    target = target_vector(3, 2, "rest")
    a, _ = input_relevance(model, x, target, grad_checkpointing=True)
    b, _ = input_relevance(model, x, target, grad_checkpointing=False)
    assert torch.allclose(a, b, atol=1e-6)


def test_integrated_gradients_are_complete():
    torch.manual_seed(0)  # no normalisation layer: those are undefined at the all-zero baseline
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3)).eval()
    x = torch.randn(1, 1, 16, 16)
    target = target_vector(3, 0, "rest")
    ig = integrated_gradients(model, x, target, steps=64)
    with torch.no_grad():
        delta = float(((model(x) - model(torch.zeros_like(x))) * target).sum())
    assert abs(float(ig.sum()) - delta) < 0.05 * max(1.0, abs(delta))


def test_blocks_and_mask_alignment():
    values = np.arange(5 * 6, dtype=np.float32).reshape(5, 6)
    sums = block_sums(values, 4)
    assert sums.shape == (2, 2) and np.isclose(sums.sum(), values.sum()) and sums[0, 0] == values[:4, :4].sum()
    dense = spread_blocks(np.array([[4.0, 8.0]]), (2, 2), (2, 4))
    assert np.allclose(dense, [[1, 1, 2, 2], [1, 1, 2, 2]])

    image = np.random.default_rng(0).normal(size=(6, 8, 8)).astype(np.float32)
    mask = (image > 1).astype(np.uint8)
    assert np.array_equal(mask_on_input(mask, image, image), mask)  # identity transform
    cropped = image[1:5, 2:6, 2:6]
    assert np.array_equal(mask_on_input(mask, image, cropped), mask[1:5, 2:6, 2:6])  # centre crop
    assert np.array_equal(mask_on_input(mask, image, 2.0 * cropped + 1.0), mask[1:5, 2:6, 2:6])  # normalised intensities
    other = np.random.default_rng(1).normal(size=cropped.shape).astype(np.float32)
    assert mask_on_input(mask, image, other) is None  # not a crop of this image: no mask
    coarse = mask[::2, ::2, ::2]  # a mask on a coarser grid is resampled to the image grid
    assert mask_on_input(coarse, image, image).shape == image.shape


class _TokenEncoder(nn.Module):
    """Stand-in encoder: 4^3-voxel tokens, the feature is their mean."""

    output_dim = 8

    def __init__(self):
        super().__init__()
        self.model = nn.Conv3d(1, 8, 4, stride=4)

    def forward_token_grid(self, x):
        return torch.tanh(self.model(x))

    def forward_features(self, x):
        return self.forward_token_grid(x).flatten(2).mean(dim=2)


def _composed(encoder):
    from glovita.models.factory import ComposedModel
    from glovita.models.heads.classification import ClassificationHead

    torch.manual_seed(1)
    return ComposedModel(encoder, ClassificationHead(encoder.output_dim, 2), "mean_all").eval()


def test_token_split_is_exact():
    model = _composed(_TokenEncoder())
    x = torch.randn(1, 1, 8, 8, 8)
    target = target_vector(2, 1, "rest")
    with torch.no_grad():
        logits = model(x)[0]
    split = token_split(model, x, target, logits, None)
    assert split["grid"].shape == (2, 2, 2) and split["token_size"] == (4, 4, 4)
    assert split["conservation_error"] < 1e-5


class _CubeModel(nn.Module):
    """The class-1 logit is the mean intensity inside one cube: the evidence is planted."""

    def forward(self, x):
        evidence = x[:, 0, 4:8, 4:8, 4:8].mean(dim=(1, 2, 3))
        return torch.stack([-evidence, evidence], dim=1)


def test_faithfulness_prefers_the_planted_evidence():
    model = _CubeModel()
    x = torch.randn(1, 1, 16, 16, 16) * 0.1
    x[0, 0, 4:8, 4:8, 4:8] += 2.0
    target = target_vector(2, 1, "rest")
    relevance, logits = input_relevance(model, x, target)
    blocks = block_sums(relevance[0].numpy(), 4)
    assert np.unravel_index(np.argmax(blocks), blocks.shape) == (1, 1, 1)
    score = float((logits * target).sum())
    results = block_faithfulness(model, x, target, {"lrp": blocks}, 4, steps=8, seed=0, sign=1.0, autocast_dtype=None,
                                 batch_size=4, base_score=score)
    assert results["lrp"]["srg"] > results["random"]["srg"] + 0.5


# ---------------------------------------------------------------------------
# end to end: a tiny generic 3D dataset and a small CNN run


def _write_3d_dataset(root, case_ids):
    from glovita.datasets.blosc2io import Blosc2IO

    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rng = np.random.default_rng(0)
    labels = {}
    for i, case in enumerate(case_ids):
        volume = rng.normal(size=(16, 16, 16)).astype(np.float32)
        mask = np.zeros((16, 16, 16), dtype=np.uint8)
        mask[2:14, 2:14, 2:14] = 2
        if i % 2:
            volume[6:10, 6:10, 6:10] += 3.0
            mask[6:10, 6:10, 6:10] = 1
        Blosc2IO.save(volume[None], str(root / "images" / f"{case}.b2nd"))
        Blosc2IO.save(mask[None], str(root / "masks" / f"{case}.b2nd"))
        labels[case] = i % 2
    (root / "labels.json").write_text(json.dumps(labels))
    (root / "splits.json").write_text(json.dumps([{"train": case_ids, "val": case_ids}]))
    (root / "dataset.json").write_text(json.dumps({"num_classes": 2, "subtask": "multiclass"}))


def _write_cnn_run(run_dir, data_root):
    from glovita.configs.data import Generic3dDatasetConfig
    from glovita.configs.model import ModelConfig, ResidualEncoderConfig
    from glovita.configs.root import RootConfig
    from glovita.models.factory import build_model

    data = Generic3dDatasetConfig(data_root_dir=data_root, fold="0")
    data.augmentation.patch_size = (16, 16, 16)
    config = RootConfig(
        data=data,
        model=ModelConfig(
            encoder=ResidualEncoderConfig(input_channels=1, features_per_stage=[4, 8], kernel_sizes=[3, 3], strides=[1, 2], n_blocks_per_stage=[1, 1])
        ),
    )
    config.training.epochs = 1
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json())
    torch.manual_seed(0)
    model = build_model(config.model, output_dim=2)
    torch.save({"model": model.state_dict(), "epoch": 0}, run_dir / "checkpoints" / "last.pt")


def test_explain_end_to_end_run(tmp_path):
    from glovita.cli.explain import ExplainConfig, main

    case_ids = [f"case{i}" for i in range(4)]
    _write_3d_dataset(tmp_path / "data", case_ids)
    _write_cnn_run(tmp_path / "runs" / "0", tmp_path / "data")
    main(ExplainConfig(
        exp_dir=tmp_path / "runs", output_dir=tmp_path / "out", device="cpu", methods=["lrp", "tokens", "ig", "occlusion"],
        target_labels=[1], context_labels=[2], num_figures=2, comparison_cases=1, ig_steps=4, occlusion_size=8, faithfulness=True, faithfulness_steps=4, faithfulness_block=4,
    ))
    out = tmp_path / "out" / "0"
    with (out / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == case_ids
    assert all(float(r["lrp_logit_deviation"]) < 1e-4 for r in rows)
    assert all(r["lrp_srg"] != "" and r["random_srg"] != "" for r in rows)
    assert rows[0]["ig_srg"] != "" and rows[1].get("ig_srg", "") == ""  # comparison methods only for the first case
    assert all(r["lrp_target_chance"] != "" for r in rows if r["label"] == "1")
    assert all(r["lrp_context_voxel_share"] != "" for r in rows)
    figures = sorted(p.stem for p in (out / "figures").glob("*.png"))
    assert len(figures) == 2
    with np.load(out / "relevance" / f"{figures[0]}.npz") as saved:
        assert saved["voxels_lrp"].shape == (16, 16, 16) and saved["blocks_lrp"].shape == (4, 4, 4)
    assert json.loads((tmp_path / "out" / "summary.json").read_text())


def test_patch_size_detection():
    from glovita.explain.model_run import patch_size

    assert patch_size(_vit()) == (4, 4)  # timm patch embedding: stride == kernel
    assert patch_size(_cnn()) is None  # first convolution is a 3x3, stride 1


def test_faithfulness_is_opt_in(tmp_path):
    from glovita.cli.explain import ExplainConfig, main

    _write_3d_dataset(tmp_path / "data", ["a", "b"])
    _write_cnn_run(tmp_path / "run", tmp_path / "data")
    main(ExplainConfig(exp_dir=tmp_path / "run", output_dir=tmp_path / "out", device="cpu", num_figures=1, target_labels=[1]))
    with (tmp_path / "out" / "run" / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and "lrp_srg" not in rows[0] and rows[0]["lrp_input_fraction"] != ""
    assert len(list((tmp_path / "out" / "run" / "figures").glob("*.png"))) == 1


# ---------------------------------------------------------------------------
# Hugging Face DINOv2 (Curia) and MIL input relevance of slice bags


def _dinov2(swiglu: bool, zero_constants: bool = False):
    from transformers import Dinov2Config, Dinov2Model

    torch.manual_seed(0)
    config = Dinov2Config(hidden_size=24, num_hidden_layers=2, num_attention_heads=2, mlp_ratio=2, image_size=16, patch_size=4,
                          num_channels=1, use_swiglu_ffn=swiglu, attn_implementation="sdpa")
    model = Dinov2Model(config).eval()
    if zero_constants:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("bias") or "position_embeddings" in name or "cls_token" in name or "mask_token" in name:
                    p.zero_()
    return model


class _ClsReadout(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        torch.manual_seed(2)
        self.weight = nn.Parameter(torch.randn(3, model.config.hidden_size))

    def forward(self, x):
        return self.model(pixel_values=x).last_hidden_state[:, 0] @ self.weight.T


@pytest.mark.parametrize("swiglu", [True, False])
def test_rules_cover_hugging_face_dinov2(swiglu):
    model = _ClsReadout(_dinov2(swiglu)).eval()
    x = torch.randn(2, 1, 16, 16)
    with torch.no_grad():
        reference = model(x)
        with conservative_lrp(model):
            patched = model(x)
    assert torch.allclose(patched, reference, atol=1e-5)

    model = _ClsReadout(_dinov2(swiglu, zero_constants=True)).eval()
    target = target_vector(3, 1, "rest")
    relevance, logits = input_relevance(model, x[:1], target)
    score = float((logits * target).sum())
    assert abs(float(relevance.sum()) - score) < 1e-4 * max(1.0, abs(score))


def test_slice_orientation_matches_the_extraction():
    from glovita.cli.extract_slice_bags import to_slice_stack
    from glovita.explain.instance_input import from_slice, to_slice

    volume = np.random.default_rng(0).normal(size=(5, 6, 7)).astype(np.float32)
    for plane, axis in (("axial", 0), ("coronal", 1), ("sagittal", 2)):
        stack = to_slice_stack(torch.from_numpy(volume), plane).numpy()
        for k in (0, 2):
            assert np.array_equal(to_slice(volume, k, plane), stack[k])
            assert np.array_equal(from_slice(stack[k], plane), np.take(volume, k, axis=axis))


class _TinyCuria(nn.Module):
    """Stands in for CuriaEncoder: forward_features returns the tokens (CLS first)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward_features(self, x):
        return self.model(pixel_values=x).last_hidden_state


def test_slice_input_relevance_conserves_the_instance_relevance():
    from glovita.explain.instance_input import SliceInputs, case_input_relevance
    from glovita.models.heads.mil.bag_pool import BagPoolHead

    encoder = _TinyCuria(_dinov2(swiglu=True, zero_constants=True)).eval()
    inputs = SliceInputs(encoder, "coronal", image_size=16, clip_below_air=True, feature_keys=["cls", "patch_mean"], hu_params={"c": (40.0, 100.0)})
    volume = np.random.default_rng(1).normal(size=(12, 5, 12)).astype(np.float32)  # z-scores; HU = 100 x + 40 > -1000
    coords = np.array([0, 2, 4])
    inputs.prepare_case("c", volume[None])
    with torch.no_grad():
        stored = inputs.features(torch.from_numpy(np.stack([inputs.raw(None, c) for c in coords])))
    torch.manual_seed(3)
    head = BagPoolHead(input_dim=stored.shape[1], num_classes=2, pooling="mean").eval()
    target = target_vector(2, 1, "rest")
    explained = head.explain_instances(stored, target)
    result = case_input_relevance(head, inputs, "c", volume[None], np.zeros((3, 3), int), coords, explained["lrp_scale"], stored, None,
                                  np.arange(3), torch.device("cpu"), None, batch_size=2)
    assert np.allclose(result["assigned"], explained["lrp"].numpy(), atol=1e-4)  # bias-free encoder: exact
    assert result["cosines"].min() > 0.9999
    assert np.isclose(result["map"].sum(), explained["lrp"].sum(), atol=1e-3)
    assert np.allclose(result["map"][:, [1, 3], :], 0)  # only the explained coronal slices carry relevance
