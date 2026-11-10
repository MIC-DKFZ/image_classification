"""glovita_explain beyond the 3D CT runs it was developed on: other architectures, formats, tasks and bag layouts."""

from __future__ import annotations

import csv
import json

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from glovita.explain.relevance import target_vector
from glovita.explain.rules import conservative_lrp, input_relevance, rule_check

# ---------------------------------------------------------------------------
# LRP rules on common CNN building blocks


class _ConvNeXtLike(nn.Module):
    """Channels-first LayerNorm (ConvNeXt), squeeze-and-excitation gates, in-place SiLU / Hardswish and Mish."""

    def __init__(self):
        super().__init__()
        from torchvision.models.convnext import LayerNorm2d
        from torchvision.ops.misc import SqueezeExcitation

        torch.manual_seed(0)
        self.stem = nn.Conv2d(3, 8, 4, stride=4)
        self.norm = LayerNorm2d(8)
        self.conv = nn.Conv2d(8, 8, 3, padding=1)
        self.act = nn.SiLU(inplace=True)
        self.se = SqueezeExcitation(8, 4)
        self.hswish = nn.Hardswish(inplace=True)
        self.mish = nn.Mish()
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        x = self.norm(self.stem(x))
        x = self.mish(self.hswish(self.se(self.act(self.conv(x)))))
        return self.head(x.mean(dim=(2, 3)))


def _timm(name):
    import timm

    torch.manual_seed(0)
    return timm.create_model(name, num_classes=3, pretrained=False).eval()


@pytest.mark.parametrize("build", [_ConvNeXtLike, lambda: _timm("convnext_atto"), lambda: _timm("mobilenetv3_small_050")],
                         ids=["convnext_like", "timm_convnext", "timm_mobilenetv3"])
def test_rules_cover_convnext_and_squeeze_excitation(build):
    model = build().eval()
    x = torch.randn(1, 3, 32, 32)
    target = target_vector(3, 1, "rest")
    with torch.no_grad():
        reference = model(x)
    report: dict = {}
    _, logits = input_relevance(model, x, target, report=report)
    assert torch.allclose(logits, reference[0], atol=1e-4)  # forward unchanged
    assert not report.get("fallback") and not report.get("unhandled")
    check = rule_check(model, x, target)
    assert abs(check["ratio"] - 1) < 1e-3, check  # conservative once the constants are zeroed
    with torch.no_grad():
        assert torch.allclose(model(x), reference)  # restored


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList([nn.Linear(4, 6), nn.LayerNorm(6), nn.GELU(), nn.Linear(6, 2)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_patched_modules_inside_checkpointed_block_lists_are_restored():
    model = _Mlp().eval()
    x = torch.randn(1, 4)
    with torch.no_grad():
        reference = model(x)
    input_relevance(model, x, torch.tensor([1.0, -1.0]), grad_checkpointing=True)
    with torch.no_grad():
        assert torch.allclose(model(x), reference)
    assert not any("_glovita" in k for m in model.modules() for k in m.__dict__)


class _OddNorm(nn.LayerNorm):
    """A LayerNorm subclass that normalises the first axis instead (no rule fits it)."""

    def forward(self, x):
        return super().forward(x.transpose(0, -1)).transpose(0, -1)


def test_a_rule_that_does_not_fit_falls_back_to_the_module():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), _OddNorm(3), nn.Linear(4, 2)).eval()
    x = torch.randn(3, 4)
    with torch.no_grad():
        reference = model(x)
    report: dict = {}
    with torch.no_grad(), conservative_lrp(model, report=report):
        patched = model(x)
    assert torch.allclose(patched, reference) and report["fallback"] == {"_OddNorm"}


class _EagerAttention(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return (q @ k.transpose(-1, -2)).softmax(dim=-1) @ v


class _Square(nn.Module):
    def forward(self, x):
        return x * x


def test_reports_attention_without_sdpa_and_modules_without_rules():
    from glovita.explain.rules import rule_warnings

    torch.manual_seed(0)
    model = nn.Sequential(_EagerAttention(), _Square(), nn.Linear(8, 2)).eval()
    report: dict = {}
    input_relevance(model, torch.randn(1, 5, 8), torch.tensor([1.0, -1.0]), report=report)
    warnings = " | ".join(rule_warnings(report))
    assert "_EagerAttention" in warnings and "AH-rule is not applied" in warnings
    assert "_Square" in warnings

    class _Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc, self.extra = nn.Linear(8, 2), _Square()  # extra is held but never called: not reported

        def forward(self, x):
            return self.fc(x)

    unused = _Holder().eval()
    report = {}
    input_relevance(unused, torch.randn(1, 8), torch.tensor([1.0, -1.0]), report=report)
    assert not report["unhandled"]


# ---------------------------------------------------------------------------
# readers, geometry and blocks


def test_readers_png_nifti_and_pyramidal_tiff(tmp_path):
    import nibabel
    import tifffile
    from PIL import Image

    from glovita.explain.readers import ImageReader, NiftiReader, SlideReader, build_reader

    (tmp_path / "png" / "sub").mkdir(parents=True)
    rgb = np.random.default_rng(0).integers(0, 255, size=(20, 30, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(tmp_path / "png" / "sub" / "a.png")
    palette = Image.fromarray((np.arange(600).reshape(20, 30) % 3).astype(np.uint8), mode="P")
    palette.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0] + [0] * 759)
    palette.save(tmp_path / "png" / "m.png")
    reader = build_reader(tmp_path / "png")
    assert isinstance(reader, ImageReader) and reader.shape("sub/a") == (20, 30)
    assert np.array_equal(reader.read("sub/a"), rgb[..., 0]) and reader.read_channels("sub/a").shape == (3, 20, 30)
    assert np.array_equal(reader.read("m"), np.arange(600).reshape(20, 30) % 3)  # palette indices = labels
    small, scale = reader.downsampled("sub/a", 150)
    assert small.shape == (10, 15) and scale == (0.5, 0.5)

    (tmp_path / "nii").mkdir()
    volume = np.random.default_rng(1).normal(size=(4, 5, 6)).astype(np.float32)  # (z, y, x)
    nibabel.save(nibabel.Nifti1Image(np.transpose(volume), np.eye(4)), str(tmp_path / "nii" / "v.nii.gz"))
    reader = build_reader(tmp_path / "nii")
    assert isinstance(reader, NiftiReader) and reader.shape("v") == (4, 5, 6) and np.allclose(reader.read("v"), volume)

    (tmp_path / "wsi").mkdir()
    level0 = np.random.default_rng(2).integers(0, 255, size=(256, 384, 3), dtype=np.uint8)
    with tifffile.TiffWriter(tmp_path / "wsi" / "s.tif") as tif:
        tif.write(level0, tile=(64, 64), subifds=2)
        tif.write(level0[::2, ::2], tile=(64, 64), subfiletype=1)
        tif.write(level0[::4, ::4], tile=(64, 64), subfiletype=1)
    reader = build_reader(tmp_path / "wsi")
    assert isinstance(reader, SlideReader) and reader.shape("s") == (256, 384)
    thumb, scale = reader.downsampled("s", 100 * 100, channels=True)
    assert thumb.shape == (3, 64, 96) and scale == (0.25, 0.25)  # the pyramid level that fits
    assert np.array_equal(thumb, np.moveaxis(level0[::4, ::4], -1, 0))


def test_geometry_coords_order_scaling_and_density():
    from glovita.explain.geometry import BagGeometry, InstanceBoxes

    geometry = BagGeometry.from_attrs({"instance_size": json.dumps([16, 32]), "image_axes": "yx", "coords_axes": "xy"})
    boxes = geometry.boxes(np.array([[64, 8], [0, 0]]))  # (x, y) as whole-slide tools store them
    assert np.array_equal(boxes.start, [[8, 64], [0, 0]]) and np.array_equal(boxes.size, [[16, 32], [16, 32]])
    scaled = boxes.scaled((0.25, 0.25))
    assert np.array_equal(scaled.start, [[2, 16], [0, 0]]) and np.array_equal(scaled.size, [[4, 8], [4, 8]])
    tiny = InstanceBoxes(np.array([[3, 3]]), np.array([[1, 1]])).scaled((0.1, 0.1))
    assert np.array_equal(tiny.size, [[1, 1]])  # never empty
    density = scaled.density(np.array([2.0, -1.0]), (8, 32))
    assert np.isclose(density.sum(), 1.0) and np.isclose(density[2, 16], 2.0 / 32)


def test_anisotropic_tokens_and_patch_embeddings():
    from glovita.explain.model_run import patch_size
    from glovita.explain.tokens import token_size

    assert token_size((20, 160, 160), (5, 5, 5)) == (4, 32, 32)
    assert token_size((10, 10), (4, 4)) == (3, 3)  # padded convolutions: ceil
    model = nn.Sequential(nn.Conv3d(1, 4, (2, 16, 16), stride=(2, 16, 16)))
    assert patch_size(model) == (2, 16, 16)


# ---------------------------------------------------------------------------
# end-to-end runs: a multilabel 3D run


def _write_multilabel_dataset(root, case_ids):
    from glovita.datasets.blosc2io import Blosc2IO

    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rng = np.random.default_rng(0)
    labels = {}
    for i, case in enumerate(case_ids):
        volume = rng.normal(size=(16, 16, 16)).astype(np.float32)
        mask = np.zeros((8, 8, 8), dtype=np.uint8)  # on a coarser grid than the image
        mask[3:5, 3:5, 3:5] = 1
        Blosc2IO.save(volume[None], str(root / "images" / f"{case}.b2nd"))
        Blosc2IO.save(mask[None], str(root / "masks" / f"{case}.b2nd"))
        labels[case] = [i % 2, 1, 0]
    (root / "labels.json").write_text(json.dumps(labels))
    (root / "splits.json").write_text(json.dumps([{"train": case_ids, "val": case_ids}]))
    (root / "dataset.json").write_text(json.dumps({"num_classes": 3, "subtask": "multilabel"}))


def _write_3d_run(run_dir, data_root):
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
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json())
    torch.manual_seed(0)
    model = build_model(config.model, output_dim=data.num_classes)
    torch.save({"model": model.state_dict(), "epoch": 0}, run_dir / "checkpoints" / "last.pt")


def test_explain_multilabel_run(tmp_path):
    from glovita.cli.explain import ExplainConfig, main

    case_ids = [f"case{i}" for i in range(3)]
    _write_multilabel_dataset(tmp_path / "data", case_ids)
    _write_3d_run(tmp_path / "runs" / "0", tmp_path / "data")
    main(ExplainConfig(exp_dir=tmp_path / "runs", output_dir=tmp_path / "out", device="cpu", target_class=0, target_labels=[1],
                       num_figures=1, faithfulness=True, faithfulness_steps=3))
    with (tmp_path / "out" / "0" / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["label"] for r in rows] == ["0", "1", "0"]  # label 0 of the multi-hot labels
    assert all(r["target_class"] == "0" and r["lrp_srg"] != "" for r in rows)
    assert all(r["lrp_target_chance"] != "" for r in rows)  # the coarse masks were resampled
    summary = json.loads((tmp_path / "out" / "0" / "summary.json").read_text())
    assert summary["checks"]["lrp_rules_conservative"] is True


# ---------------------------------------------------------------------------
# MIL: bag layouts, runs that are not MIL, failing runs, channels, adapters, whole-slide images


def _write_bags(path, layout, n_bags=4, dim=16, coords=None, attrs=None):
    rng = np.random.default_rng(0)
    sizes = [5, 7, 6, 4][:n_bags] if layout != "fixed" else [6] * n_bags
    features = [rng.normal(size=(n, dim)).astype(np.float32) for n in sizes]
    with h5py.File(path, "w") as f:
        if layout == "fixed":
            f["feats"] = np.stack(features)
        else:
            f["feats"] = np.concatenate(features)
            if layout == "ptr":
                f["bag_ptr"] = np.concatenate([[0], np.cumsum(sizes)])
            else:
                f["bag_lengths"] = np.array(sizes)
        f["labels"] = np.arange(n_bags) % 2
        f["case_ids"] = np.array([f"c{i}" for i in range(n_bags)], dtype=h5py.string_dtype())
        if coords is not None:
            f["coords"] = coords(sizes)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v
    return path


def _write_mil_run(run_dir, bags, head=None, feature_key="feats"):
    from glovita.configs.data import PrecomputedFeaturesConfig
    from glovita.configs.model import ClamHeadConfig, ModelConfig, PrecomputedEncoderConfig
    from glovita.configs.root import RootConfig
    from glovita.models.factory import build_model

    config = RootConfig(
        data=PrecomputedFeaturesConfig(data_root_dir=bags.parent, num_classes=2, train_features_file=bags, val_features_file=bags,
                                       dataset_kwargs={"feature_key": feature_key}),
        model=ModelConfig(encoder=PrecomputedEncoderConfig(feature_dim=16), head=head or ClamHeadConfig(variant="sb", size_arg="tiny")),
    )
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json())
    torch.manual_seed(0)
    model = build_model(config.model, output_dim=2)
    torch.save({"model": model.state_dict(), "epoch": 0}, run_dir / "checkpoints" / "last.pt")


@pytest.mark.parametrize("layout", ["ptr", "lengths", "fixed"])
def test_mil_bag_layouts_and_key_names(tmp_path, layout):
    from glovita.cli.explain import ExplainConfig, main

    bags = _write_bags(tmp_path / "bags.h5", layout)
    _write_mil_run(tmp_path / "run", bags)
    main(ExplainConfig(exp_dir=tmp_path / "run", output_dir=tmp_path / "out", methods=["lrp", "single"], faithfulness=True, faithfulness_steps=3))
    with (tmp_path / "out" / "run" / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == ["c0", "c1", "c2", "c3"]
    assert all(float(r["lrp_conservation_error"]) < 1e-4 and r["lrp_srg"] != "" for r in rows)


def test_non_mil_runs_are_skipped_and_failures_do_not_stop_other_runs(tmp_path):
    from glovita.cli.explain import ExplainConfig, main
    from glovita.configs.model import ClassificationHeadConfig

    instances = tmp_path / "instances.h5"
    with h5py.File(instances, "w") as f:
        f["feats"] = np.random.default_rng(0).normal(size=(10, 16)).astype(np.float32)
        f["labels"] = np.arange(10) % 2
    _write_mil_run(tmp_path / "runs" / "a_probe", instances, head=ClassificationHeadConfig())
    _write_mil_run(tmp_path / "runs" / "b_mil", _write_bags(tmp_path / "bags.h5", "ptr"))
    _write_mil_run(tmp_path / "runs" / "c_broken", tmp_path / "missing.h5")
    with pytest.raises(SystemExit) as exit_info:
        main(ExplainConfig(exp_dir=tmp_path / "runs", output_dir=tmp_path / "out", methods=["lrp"], num_figures=0))
    assert exit_info.value.code == 1
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    by_run = {k.split("/")[-1]: v for k, v in summary.items()}
    assert "skipped" in by_run["a_probe"] and "error" in by_run["c_broken"] and "all" in by_run["b_mil"]


class _TwoChannelEncoder(nn.Module):
    """Feature = mean of 4^3 tokens of a two-channel patch; the channels enter with different weights."""

    def __init__(self, dim=6):
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Conv3d(2, dim, 4, stride=4)
        self.act = nn.Tanh()

    def forward_token_grid(self, x):
        return self.act(self.proj(x))

    def forward_features(self, x):
        return self.forward_token_grid(x).flatten(2).mean(dim=2)


def test_patch_inputs_use_every_channel():
    from glovita.explain.instance_input import PatchInputs, adapter_rule_check, case_input_relevance
    from glovita.models.heads.mil.bag_pool import BagPoolHead

    encoder = _TwoChannelEncoder().eval()
    inputs = PatchInputs(encoder, (8, 8, 8))
    volume = np.random.default_rng(0).normal(size=(2, 12, 12, 12)).astype(np.float32)
    starts = np.array([[0, 0, 0], [4, 4, 4], [-2, 6, 0]])
    inputs.prepare_case("c", volume)
    with torch.no_grad():
        stored = encoder.forward_features(torch.from_numpy(np.stack([inputs.raw(s, None) for s in starts])))
    torch.manual_seed(1)
    head = BagPoolHead(input_dim=6, num_classes=2, pooling="mean").eval()
    explained = head.explain_instances(stored, target_vector(2, 1, "rest"))
    result = case_input_relevance(head, inputs, "c", volume, starts, starts, explained["lrp_scale"], stored, None,
                                  np.arange(3), torch.device("cpu"), None, batch_size=2)
    assert result["cosines"].min() > 0.9999 and result["map"].shape == (12, 12, 12)
    check = adapter_rule_check(inputs, "c", volume, starts[0], None, torch.device("cpu"), None)
    assert abs(check["ratio"] - 1) < 1e-4


def test_instance_adapters_are_chosen_by_extractor():
    from glovita.explain.instance_input import bag_extractor, build_instance_inputs

    assert bag_extractor({"extractor": "glovita_extract_bags"}) == "glovita_extract_bags"
    assert bag_extractor({"patch_size": "[8, 8, 8]", "checkpoint": "x"}) == "glovita_extract_bags"  # older files
    assert bag_extractor({"plane": "axial", "encoder": "x"}) == "glovita_extract_slice_bags"
    assert bag_extractor({"instance_size": "[256, 256]"}) is None
    with pytest.raises(ValueError, match="no instance adapter for bag extractor 'trident'"):
        build_instance_inputs({"extractor": "trident"}, lambda p: p, torch.device("cpu"))


def test_explain_mil_on_whole_slide_images(tmp_path):
    """2D tile bags on pyramidal TIFFs, coordinates in (x, y), masks 4x coarser than the slides."""
    import tifffile
    from PIL import Image

    from glovita.cli.explain import ExplainConfig, main

    (tmp_path / "data" / "slides").mkdir(parents=True)
    (tmp_path / "data" / "masks").mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        slide = rng.integers(150, 255, size=(512, 768, 3), dtype=np.uint8)
        with tifffile.TiffWriter(tmp_path / "data" / "slides" / f"c{i}.tif") as tif:
            tif.write(slide, tile=(128, 128), subifds=1)
            tif.write(slide[::4, ::4], tile=(64, 64), subfiletype=1)
        mask = np.zeros((128, 192), dtype=np.uint8)
        mask[32:64, 48:96] = 1  # level-0 rows 128..256, columns 192..384
        Image.fromarray(mask).save(tmp_path / "data" / "masks" / f"c{i}.png")
    # (x, y) corners of 128 x 128 level-0 tiles: 1 and 2 overlap the mask, 4 and 6 only touch its edges
    tiles = np.array([[0, 0], [192, 128], [256, 128], [640, 384], [384, 128], [0, 384], [128, 256]])

    attrs = {"instance_size": json.dumps([128, 128]), "image_axes": "yx", "coords_axes": "xy", "images_dir": "slides",
             "data_root_dir": str(tmp_path / "data")}
    bags = _write_bags(tmp_path / "bags.h5", "ptr", n_bags=2, coords=lambda sizes: np.concatenate([tiles[:n] for n in sizes]), attrs=attrs)
    _write_mil_run(tmp_path / "run", bags)
    main(ExplainConfig(exp_dir=tmp_path / "run", output_dir=tmp_path / "out", target_labels=[1], num_figures=2, methods=["lrp", "attention"]))
    out = tmp_path / "out" / "run"
    with (out / "per_case.csv").open() as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    assert float(rows["c0"]["lrp_target_chance"]) == pytest.approx(2 / 5)
    assert float(rows["c1"]["lrp_target_chance"]) == pytest.approx(2 / 7)
    with np.load(out / "relevance" / "c1.npz") as saved:
        assert np.array_equal(saved["box_start"][6], [256, 128]) and np.array_equal(saved["box_size"][0], [128, 128])
    assert sorted(p.name for p in (out / "figures").glob("*.png")) == ["c0.png", "c1.png"]


# ---------------------------------------------------------------------------
# end-to-end runs on a 2D PNG dataset (normalising transform, nested image folders, a ConvNeXt encoder)


def test_explain_2d_png_run(tmp_path):
    from PIL import Image

    from glovita.cli.explain import ExplainConfig, main
    from glovita.configs.data import GenericImageDatasetConfig
    from glovita.configs.model import ModelConfig, TimmEncoderConfig
    from glovita.configs.root import RootConfig
    from glovita.models.factory import build_model

    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    ids, labels = [], {}
    for i in range(4):
        sample = f"cls{i % 2}/img{i}.png"
        (root / "images" / f"cls{i % 2}").mkdir(parents=True, exist_ok=True)
        (root / "masks" / f"cls{i % 2}").mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)).save(root / "images" / sample)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:16, 8:16] = 1
        Image.fromarray(mask).save(root / "masks" / sample)
        ids.append(sample)
        labels[sample] = i % 2
    (root / "splits.json").write_text(json.dumps({"train": ids, "val": ids}))
    (root / "labels.json").write_text(json.dumps(labels))

    data = GenericImageDatasetConfig(data_root_dir=root, num_classes=2)
    data.augmentation.image_size = data.augmentation.resize_size = 32  # no resizing: the masks stay aligned
    config = RootConfig(data=data, model=ModelConfig(encoder=TimmEncoderConfig(type="convnext_atto", pretrained=False)))
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json())
    torch.manual_seed(0)
    torch.save({"model": build_model(config.model, output_dim=2).state_dict(), "epoch": 0}, run_dir / "checkpoints" / "last.pt")

    main(ExplainConfig(exp_dir=run_dir, output_dir=tmp_path / "out", device="cpu", target_labels=[1], num_figures=2,
                       faithfulness=True, faithfulness_steps=3))
    out = tmp_path / "out" / "run"
    with (out / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == [i.removesuffix(".png") for i in ids]
    assert all(float(r["lrp_logit_deviation"]) < 1e-3 and r["lrp_srg"] != "" for r in rows)
    assert all(r["lrp_target_chance"] != "" for r in rows)  # normalised input recognised as the raw image
    assert json.loads((out / "summary.json").read_text())["checks"]["lrp_rules_conservative"] is True
    assert len(list((out / "figures").glob("cls*__img*.png"))) == 2 and (out / "relevance" / "cls0__img0.npz").exists()


def test_explain_single_logit_binary_run(tmp_path):
    from glovita.cli.explain import ExplainConfig, main
    from glovita.datasets.blosc2io import Blosc2IO

    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    case_ids = [f"case{i}" for i in range(3)]
    for case in case_ids:
        Blosc2IO.save(rng.normal(size=(1, 16, 16, 16)).astype(np.float32), str(root / "images" / f"{case}.b2nd"))
    (root / "labels.json").write_text(json.dumps({c: i % 2 for i, c in enumerate(case_ids)}))
    (root / "splits.json").write_text(json.dumps([{"train": case_ids, "val": case_ids}]))
    (root / "dataset.json").write_text(json.dumps({"num_classes": 1, "subtask": "multiclass"}))
    _write_3d_run(tmp_path / "runs" / "0", root)
    main(ExplainConfig(exp_dir=tmp_path / "runs", output_dir=tmp_path / "out", device="cpu", num_figures=1,
                       faithfulness=True, faithfulness_steps=3))
    with (tmp_path / "out" / "0" / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["label"] for r in rows] == ["0", "1", "0"]
    assert all(r["target_class"] == "1" and r["lrp_srg"] != "" for r in rows)  # the logit = evidence for class 1
    for r in rows:  # the explained score is the logit: p(class 1) = sigmoid(score)
        assert np.isclose(float(r["prob_target"]), 1 / (1 + np.exp(-float(r["score"]))), atol=1e-5)


def _write_mil_task_run(run_dir, bags, task, subtask, num_classes):
    from glovita.configs.data import PrecomputedFeaturesConfig
    from glovita.configs.model import BagPoolHeadConfig, ModelConfig, PrecomputedEncoderConfig
    from glovita.configs.root import RootConfig
    from glovita.models.factory import build_model

    config = RootConfig(
        data=PrecomputedFeaturesConfig(data_root_dir=bags.parent, num_classes=num_classes, task=task, subtask=subtask,
                                       train_features_file=bags, val_features_file=bags, dataset_kwargs={"feature_key": "feats"}),
        model=ModelConfig(encoder=PrecomputedEncoderConfig(feature_dim=16), head=BagPoolHeadConfig(pooling="mean")),
        task={"metrics": ["mse"]} if task == "Regression" else {"metrics": ["acc"]},
    )
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json())
    torch.manual_seed(0)
    torch.save({"model": build_model(config.model, output_dim=num_classes).state_dict(), "epoch": 0}, run_dir / "checkpoints" / "last.pt")


def test_explain_mil_multilabel_and_regression_runs(tmp_path):
    from glovita.cli.explain import ExplainConfig, main

    bags = _write_bags(tmp_path / "bags.h5", "ptr")
    with h5py.File(bags, "a") as f:
        del f["labels"]
        f["labels"] = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 0]])
    _write_mil_task_run(tmp_path / "runs" / "multilabel", bags, "Classification", "multilabel", 3)
    regression = _write_bags(tmp_path / "regression.h5", "ptr")
    with h5py.File(regression, "a") as f:
        del f["labels"]
        f["labels"] = np.array([0.5, 1.5, 2.5, 3.5])
    _write_mil_task_run(tmp_path / "runs" / "regression", regression, "Regression", "regression", 1)
    main(ExplainConfig(exp_dir=tmp_path / "runs", output_dir=tmp_path / "out", target_class=2, methods=["lrp", "single"],
                       faithfulness=True, faithfulness_steps=3))
    with (tmp_path / "out" / "multilabel" / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["label"] for r in rows] == ["1", "0", "0", "0"]  # label 2 of the multi-hot rows
    assert all(r["target_class"] == "2" and float(r["lrp_conservation_error"]) < 1e-4 and r["lrp_srg"] != "" for r in rows)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "skipped" in next(v for k, v in summary.items() if k.endswith("regression"))
