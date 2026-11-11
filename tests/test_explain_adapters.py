"""glovita_explain instance adapters for any glovita_extract_bags encoder and for 2D tile bags (whole-slide images).

Tiny random encoders whose weights are saved to a file (so explain rebuilds exactly the extraction's encoder); CPU only.
"""
from __future__ import annotations

import csv
import json

import h5py
import numpy as np
import pytest
import torch

from tests.test_cli import RES3D, make_3d_dataset

PRIMUS3D = {"encoder_type": "primus", "variant": "S", "input_channels": 1, "input_shape": [16, 16, 16], "patch_embed_size": [8, 8, 8]}


def _write_mil_run(run_dir, bags, feature_dim):
    from glovita.configs.data import PrecomputedFeaturesConfig
    from glovita.configs.model import BagPoolHeadConfig, ModelConfig, PrecomputedEncoderConfig
    from glovita.configs.root import RootConfig
    from glovita.models.factory import build_model

    config = RootConfig(
        data=PrecomputedFeaturesConfig(data_root_dir=bags.parent, num_classes=2, train_features_file=bags, val_features_file=bags),
        model=ModelConfig(encoder=PrecomputedEncoderConfig(feature_dim=feature_dim), head=BagPoolHeadConfig(pooling="mean")),
    )
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json())
    torch.manual_seed(0)
    model = build_model(config.model, output_dim=2)
    torch.save({"model": model.state_dict(), "epoch": 0}, run_dir / "checkpoints" / "last.pt")


def _rows(path):
    with path.open() as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


# ---------------------------------------------------------------------------
# (a) glovita_extract_bags with residual_encoder / primus encoders


@pytest.mark.parametrize("encoder", [RES3D, PRIMUS3D], ids=["residual_encoder", "primus"])
def test_patch_bags_of_any_encoder_get_input_and_token_relevance(tmp_path, encoder, capsys):
    from pydantic import TypeAdapter

    from glovita.cli.explain import ExplainConfig, main
    from glovita.cli.extract_bags import BagEncoderConfig, ExtractBagsConfig
    from glovita.cli.extract_bags import main as extract
    from glovita.models.factory import build_encoder

    root = make_3d_dataset(tmp_path / "data3d")
    torch.manual_seed(0)
    weights = tmp_path / "encoder.pt"  # random weights, saved so that explain rebuilds the same encoder
    torch.save(build_encoder(TypeAdapter(BagEncoderConfig).validate_python(encoder)).state_dict(), weights)
    out = tmp_path / "bags"
    extract(ExtractBagsConfig.model_validate({
        "data_root_dir": root, "output_dir": out, "encoder": encoder, "encoder_weights": weights, "patch_size": (16, 16, 16),
        "precision": "fp32", "num_workers": 0, "feature_dtype": "float32",
    }))
    bags = out / "bags_all.h5"
    with h5py.File(bags) as f:
        assert f.attrs["extractor"] == f"glovita_extract_bags:{encoder['encoder_type']}"
        dim = f["features"].shape[1]
    _write_mil_run(tmp_path / "run", bags, dim)
    main(ExplainConfig(exp_dir=tmp_path / "run", output_dir=tmp_path / "out", bags_file=bags, methods=["lrp"], device="cpu",
                       input_relevance=True, token_relevance=True, input_block=4, figure_cases=["case0"], token_cases="figures"))
    printed = capsys.readouterr().out
    assert "no token / input relevance" not in printed and "input relevance rule check" in printed
    row = _rows(tmp_path / "out" / "run" / "per_case.csv")["case0"]
    assert float(row["input_feature_cosine_min"]) > 0.999  # the adapter re-encodes exactly what was extracted
    assert float(row["token_feature_cosine_min"]) > 0.999  # the feature is the mean of the tokens
    summary = json.loads((tmp_path / "out" / "run" / "summary.json").read_text())
    assert np.isfinite(summary["checks"]["input_rule_ratio"])
    with np.load(tmp_path / "out" / "run" / "relevance" / "case0.npz") as saved:
        assert saved["input_relevance"].shape == (5, 5, 6)  # 18 x 20 x 22 voxels in 4^3 blocks
        assert "token_relevance" in saved
    assert (tmp_path / "out" / "run" / "figures" / "case0_input.png").exists()


def test_patch_adapter_registry_and_old_files():
    from glovita.explain.instance_input import PatchInputs, _adapter_class, bag_extractor

    assert _adapter_class("glovita_extract_bags:primus") is PatchInputs
    assert _adapter_class("glovita_extract_bags:anything") is PatchInputs
    assert _adapter_class("other:primus") is None
    assert bag_extractor({"patch_size": "[8, 8, 8]", "encoder_config": "{}"}) == "glovita_extract_bags"


# ---------------------------------------------------------------------------
# (b) 2D tile bags on whole-slide images


TILE_ENCODER = {"encoder_type": "timm", "type": "vit_tiny_patch16_224", "pretrained": False,
                "model_kwargs": {"img_size": 32, "depth": 2}}
TILES_XY = np.array([[0, 0], [128, 0], [256, 128], [704, 448], [384, 256]])  # (x, y) level-0 corners of 128 px tiles


def _write_slides(root, n=2):
    import tifffile

    (root / "slides").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        slide = rng.integers(0, 255, size=(512, 768, 3), dtype=np.uint8)
        with tifffile.TiffWriter(root / "slides" / f"c{i}.tif") as tif:
            tif.write(slide, tile=(128, 128), subifds=1)
            tif.write(slide[::4, ::4], tile=(64, 64), subfiletype=1)  # level 1: downsample 4


def _tile_bags(tmp_path, attrs, encoder_weights):
    """Bags whose features are computed independently of the adapter: level-1 tiles (32 px) through the encoder's CLS token."""
    import tifffile

    from glovita.configs.model import TimmEncoderConfig
    from glovita.models.factory import build_encoder

    encoder = build_encoder(TimmEncoderConfig.model_validate(TILE_ENCODER))
    encoder.load_state_dict(torch.load(encoder_weights))
    encoder.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    features, coords = [], []
    for i in range(2):
        with tifffile.TiffFile(tmp_path / "data" / "slides" / f"c{i}.tif") as tif:
            level1 = tif.series[0].levels[1].asarray()  # (128, 192, 3)
        tiles = []
        for x, y in TILES_XY:
            tile = np.zeros((32, 32, 3), dtype=np.float32)  # outside the slide: 0, as the adapter pads
            part = level1[y // 4 : y // 4 + 32, x // 4 : x // 4 + 32]
            tile[: part.shape[0], : part.shape[1]] = part
            tiles.append(tile)
        x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2) / 255.0
        with torch.no_grad():
            features.append(encoder.forward_features((x - mean) / std)[:, 0].numpy())
        coords.append(TILES_XY)
    bags = tmp_path / "bags.h5"
    with h5py.File(bags, "w") as f:
        f["features"] = np.concatenate(features)
        f["bag_ptr"] = np.array([0, len(TILES_XY), 2 * len(TILES_XY)])
        f["coords"] = np.concatenate(coords)
        f["labels"] = np.array([0, 1])
        f["case_ids"] = np.array(["c0", "c1"], dtype=h5py.string_dtype())
        for k, v in attrs.items():
            f.attrs[k] = v
    return bags, features[0].shape[1]


@pytest.mark.parametrize("with_attrs", [True, False], ids=["bag_attributes", "cli_override"])
def test_tile_bags_on_slides_get_input_relevance(tmp_path, with_attrs, capsys):
    from glovita.cli.explain import ExplainConfig, main
    from glovita.configs.model import TimmEncoderConfig
    from glovita.models.factory import build_encoder

    _write_slides(tmp_path / "data")
    torch.manual_seed(0)
    weights = tmp_path / "tile_encoder.pt"
    torch.save(build_encoder(TimmEncoderConfig.model_validate(TILE_ENCODER)).state_dict(), weights)
    geometry = {"instance_size": json.dumps([128, 128]), "image_axes": "yx", "coords_axes": "xy", "images_dir": "slides",
                "data_root_dir": str(tmp_path / "data")}
    tile_attrs = {"extractor": "tiles", "tile_encoder": json.dumps(TILE_ENCODER), "tile_encoder_weights": str(weights),
                  "tile_read_level": 1, "tile_feature": "cls"}
    bags, dim = _tile_bags(tmp_path, {**geometry, **(tile_attrs if with_attrs else {})}, weights)
    _write_mil_run(tmp_path / "run", bags, dim)
    options = {} if with_attrs else {"tile_encoder": json.dumps(TILE_ENCODER), "tile_encoder_weights": weights,
                                     "tile_read_level": 1, "tile_feature": "cls"}
    main(ExplainConfig(exp_dir=tmp_path / "run", output_dir=tmp_path / "out", methods=["lrp"], device="cpu",
                       input_relevance=True, input_block=4, figure_cases=["c1"], token_cases="figures", **options))
    printed = capsys.readouterr().out
    assert "no token / input relevance" not in printed and "input relevance rule check" in printed
    row = _rows(tmp_path / "out" / "run" / "per_case.csv")["c1"]
    assert float(row["input_feature_cosine_min"]) > 0.999
    assert float(row["input_outside_share"]) > 0  # the tile at (704, 448) reaches beyond the 768 x 512 slide
    with np.load(tmp_path / "out" / "run" / "relevance" / "c1.npz") as saved:
        # level-1 resolution (4 level-0 pixels per map pixel): a 128 x 192 map in 4 x 4 blocks
        assert saved["input_relevance"].shape == (32, 48)
        assigned = saved["input_assigned"]
        # the map holds the assigned relevance except the part on the padding of the overhanging tile
        missing = abs(float(assigned.sum()) - float(saved["input_relevance"].sum()))
        assert missing == pytest.approx(float(row["input_outside_share"]) * np.abs(assigned).sum(), rel=1e-3, abs=1e-6)
    assert (tmp_path / "out" / "run" / "figures" / "c1_input.png").exists()


def test_tile_inputs_resize_and_conserve_on_a_plain_image(tmp_path):
    """A resized tile (32 px read -> 48 px encoder input) of a PNG image; the rule check conserves the score."""
    from PIL import Image

    from glovita.configs.model import TimmEncoderConfig
    from glovita.explain.instance_input import TileInputs, adapter_rule_check
    from glovita.explain.readers import build_reader
    from glovita.models.factory import build_encoder

    (tmp_path / "images").mkdir()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, size=(64, 80, 3), dtype=np.uint8)).save(tmp_path / "images" / "a.png")
    reader = build_reader(tmp_path / "images")
    encoder = build_encoder(TimmEncoderConfig.model_validate({**TILE_ENCODER, "model_kwargs": {"img_size": 48, "depth": 2}})).eval()
    inputs = TileInputs(encoder, (32, 32), tile_size=48, feature="mean")
    source = inputs.case_source(reader, "a")
    inputs.prepare_case("a", source)
    assert inputs.map_shape() == (64, 80)
    check = adapter_rule_check(inputs, "a", source, np.array([16, 60]), None, torch.device("cpu"), None)
    assert abs(check["ratio"] - 1) < 0.05, check


def test_tile_place_conserves_relevance_on_the_downsampled_map():
    from glovita.explain.instance_input import TileInputs

    inputs = TileInputs(torch.nn.Identity(), (128, 128))
    inputs.map_scale = 0.25
    case_map = np.zeros((128, 192))  # a 512 x 768 image at a quarter of the resolution
    values = np.random.default_rng(0).normal(size=(32, 32))  # a 128-pixel tile read at downsample 4
    outside = inputs.place(case_map, values, np.array([448, 704]), None)  # overhangs the bottom-right corner
    assert case_map.sum() + outside == pytest.approx(values.sum())
    assert outside == pytest.approx(values.sum() - values[:16, :16].sum())
    assert np.count_nonzero(case_map) == 16 * 16  # one read-level pixel per map pixel
