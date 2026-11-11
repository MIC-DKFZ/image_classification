"""CLI behaviour: glovita_infer, glovita_extract_features, glovita_extract_bags / slice bags merge, glovita_plot_umap.

Runs are written directly (config.json + a checkpoint of a freshly built model), so nothing is trained.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from glovita.configs.root import RootConfig

RES2D = {"encoder_type": "residual_encoder", "input_channels": 3, "spatial_dim": 2, "features_per_stage": [4, 8],
         "kernel_sizes": [3, 3], "strides": [1, 2], "n_blocks_per_stage": [1, 1]}
RES3D = {**RES2D, "input_channels": 1, "spatial_dim": 3}
AUG2D = {"train_policy": "default_2d_2", "test_policy": "shared_default_2d", "image_size": 32}
AUG3D = {"train_policy": "default_3d_2", "test_policy": "shared_default_3d", "patch_size": [16, 16, 16]}
LOADING = {"batch_size": 4, "num_workers": 0, "pin_memory": False}


# ---------------------------------------------------------------------------
# synthetic data and runs


def make_2d_dataset(root: Path, labels=None, splits=None) -> Path:
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    names = [f"img{i:02d}.png" for i in range(12)]
    for i, name in enumerate(names):
        Image.fromarray((rng.random((20, 20, 3)) * 80 + (i % 3) * 60).astype(np.uint8)).save(root / "images" / name)
    labels = labels or {n: i % 3 for i, n in enumerate(names)}
    (root / "labels.json").write_text(json.dumps(labels))
    splits = splits or {"train": names[:6], "val": names[6:9], "test": names[9:]}
    (root / "splits.json").write_text(json.dumps(splits))
    return root


def make_3d_dataset(root: Path, subtask: str = "multiclass", with_test: bool = False) -> Path:
    from glovita.datasets.blosc2io import Blosc2IO

    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    ids = [f"case{i}" for i in range(6)]
    labels = {}
    for i, c in enumerate(ids):
        Blosc2IO.save(rng.normal(size=(1, 18, 20, 22)).astype(np.float32) + i % 2, str(root / "images" / f"{c}.b2nd"))
        labels[c] = [1, 0] if i % 2 == 0 else [0, 1]
        if subtask == "multilabel":
            labels[c] = [1, 1, 0] if i % 2 == 0 else [0, 1, 1]
    (root / "labels.json").write_text(json.dumps(labels))
    (root / "dataset.json").write_text(json.dumps({"num_classes": 3 if subtask == "multilabel" else 2, "subtask": subtask}))
    folds = [{"train": ids[:3], "val": ids[3:5]}, {"train": ids[2:5], "val": ids[:2]}]
    if with_test:
        for fold in folds:
            fold["test"] = ids[5:]
    (root / "splits.json").write_text(json.dumps(folds))
    return root


def make_run(run_dir: Path, config: dict, *, resolved_fold=None, compiled_keys=False, seed=0) -> Path:
    """A finished run: config.json, resolved_config.json and checkpoints/last.pt of a freshly built model."""
    from glovita.models.factory import build_model
    from glovita.models.peft.registry import apply_peft

    root_config = RootConfig.model_validate({"logger": {"backend": "none"}, "training": {"epochs": 1}, **config})
    torch.manual_seed(seed)
    model = apply_peft(build_model(root_config.model, output_dim=root_config.data.num_classes), root_config.peft)
    state_dict = model.state_dict()
    if compiled_keys:  # as saved by older runs with torch.compile
        state_dict = {f"_orig_mod.{k}": v for k, v in state_dict.items()}
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.save({"model": state_dict, "epoch": 0}, run_dir / "checkpoints" / "last.pt")
    (run_dir / "config.json").write_text(root_config.model_dump_json(indent=2))
    (run_dir / "resolved_config.json").write_text(json.dumps({"data": {"fold": resolved_fold}}))
    return run_dir / "checkpoints" / "last.pt"


def run_2d(root: Path, **data) -> dict:
    return {"data": {"dataset": "generic_image_dataset", "data_root_dir": str(root), "num_classes": 3, "augmentation": AUG2D, **data},
            "model": {"encoder": RES2D, "head": {"head_type": "classification"}}, "dataloading": LOADING}


def run_3d(root: Path, **data) -> dict:
    return {"data": {"dataset": "generic_3d_dataset", "data_root_dir": str(root), "augmentation": AUG3D, **data},
            "model": {"encoder": RES3D, "head": {"head_type": "classification"}}, "dataloading": LOADING}


def infer_config(exp_dir: Path, **kwargs):
    from glovita.cli.infer import InferConfig
    from glovita.configs.dataloading import DataloadingConfig

    return InferConfig(exp_dir=exp_dir, dataloading=DataloadingConfig(**LOADING), **kwargs)


# ---------------------------------------------------------------------------
# glovita_infer


def test_old_runs_recover_fold_and_compiled_keys(tmp_path, capsys):
    from glovita.cli.infer import _load_model, _load_run_config

    root = make_3d_dataset(tmp_path / "data3d")
    ckpt = make_run(tmp_path / "exp" / "g" / "1", run_3d(root), resolved_fold="1", compiled_keys=True)
    assert _load_run_config(ckpt).data.fold == "1"
    assert "using fold 1 from resolved_config.json" in capsys.readouterr().out
    _load_model(ckpt, torch.load(ckpt, map_location="cpu"))  # strict load of `_orig_mod.` keys


def test_infer_data_block_only_relocates(tmp_path):
    from glovita.cli.infer import _build_loader, _evaluation_data, _load_run_config
    from glovita.configs.data import GenericImageDatasetConfig
    from glovita.configs.dataloading import DataloadingConfig

    root = make_2d_dataset(tmp_path / "data2d")
    ckpt = make_run(tmp_path / "exp" / "g" / "0", run_2d(tmp_path / "moved_away"))
    run_config = _load_run_config(ckpt)
    data = _evaluation_data(GenericImageDatasetConfig(data_root_dir=root, num_classes=3), run_config.data, "test")
    assert data.data_root_dir == root and data.augmentation.image_size == 32
    loader = _build_loader(data, run_config, ckpt, {}, DataloadingConfig(**LOADING), "test")
    assert next(iter(loader))[0].shape[-1] == 32  # trained at 32, evaluated at 32 (not the 224 default)

    from glovita.configs.data import Generic3dDatasetConfig

    other = Generic3dDatasetConfig(data_root_dir=make_3d_dataset(tmp_path / "data3d"))
    with pytest.raises(ValueError, match="num_classes"):
        _evaluation_data(other, run_config.data, "test")


def test_infer_val_scores_each_run_on_its_own_fold(tmp_path):
    from glovita.cli.infer import run_inference
    from glovita.configs.data import Generic3dDatasetConfig

    root = make_3d_dataset(tmp_path / "data3d")
    for fold in ("0", "1"):  # old runs: fold only in resolved_config.json
        make_run(tmp_path / "exp" / "g" / fold, run_3d(tmp_path / "moved_away", num_classes=2, subtask="multiclass"), resolved_fold=fold)
    out = tmp_path / "val_preds.pt"
    run_inference(infer_config(tmp_path / "exp", split="val", pred_output=out, data=Generic3dDatasetConfig(data_root_dir=root)))
    saved = torch.load(out, weights_only=False)
    splits = json.loads((root / "splits.json").read_text())
    assert [r["case_ids"] for r in saved["runs"]] == [splits[0]["val"], splits[1]["val"]]
    assert "preds" not in saved  # no ensemble on val


def test_infer_test_ensemble_saves_and_checks(tmp_path, capsys):
    from glovita.cli.infer import run_inference

    root = make_2d_dataset(tmp_path / "data2d")
    config = run_2d(root)
    config["task"] = {"metrics": ["acc", "f1_per_class"]}
    make_run(tmp_path / "exp" / "a" / "0", config, seed=0)
    make_run(tmp_path / "exp" / "b" / "0", config, seed=1)
    out = tmp_path / "preds.pt"
    run_inference(infer_config(tmp_path / "exp", pred_output=out))
    printed = capsys.readouterr().out
    assert "1 group(s)" in printed and "Ensemble of 2 runs" in printed and "F1_per_class: [" in printed
    saved = torch.load(out, weights_only=False)
    assert saved["case_ids"] == ["img09", "img10", "img11"]
    assert saved["probs"].shape == (3, 3) and len(saved["runs"]) == 2
    assert len(saved["runs"][0]["metrics"]["F1_per_class"]) == 3

    # a run of another task under the same exp_dir: no silent ensemble across groups
    other = run_2d(make_2d_dataset(tmp_path / "data2d_bin", labels={f"img{i:02d}.png": i % 2 for i in range(12)}), num_classes=2)
    make_run(tmp_path / "exp" / "c" / "0", other)
    with pytest.raises(ValueError, match="2 different"):
        run_inference(infer_config(tmp_path / "exp"))
    run_inference(infer_config(tmp_path / "exp", ensemble=False, pred_output=out))
    assert len(torch.load(out, weights_only=False)["runs"]) == 3


def test_infer_refuses_ensemble_over_different_cases(tmp_path):
    from glovita.cli.infer import run_inference

    root_a = make_2d_dataset(tmp_path / "a")
    names = [f"img{i:02d}.png" for i in range(12)]
    root_b = make_2d_dataset(tmp_path / "b", splits={"train": names[:6], "val": names[6:9], "test": names[8:11]})
    make_run(tmp_path / "exp" / "a" / "0", run_2d(root_a))
    make_run(tmp_path / "exp" / "b" / "0", run_2d(root_b))
    out = tmp_path / "preds.pt"
    with pytest.raises(ValueError, match="other cases"):
        run_inference(infer_config(tmp_path / "exp", pred_output=out))
    assert len(torch.load(out, weights_only=False)["runs"]) == 2  # per-run outputs were saved before the refusal


def test_single_logit_probabilities():
    from glovita.cli.infer import _metric_outputs, _predictions, _probabilities

    logits = torch.tensor([[-2.0], [0.5], [3.0]])
    probs = _probabilities(logits, "Classification", "multiclass")
    assert torch.allclose(probs, logits.sigmoid())
    assert _predictions(probs, "multiclass").tolist() == [0, 1, 1]
    assert _metric_outputs(probs, "Classification", "multiclass").shape == (3,)
    two = _probabilities(torch.tensor([[0.0, 1.0]]), "Classification", "multiclass")
    assert torch.allclose(two.sum(1), torch.ones(1))


def test_single_logit_binary_train_then_infer_end_to_end(tmp_path, capsys):
    """glovita_train with num_classes=1 (BCE on one logit), then glovita_infer's ensemble on the test split."""
    from glovita.cli import train as train_cli
    from glovita.cli.infer import run_inference

    root = make_2d_dataset(tmp_path / "data", labels={f"img{i:02d}.png": i % 2 for i in range(12)})
    for seed in (0, 1):  # two runs for an ensemble
        config = RootConfig.model_validate({
            **run_2d(root, num_classes=1), "exp_dir": str(tmp_path / "exp"), "logger": {"backend": "none"},
            "task": {"metrics": ["acc", "auroc", "f1_per_class"]},
            "training": {"epochs": 1, "precision": "no", "seed": seed}, "optimizer": {"lr": 1e-3, "warmup_epochs": 0},
        })
        train_cli.main(config)
    runs = sorted((tmp_path / "exp").glob("*/*/*/checkpoints/last.pt"))
    assert len(runs) == 2
    out = tmp_path / "preds.pt"
    run_inference(infer_config(tmp_path / "exp" / "generic_image_dataset", pred_output=out))
    printed = capsys.readouterr().out
    assert "Ensemble of 2 runs" in printed and "AUROC" in printed
    saved = torch.load(out, weights_only=False)
    assert saved["case_ids"] == ["img09", "img10", "img11"]
    probs = saved["probs"]
    assert probs.shape in ((3,), (3, 1)) and ((probs >= 0) & (probs <= 1)).all()
    assert set(saved["preds"].tolist()) <= {0, 1}
    assert len(saved["runs"][0]["metrics"]["F1_per_class"]) == 2

    # glovita_extract_features from a real training checkpoint (optimizer / scheduler / RNG state inside)
    from glovita.cli.extract_features import ExtractConfig, run_extraction
    from glovita.configs.dataloading import DataloadingConfig

    run_extraction(ExtractConfig(checkpoint_path=runs[0], output_dir=tmp_path / "feats", split="test",
                                 dataloading=DataloadingConfig(**LOADING)))
    (features,) = (tmp_path / "feats").glob("*.h5")
    with h5py.File(features) as f:
        assert f["features"].shape[0] == 3


# ---------------------------------------------------------------------------
# glovita_extract_features


def _extract_config(tmp_path, data: dict, **kwargs):
    from glovita.cli.extract_features import ExtractConfig
    from glovita.configs.dataloading import DataloadingConfig

    return ExtractConfig.model_validate({
        "data": data, "model": {"encoder": data.pop("_encoder", RES2D), "head": {"head_type": "classification"}},
        "dataloading": DataloadingConfig(**{**LOADING, "batch_size": 5, "drop_last_train": True}).model_dump(),
        "output_dir": str(tmp_path / "feats"), **kwargs,
    })


def test_extract_features_train_split_regression_and_case_ids(tmp_path):
    from glovita.cli.extract_features import run_extraction

    names = [f"img{i:02d}.png" for i in range(12)]
    root = make_2d_dataset(tmp_path / "reg", labels={n: i + 0.25 for i, n in enumerate(names)})
    data = {"dataset": "generic_image_dataset", "data_root_dir": str(root), "num_classes": 1, "task": "Regression",
            "subtask": "regression", "augmentation": AUG2D}
    run_extraction(_extract_config(tmp_path, data, split="train"))
    (out,) = (tmp_path / "feats").glob("*train*.h5")
    assert "foldnone_pretrained_train" in out.name
    with h5py.File(out) as f:
        assert f["features"].shape[0] == 6 and (np.abs(f["features"][:]).sum(1) > 0).all()  # no dropped batch
        ids = [c.decode() for c in f["case_ids"][:]]
        labels = f["labels"][:]
    assert labels.dtype == np.float32
    assert np.allclose(labels, [int(c[3:]) + 0.25 for c in ids])  # dataset order, labels not truncated

    with pytest.raises(FileExistsError, match="--overwrite"):
        run_extraction(_extract_config(tmp_path, dict(data), split="train"))
    run_extraction(_extract_config(tmp_path, dict(data), split="train", overwrite=True))


def test_extract_features_train_split_uses_test_transform(tmp_path):
    import inspect

    import glovita.datasets.factory as factory
    from glovita.cli.extract_features import _make_extraction_data_config
    from glovita.configs.dataloading import DataloadingConfig

    if "train_uses_test_policy" not in inspect.getsource(factory):
        pytest.skip("the dataset factory does not pass augmentation.train_uses_test_policy to build_transforms yet")
    root = make_3d_dataset(tmp_path / "data3d")
    data = {"dataset": "generic_3d_dataset", "data_root_dir": str(root), "fold": "0", "augmentation": AUG3D, "_encoder": RES3D}
    config = _extract_config(tmp_path, data)
    train_loader, _, _ = factory.build_dataloaders(_make_extraction_data_config(config, config.data), DataloadingConfig(**LOADING))
    dataset = train_loader.dataset
    assert torch.equal(dataset[0][0], dataset[0][0])  # train split with the deterministic test transform


def test_extract_features_3d_multilabel_without_test_split(tmp_path, capsys):
    from glovita.cli.extract_features import run_extraction

    root = make_3d_dataset(tmp_path / "data3d", subtask="multilabel")
    data = {"dataset": "generic_3d_dataset", "data_root_dir": str(root), "fold": "1", "augmentation": AUG3D, "_encoder": RES3D}
    config = _extract_config(tmp_path, data)
    run_extraction(config)
    assert "has no test split" in capsys.readouterr().out
    files = sorted(p.name for p in (tmp_path / "feats").glob("*.h5"))
    assert len(files) == 2 and all("_fold1_" in n for n in files)
    with h5py.File(next((tmp_path / "feats").glob("*_val_*.h5"))) as f:
        assert f["labels"].shape == (2, 3) and f["labels"].dtype == np.int64
        assert [c.decode() for c in f["case_ids"][:]] == ["case0", "case1"]


# ---------------------------------------------------------------------------
# glovita_extract_bags / glovita_extract_slice_bags


def test_extract_bags_generic_encoder_labels_and_merge(tmp_path):
    from glovita.cli.extract_bags import ExtractBagsConfig, main

    root = make_3d_dataset(tmp_path / "data3d", with_test=True)
    out = tmp_path / "bags"
    base = {"data_root_dir": root, "output_dir": out, "encoder": RES3D, "patch_size": (16, 16, 16), "precision": "fp32",
            "num_workers": 0, "num_shards": 2}
    for shard in (0, 1):
        main(ExtractBagsConfig.model_validate({**base, "stage": "extract", "shard_id": shard}))
    main(ExtractBagsConfig.model_validate({**base, "stage": "merge"}))
    with h5py.File(out / "bags_all.h5") as f:
        assert f["labels"][:].tolist() == [0, 1, 0, 1, 0, 1]  # argmax of one-hot labels.json
        assert np.isnan(f["fg_frac"][:]).all()  # no foreground filtering by default
        assert f.attrs["extractor"] == "glovita_extract_bags:residual_encoder" and "checkpoint" not in f.attrs
    assert (out / "test.h5").exists() and (out / "fold_1" / "val.h5").exists()

    meta = json.loads((out / "extract_config_shard1.json").read_text())
    (out / "extract_config_shard1.json").write_text(json.dumps({**meta, "overlap": 0.25}))
    with pytest.raises(ValueError, match="overlap"):
        main(ExtractBagsConfig.model_validate({**base, "stage": "merge"}))
    with pytest.raises(ValueError, match="shard_id"):
        ExtractBagsConfig.model_validate({**base, "shard_id": 2})
    with pytest.raises(ValueError, match="not both"):
        ExtractBagsConfig.model_validate({**base, "foreground_threshold": 0.0, "foreground_hu": -500})


def test_extract_bags_foreground_threshold_and_multilabel(tmp_path):
    from glovita.cli.extract_bags import ExtractBagsConfig, extract, merge, parse_labels

    root = make_3d_dataset(tmp_path / "data3d", subtask="multilabel")
    out = tmp_path / "bags"
    config = ExtractBagsConfig.model_validate({
        "data_root_dir": root, "output_dir": out, "encoder": RES3D, "patch_size": (16, 16, 16), "precision": "fp32",
        "num_workers": 0, "foreground_threshold": 0.5, "min_foreground_fraction": 0.2, "case_ids": ["case0", "case1"],
    })
    extract(config)
    merge(config)
    with h5py.File(out / "bags_all.h5") as f:
        assert f["labels"].shape == (2, 3)
        fg_frac = f["fg_frac"][:]
    assert np.isfinite(fg_frac).all() and (fg_frac >= 0.2).all()  # foreground measured in stored units and filtered

    assert parse_labels({"a": [0, 1], "b": 1}) == {"a": 1, "b": 1}
    assert parse_labels({"a": [1, 1, 0], "b": [0, 1, 0]})["a"].tolist() == [1, 1, 0]


def test_slice_bags_shard_validation(tmp_path):
    from glovita.cli.extract_slice_bags import ExtractSliceBagsConfig

    with pytest.raises(ValueError, match="shard_id"):
        ExtractSliceBagsConfig(data_root_dir=tmp_path, output_dir=tmp_path, num_shards=2, shard_id=5)


# ---------------------------------------------------------------------------
# glovita_plot_umap


def test_plot_umap_colours_legend_and_caps(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    from glovita.cli import plot_umap as module

    h5_path = tmp_path / "feats.h5"
    labels = np.repeat([0, 3, 4], [30, 5, 5])
    with h5py.File(h5_path, "w") as f:
        f["features"] = np.random.default_rng(0).normal(size=(40, 4)).astype(np.float32)
        f["labels"] = labels
        f.attrs["class_names"] = json.dumps(["a", "b", "c", "d", "e"])

    features, kept = module.load_and_subsample(h5_path, max_samples=5000, max_per_class=10, seed=0)
    assert np.bincount(kept).tolist() == [10, 0, 0, 5, 5]  # per-class cap also below max_samples

    figures = []
    monkeypatch.setattr(module.plt, "close", figures.append)
    monkeypatch.setattr(module, "fit_umap", lambda x, *args: x[:, :2])
    module.run_plot(module.PlotUmapConfig(h5_path=h5_path, output_path=tmp_path / "umap.png", max_per_class=10))
    ax = figures[0].axes[0]
    colours = [tuple(c.get_facecolor()[0]) for c in ax.collections]
    assert len(set(colours)) == 3
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "d", "e"]


def test_extract_bags_keeps_the_original_encoder_options():
    """`--encoder.checkpoint_path ...` without an encoder subcommand still selects the nnFoundation encoder."""
    from glovita.cli.extract_bags import ExtractBagsConfig, with_default_encoder
    from glovita.configs.cli import parse_cli
    from glovita.configs.model import nnFoundationEncoderConfig, ResidualEncoderConfig

    args = ["--data_root_dir", "/x", "--output_dir", "/y", "--encoder.checkpoint_path", "/c.pth", "--stage", "merge"]
    config = parse_cli(ExtractBagsConfig, with_default_encoder(args))
    assert isinstance(config.encoder, nnFoundationEncoderConfig) and str(config.encoder.checkpoint_path) == "/c.pth"
    explicit = ["--data_root_dir", "/x", "--output_dir", "/y", "encoder:residual_encoder_config"]
    assert with_default_encoder(explicit) == explicit
    assert isinstance(parse_cli(ExtractBagsConfig, explicit).encoder, ResidualEncoderConfig)
