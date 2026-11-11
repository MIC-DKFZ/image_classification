"""Dataset-side behaviour: folds, missing test splits, image bit depth/channels, labels, sampling, helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from glovita.configs.data import (
    ChestXRay14Config,
    Generic3dDatasetConfig,
    GenericImageDatasetConfig,
    PCamConfig,
    PrecomputedFeaturesConfig,
    ZooScanNetConfig,
)
from glovita.configs.dataloading import DataloadingConfig
from glovita.datasets.blosc2io import Blosc2IO
from glovita.datasets.factory import (
    _build_train_loader,
    _class_balanced_weights,
    _maybe_apply_fraction,
    build_dataloaders,
)
from glovita.datasets.generic_3d_dataset import Generic3DDataset
from glovita.datasets.generic_image_dataset import GenericImageDataset
from glovita.datasets.image_io import load_image
from glovita.datasets.precomputed_features import PrecomputedFeaturesDataset
from glovita.datasets.splits import check_no_folds, load_split_file, select_fold

PYTHON = sys.executable
SRC = Path(__file__).resolve().parents[1] / "src"
LOADING = DataloadingConfig(num_workers=0, batch_size=2, pin_memory=False)


class _Labels(Dataset):
    def __init__(self, labels):
        self.labels = np.asarray(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.zeros(1), self.labels[idx]


def _rgb(path: Path, value: int = 0, size: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), value, np.uint8)).save(path)


def _flat_image_dataset(root: Path, n: int = 8, splits=None, labels=None) -> list[str]:
    ids = [f"i{i}.png" for i in range(n)]
    for i, name in enumerate(ids):
        _rgb(root / "images" / name, value=i)
    (root / "labels.json").write_text(json.dumps(labels or {k: i % 2 for i, k in enumerate(ids)}))
    if splits is not None:
        (root / "splits.json").write_text(json.dumps(splits))
    return ids


def _run_helper(module: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PYTHON, "-m", module, *args],
        check=True,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )


# ---------------------------------------------------------------------------
# 1. ChestXray14 multilabel
# ---------------------------------------------------------------------------


def test_chestxray14_helper_and_dataset_are_multilabel(tmp_path: Path):
    from glovita.datasets.chestxray14 import FINDINGS

    rows = ["Image Index,Finding Labels,Patient ID"]
    combos = ["No Finding", "Effusion|Atelectasis", "Cardiomegaly", "Hernia|Mass|Nodule", "Pneumothorax"]
    for p in range(60):
        for k in range(2):
            name = f"{p:08d}_{k:03d}.png"
            rows.append(f"{name},{combos[(p + k) % len(combos)]},{p}")
            (tmp_path / "images").mkdir(exist_ok=True)
            Image.fromarray(np.zeros((8, 8), np.uint8)).save(tmp_path / "images" / name)
    (tmp_path / "Data_Entry_2017_v2020.csv").write_text("\n".join(rows) + "\n")
    _run_helper("glovita.datasets.helpers.chestxray14_split", "--root", str(tmp_path))

    labels = json.loads((tmp_path / "labels.json").read_text())
    assert labels["00000000_000.png"] == [0] * 14  # No Finding
    second = labels["00000000_001.png"]  # Effusion|Atelectasis
    assert [FINDINGS[i] for i, v in enumerate(second) if v] == ["Atelectasis", "Effusion"]
    splits = json.loads((tmp_path / "splits.json").read_text())
    patients = {s: {i.split("_")[0] for i in ids} for s, ids in splits.items()}
    assert patients["train"].isdisjoint(patients["val"]) and patients["train"].isdisjoint(patients["test"])

    cfg = ChestXRay14Config(data_root_dir=tmp_path, augmentation={"train_policy": "default_2d_2", "test_policy": "shared_default_2d", "image_size": 8, "resize_size": 8})
    assert cfg.num_classes == 14 and cfg.subtask == "multilabel" and cfg.data_fraction is None
    train_loader, val_loader, test_loader = build_dataloaders(cfg, LOADING)
    x, y = next(iter(train_loader))
    assert y.shape == (2, 14) and y.dtype == torch.int64
    assert train_loader.dataset.labels.shape[1] == 14
    torch.nn.BCEWithLogitsLoss()(torch.zeros(2, 14), y.float())
    assert test_loader is not None


def test_chestxray14_rejects_old_single_label_files(tmp_path: Path):
    from glovita.datasets.chestxray14 import ChestXray14Data

    _flat_image_dataset(tmp_path, n=2, splits={"train": ["i0.png"], "val": ["i1.png"]})
    with pytest.raises(ValueError, match="multi-hot"):
        ChestXray14Data(tmp_path, "train")


# ---------------------------------------------------------------------------
# 2./13. folds
# ---------------------------------------------------------------------------


def test_select_fold_layouts():
    single = {"train": ["a"], "val": ["b"]}
    assert select_fold(single, None) == single
    assert select_fold(single, "0") == single
    with pytest.raises(ValueError, match="has no folds"):
        select_fold(single, "1")

    folds = [{"train": ["a"], "val": ["b"]}, {"train": ["b"], "val": ["a"]}]
    assert select_fold(folds, "1") == folds[1]
    assert select_fold(folds, 0) == folds[0]
    assert select_fold(folds[:1], None) == folds[0]
    for bad in (None, "-1", "2", "x"):
        with pytest.raises(ValueError):
            select_fold(folds, bad)

    keyed = {"0": folds[0], "1": folds[1]}
    assert select_fold(keyed, "1") == folds[1]
    with pytest.raises(ValueError, match="set data.fold"):
        select_fold(keyed, None)
    with pytest.raises(ValueError, match="not a fold"):
        select_fold(keyed, "7")

    check_no_folds(None, "x")
    check_no_folds("0", "x")
    with pytest.raises(ValueError, match="no cross-validation folds"):
        check_no_folds("2", "CIFAR-10")


def test_split_file_datasets_honour_fold(tmp_path: Path):
    ids = _flat_image_dataset(tmp_path)
    folds = [
        {"train": ids[:4], "val": ids[4:6], "test": ids[6:]},
        {"train": ids[2:6], "val": ids[:2], "test": ids[6:]},
    ]
    (tmp_path / "splits.json").write_text(json.dumps(folds))
    for fold, expected in (("0", ids[4:6]), ("1", ids[:2])):
        cfg = PCamConfig(data_root_dir=tmp_path, fold=fold)
        _, val_loader, _ = build_dataloaders(cfg, LOADING)
        assert [p.name for p in val_loader.dataset.img_paths] == expected
    with pytest.raises(ValueError, match="2 folds"):
        build_dataloaders(PCamConfig(data_root_dir=tmp_path), LOADING)
    with pytest.raises(ValueError, match="out of range"):
        build_dataloaders(PCamConfig(data_root_dir=tmp_path, fold="5"), LOADING)


def test_generic_image_and_3d_honour_fold(tmp_path: Path):
    image_root = tmp_path / "img"
    ids = _flat_image_dataset(image_root)
    (image_root / "splits.json").write_text(json.dumps({"0": {"train": ids[:4], "val": ids[4:]}, "1": {"train": ids[4:], "val": ids[:4]}}))
    ds = GenericImageDataset(image_root, "val", fold="1")
    assert ds.case_ids == ["i0", "i1", "i2", "i3"]

    subdirs = tmp_path / "sub"
    _rgb(subdirs / "images" / "train" / "a" / "x.png")
    with pytest.raises(ValueError, match="no cross-validation folds"):
        GenericImageDataset(subdirs, "train", split_source="subdirs", label_source="folder", fold="1")

    root3d = tmp_path / "vol"
    (root3d / "images").mkdir(parents=True)
    for c in ("a", "b", "c"):
        Blosc2IO.save(np.zeros((1, 4, 4, 4), np.float32), str(root3d / "images" / f"{c}.b2nd"))
    (root3d / "labels.json").write_text(json.dumps({"a": 0, "b": 1, "c": 0}))
    (root3d / "splits.json").write_text(json.dumps({"train": ["a", "b"], "val": ["c"]}))
    with pytest.raises(ValueError, match="has no folds"):
        Generic3DDataset(root3d, "train", fold="3")
    (root3d / "splits.json").write_text(json.dumps([{"train": ["a", "b"], "val": ["c"]}, {"train": ["b", "c"], "val": ["a"]}]))
    assert Generic3DDataset(root3d, "val", fold="1").case_ids == ["a"]
    with pytest.raises(ValueError):
        Generic3DDataset(root3d, "val", fold=None)
    with pytest.raises(ValueError):
        Generic3DDataset(root3d, "val", fold="-1")


def _write_features(path: Path, n: int = 6, dim: int = 3, num_classes: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["features"] = np.random.default_rng(0).normal(size=(n, dim)).astype(np.float32)
        f["labels"] = np.arange(n) % num_classes


def test_precomputed_features_fold_placeholder_and_missing_test(tmp_path: Path):
    for k in (0, 1):
        _write_features(tmp_path / f"fold_{k}" / "train.h5", n=6 + k)
        _write_features(tmp_path / f"fold_{k}" / "val.h5")
    cfg = PrecomputedFeaturesConfig(
        data_root_dir=tmp_path,
        num_classes=2,
        fold="1",
        train_features_file=tmp_path / "fold_{fold}" / "train.h5",
        val_features_file=tmp_path / "fold_{fold}" / "val.h5",
    )
    train_loader, _, test_loader = build_dataloaders(cfg, LOADING)
    assert len(train_loader.dataset) == 7
    assert test_loader is None
    with pytest.raises(ValueError, match="contain '\\{fold\\}'"):
        build_dataloaders(cfg.model_copy(update={"fold": None}), LOADING)
    plain = cfg.model_copy(update={"train_features_file": tmp_path / "fold_0" / "train.h5", "val_features_file": tmp_path / "fold_0" / "val.h5"})
    with pytest.raises(ValueError, match="no cross-validation folds"):
        build_dataloaders(plain, LOADING)
    build_dataloaders(plain.model_copy(update={"fold": "0"}), LOADING)


# ---------------------------------------------------------------------------
# 3. image bit depth and channels
# ---------------------------------------------------------------------------


def test_load_image_keeps_bit_depth_and_channels(tmp_path: Path):
    import tifffile

    eight = tmp_path / "rgb.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (5, 6, 3), dtype=np.uint8)).save(eight)
    img = load_image(eight)
    assert isinstance(img, Image.Image) and img.mode == "RGB"
    assert np.array_equal(np.asarray(img), np.asarray(Image.open(eight).convert("RGB")))

    sixteen = tmp_path / "g16.png"
    raw = np.array([[0, 1000], [30000, 65535]], dtype=np.uint16)
    Image.fromarray(raw).save(sixteen)
    rgb = np.asarray(load_image(sixteen))
    assert rgb.shape == (2, 2, 3) and rgb.dtype == np.uint8
    assert rgb[..., 0].tolist() == [[0, 4], [117, 255]]  # rescaled, not clipped at 255
    native = load_image(sixteen, "native")
    assert native.dtype == np.float32 and native.shape == (2, 2, 1)
    np.testing.assert_allclose(native[..., 0], raw / 65535 * 255, rtol=1e-5)
    np.testing.assert_allclose(load_image(sixteen, "native", "raw")[..., 0], raw)
    minmax = load_image(sixteen, "native", "minmax")
    assert minmax.min() == 0 and minmax.max() == 255

    multi = tmp_path / "five.tif"
    data = np.random.default_rng(0).integers(0, 4096, (5, 7, 9), dtype=np.uint16)  # (C, H, W)
    tifffile.imwrite(multi, data, photometric="minisblack", planarconfig="separate")
    arr = load_image(multi, "native", "raw")
    assert arr.shape == (7, 9, 5)
    np.testing.assert_array_equal(arr, np.moveaxis(data, 0, -1))
    with pytest.raises(ValueError, match="5 channels"):
        load_image(multi)

    float_tif = tmp_path / "float.tif"
    tifffile.imwrite(float_tif, np.array([[-3.5, 1000.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="outside"):
        load_image(float_tif)
    assert load_image(float_tif, "native")[0, 0, 0] == pytest.approx(-3.5)


def test_generic_image_dataset_native_channels(tmp_path: Path):
    import tifffile

    (tmp_path / "images").mkdir()
    tifffile.imwrite(tmp_path / "images" / "a.tif", np.full((4, 4, 4), 1000, np.uint16), photometric="minisblack", planarconfig="contig")
    (tmp_path / "splits.json").write_text(json.dumps({"train": ["a"], "val": ["a"]}))
    (tmp_path / "labels.json").write_text(json.dumps({"a": 1}))
    ds = GenericImageDataset(tmp_path, "train", channels="native", intensity="raw")
    x, y = ds[0]
    assert x.shape == (4, 4, 4) and float(x.max()) == 1000.0 and y == 1
    with pytest.raises(ValueError):
        GenericImageDatasetConfig(data_root_dir=tmp_path, num_classes=2, intensity="raw")


# ---------------------------------------------------------------------------
# 4./5. missing test split -> None, dataset_kwargs.split_file
# ---------------------------------------------------------------------------


def test_missing_test_split_is_none_and_split_file_override(tmp_path: Path):
    ids = _flat_image_dataset(tmp_path, splits=None)
    (tmp_path / "splits.json").write_text(json.dumps({"train": ids[:4], "val": ids[4:]}))
    (tmp_path / "splits_alt.json").write_text(json.dumps({"train": ids[:2], "val": ids[2:4], "test": ids[4:]}))

    _, _, test_loader = build_dataloaders(PCamConfig(data_root_dir=tmp_path), LOADING)
    assert test_loader is None
    _, _, test_loader = build_dataloaders(GenericImageDatasetConfig(data_root_dir=tmp_path, num_classes=2), LOADING)
    assert test_loader is None

    cfg = PCamConfig(data_root_dir=tmp_path, dataset_kwargs={"split_file": "splits_alt.json"})
    train_loader, val_loader, test_loader = build_dataloaders(cfg, LOADING)
    assert [p.name for p in train_loader.dataset.img_paths] == ids[:2]
    assert [p.name for p in test_loader.dataset.img_paths] == ids[4:]
    assert test_loader.dataset is not val_loader.dataset


# ---------------------------------------------------------------------------
# 6. data_fraction
# ---------------------------------------------------------------------------


def test_data_fraction_falls_back_to_random_and_keeps_one_sample():
    rng = np.random.default_rng(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert len(_maybe_apply_fraction(_Labels(rng.normal(size=200).astype(np.float32)), 0.5, True)) == 100
        assert len(_maybe_apply_fraction(_Labels(rng.integers(0, 2, (200, 14))), 0.1, True)) == 20
        assert len(_maybe_apply_fraction(_Labels([0] * 50 + [1] * 49 + [2]), 0.5, True)) == 50
        assert len(_maybe_apply_fraction(_Labels(np.repeat(np.arange(100), 5)), 0.1, True)) == 50
    assert len(caught) == 4 and all("at random" in str(w.message) for w in caught)
    assert len(_maybe_apply_fraction(_Labels([0] * 5), 0.1, False)) == 1

    labels = np.repeat(np.arange(4), 25)
    subset = _maybe_apply_fraction(_Labels(labels), 0.4, True)
    assert np.bincount(labels[subset.indices]).tolist() == [10, 10, 10, 10]


def test_data_fraction_defaults_to_full_data():
    from glovita.configs import data as data_configs

    for name in ("ImagenetConfig", "PCamConfig", "RxRx1Config", "NeuDetConfig", "ZooScanNetConfig", "AIDConfig",
                 "ChestXRay14Config", "RESISC45Config", "Flowers102Config", "FGVCAircraftConfig", "DiabeticRetinaConfig"):
        assert getattr(data_configs, name).model_fields["data_fraction"].default is None, name


# ---------------------------------------------------------------------------
# 7. generic 3D dtype / channel axis
# ---------------------------------------------------------------------------


def test_generic_3d_returns_float_and_adds_channel_axis(tmp_path: Path):
    (tmp_path / "images").mkdir()
    Blosc2IO.save(np.ones((4, 4, 4), np.int16), str(tmp_path / "images" / "a.b2nd"))
    Blosc2IO.save(np.ones((2, 4, 4, 4), np.float16), str(tmp_path / "images" / "b.b2nd"))
    Blosc2IO.save(np.ones((1, 1, 4, 4, 4), np.float32), str(tmp_path / "images" / "c.b2nd"))
    (tmp_path / "labels.json").write_text(json.dumps({"a": 0, "b": 1, "c": 0}))
    (tmp_path / "splits.json").write_text(json.dumps({"train": ["a", "b", "c"], "val": ["a"]}))
    ds = Generic3DDataset(tmp_path, "train")
    a, b = ds[0][0], ds[1][0]
    assert a.dtype == b.dtype == torch.float32
    assert a.shape == (1, 4, 4, 4) and b.shape == (2, 4, 4, 4)
    with pytest.raises(ValueError, match="channel-first"):
        ds[2]


# ---------------------------------------------------------------------------
# 8./9. generic image labels and folder discovery
# ---------------------------------------------------------------------------


def test_generic_image_string_and_numeric_labels(tmp_path: Path):
    _rgb(tmp_path / "images" / "a.jpg")
    _rgb(tmp_path / "images" / "b.jpg")
    _rgb(tmp_path / "images" / "c.jpg")
    (tmp_path / "splits.json").write_text(json.dumps({"train": ["a.jpg", "b.jpg"], "val": ["c.jpg"]}))
    (tmp_path / "labels.csv").write_text("path,label\na.jpg,dog\nb.jpg,cat\nc.jpg,cat\n")
    csv_kwargs = {"label_source": "csv", "labels_file": "labels.csv"}
    assert GenericImageDataset(tmp_path, "train", **csv_kwargs).labels.tolist() == [1, 0]  # sorted names
    assert GenericImageDataset(tmp_path, "train", class_names=["dog", "cat"], **csv_kwargs).labels.tolist() == [0, 1]

    (tmp_path / "labels.csv").write_text("path,label\na.jpg,1.0\nb.jpg, 2\nc.jpg,0\n")
    assert GenericImageDataset(tmp_path, "train", **csv_kwargs).labels.tolist() == [1, 2]
    (tmp_path / "labels.csv").write_text("path,label\na.jpg,1.5\nb.jpg,2\nc.jpg,0\n")
    with pytest.raises(ValueError, match="integer class index"):
        GenericImageDataset(tmp_path, "train", **csv_kwargs)

    (tmp_path / "labels.json").write_text(json.dumps({"a.jpg": "cat", "b.jpg": "dog", "c.jpg": "cat"}))
    ds = GenericImageDataset(tmp_path, "train", class_names=["cat", "dog"])
    assert ds.labels.tolist() == [0, 1]
    assert ds.case_ids == ["a", "b"]


def test_folder_discovery_matches_per_sample_labels(tmp_path: Path):
    for c in ("cat", "dog"):
        _rgb(tmp_path / "images" / c / f"{c}_001.jpg")
    for ids in (["images/cat/cat_001.jpg", "images/dog/dog_001.jpg"], ["cat/cat_001.jpg", "dog/dog_001.jpg"]):
        (tmp_path / "splits.json").write_text(json.dumps({"train": ids, "val": ids[1:]}))
        ds = GenericImageDataset(tmp_path, "train", label_source="folder")
        assert ds.class_to_idx == {"cat": 0, "dog": 1}
        assert ds.labels.tolist() == [0, 1]
        assert ds.case_ids == ["cat/cat_001", "dog/dog_001"]

    flat = tmp_path / "flat"
    _rgb(flat / "images" / "x.jpg")
    (flat / "splits.json").write_text(json.dumps({"train": ["x.jpg"], "val": ["x.jpg"]}))
    with pytest.raises(ValueError, match="class directory"):
        GenericImageDataset(flat, "train", label_source="folder")


# ---------------------------------------------------------------------------
# 14. num_classes validation
# ---------------------------------------------------------------------------


def test_labels_are_checked_against_num_classes(tmp_path: Path):
    ids = _flat_image_dataset(tmp_path, labels=None, splits=None)
    (tmp_path / "labels.json").write_text(json.dumps({k: i for i, k in enumerate(ids)}))  # 8 classes
    (tmp_path / "splits.json").write_text(json.dumps({"train": ids, "val": ids[:2]}))
    with pytest.raises(ValueError, match="num_classes=2"):
        build_dataloaders(PCamConfig(data_root_dir=tmp_path), LOADING)
    with pytest.raises(ValueError, match="num_classes=20"):
        (tmp_path / "labels.json").write_text(json.dumps({k: 20 + i for i, k in enumerate(ids)}))
        build_dataloaders(ZooScanNetConfig(data_root_dir=tmp_path), LOADING)

    folder = tmp_path / "folder"
    for c in ("a", "b", "c"):
        _rgb(folder / "images" / "train" / c / "x.png")
        _rgb(folder / "images" / "val" / c / "x.png")
    cfg = GenericImageDatasetConfig(data_root_dir=folder, num_classes=2, split_source="subdirs", label_source="folder")
    with pytest.raises(ValueError, match="num_classes=2"):
        build_dataloaders(cfg, LOADING)


# ---------------------------------------------------------------------------
# 15. precomputed preload copies
# ---------------------------------------------------------------------------


def test_preloaded_features_are_copies(tmp_path: Path):
    _write_features(tmp_path / "f.h5")
    ds = PrecomputedFeaturesDataset(tmp_path / "f.h5", preload=True)
    before = ds._features[0].copy()
    x, _ = ds[0]
    x += 100
    np.testing.assert_array_equal(ds._features[0], before)


# ---------------------------------------------------------------------------
# sampler
# ---------------------------------------------------------------------------


def test_class_balanced_sampler():
    labels = np.array([0] * 8 + [1] * 2)
    weights = _class_balanced_weights(_Labels(labels))
    assert torch.allclose(weights[:8], torch.full((8,), 1 / 8, dtype=torch.double))
    assert torch.allclose(weights[8:], torch.full((2,), 1 / 2, dtype=torch.double))

    loader = _build_train_loader(DataloadingConfig(num_workers=0, batch_size=4, sampler="class_balanced"), _Labels(labels))
    assert isinstance(loader.sampler, WeightedRandomSampler)
    torch.manual_seed(0)
    drawn = np.concatenate([labels[list(loader.sampler)] for _ in range(200)])
    assert abs(drawn.mean() - 0.5) < 0.05

    multilabel = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0]])
    w = _class_balanced_weights(_Labels(multilabel)).numpy()
    np.testing.assert_allclose(w, [0.25, 0.25, 0.25, 1.0, 1.0])

    with pytest.raises(ValueError, match="regression"):
        _class_balanced_weights(_Labels(np.linspace(0, 1, 5).astype(np.float32)))

    accelerate = pytest.importorskip("accelerate")
    prepared = accelerate.Accelerator(cpu=True).prepare(loader)
    assert sum(len(y) for _, y in prepared) == len(labels)


def test_class_balanced_sampler_through_build_dataloaders(tmp_path: Path):
    ids = _flat_image_dataset(tmp_path, splits=None)
    (tmp_path / "splits.json").write_text(json.dumps({"train": ids, "val": ids[:2]}))
    train_loader, _, _ = build_dataloaders(
        PCamConfig(data_root_dir=tmp_path, data_fraction=0.5),
        DataloadingConfig(num_workers=0, batch_size=2, sampler="class_balanced"),
    )
    assert isinstance(train_loader.sampler, WeightedRandomSampler)
    assert len(train_loader.sampler.weights) == len(train_loader.dataset) == 4


# ---------------------------------------------------------------------------
# 10.-12. helpers
# ---------------------------------------------------------------------------


def test_pcam_helper_keeps_official_splits_and_skip_extraction(tmp_path: Path):
    pcam = tmp_path / "pcamv1"
    pcam.mkdir()
    sizes = {"train": 6, "valid": 3, "test": 4}
    for prefix, n in sizes.items():
        with h5py.File(pcam / f"camelyonpatch_level_2_split_{prefix}_x.h5", "w") as f:
            f["x"] = np.zeros((n, 4, 4, 3), np.uint8)
        with h5py.File(pcam / f"camelyonpatch_level_2_split_{prefix}_y.h5", "w") as f:
            f["y"] = (np.arange(n) % 2).reshape(n, 1, 1, 1).astype(np.uint8)
    _run_helper("glovita.datasets.helpers.pcam_split", "--root", str(tmp_path))
    splits = json.loads((tmp_path / "splits.json").read_text())
    assert {k: len(v) for k, v in splits.items()} == {"train": 6, "val": 3, "test": 4}
    assert all(i.startswith("valid_") for i in splits["val"]) and all(i.startswith("test_") for i in splits["test"])
    labels = json.loads((tmp_path / "labels.json").read_text())
    assert len(labels) == 13

    (tmp_path / "splits.json").unlink()
    _run_helper("glovita.datasets.helpers.pcam_split", "--root", str(tmp_path), "--skip_extraction")
    assert json.loads((tmp_path / "splits.json").read_text()) == splits
    assert json.loads((tmp_path / "labels.json").read_text()) == labels

    for prefix in sizes:  # without the y files the previous labels.json is used
        (pcam / f"camelyonpatch_level_2_split_{prefix}_y.h5").unlink()
    _run_helper("glovita.datasets.helpers.pcam_split", "--root", str(tmp_path), "--skip_extraction")
    assert json.loads((tmp_path / "labels.json").read_text()) == labels


def test_rxrx1_helper_splits_by_experiment_and_drops_unseen_test_sirnas(tmp_path: Path):
    rows = ["site_id,experiment,dataset,sirna_id"]
    for exp in ("HEPG2-01", "HEPG2-02", "RPE-01", "U2OS-01"):
        for well, sirna in (("B02", 1), ("B03", 2), ("B04", 3)):
            for site in (1, 2):
                rows.append(f"{exp}_1_{well}_{site},{exp},train,{sirna}")
    for well, sirna in (("B02", 1), ("B03", 99)):
        rows.append(f"HUVEC-01_1_{well}_1,HUVEC-01,test,{sirna}")
    (tmp_path / "metadata.csv").write_text("\n".join(rows) + "\n")
    _run_helper("glovita.datasets.helpers.rxrx1_split", "--root", str(tmp_path))
    splits = json.loads((tmp_path / "splits.json").read_text())
    labels = json.loads((tmp_path / "labels.json").read_text())
    experiment = lambda site: site.split("_")[0]  # noqa: E731
    assert {experiment(s) for s in splits["train"]}.isdisjoint({experiment(s) for s in splits["val"]})
    assert splits["test"] == ["HUVEC-01_1_B02_1"]
    assert min(labels.values()) >= 0 and "HUVEC-01_1_B03_1" not in labels


def test_derive_3d_filters_labels_and_splits_to_cases_with_output(tmp_path: Path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "images").mkdir(parents=True)
    for c in ("a", "b", "c"):
        Blosc2IO.save(np.random.default_rng(0).random((1, 6, 6, 6)).astype(np.float32), str(src / "images" / f"{c}.b2nd"))
    labels = {"a": 0, "b": 1, "c": 0, "missing": 1}
    (src / "labels.json").write_text(json.dumps(labels))
    (src / "splits.json").write_text(json.dumps([{"train": ["a", "missing"], "val": ["b", "c"], "test": ["c"]}]))
    (src / "dataset.json").write_text(json.dumps({"num_classes": 2, "subtask": "multiclass", "num_cases": 4}))
    script = SRC / "glovita" / "datasets" / "preprocessing_scripts" / "derive_3d_datasets.py"
    subprocess.run(
        [PYTHON, str(script), "resize", "--src", str(src), "--dst", str(dst), "--target_shape", "4", "4", "4",
         "--num_workers", "1", "--case_ids", "a", "b", "missing"],
        check=True,
        capture_output=True,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert json.loads((dst / "labels.json").read_text()) == {"a": 0, "b": 1}
    assert json.loads((dst / "splits.json").read_text()) == [{"train": ["a"], "val": ["b"], "test": []}]
    assert json.loads((dst / "dataset.json").read_text())["num_cases"] == 2


def test_generic_3d_config_builds_with_fold(tmp_path: Path):
    (tmp_path / "images").mkdir()
    for c in ("a", "b", "c", "d"):
        Blosc2IO.save(np.zeros((1, 4, 4, 4), np.float32), str(tmp_path / "images" / f"{c}.b2nd"))
    (tmp_path / "labels.json").write_text(json.dumps({"a": 0, "b": 1, "c": 0, "d": 5}))
    (tmp_path / "dataset.json").write_text(json.dumps({"num_classes": 2, "subtask": "multiclass"}))
    (tmp_path / "splits.json").write_text(json.dumps([{"train": ["a", "b"], "val": ["c"]}, {"train": ["a", "d"], "val": ["b"]}]))
    cfg = Generic3dDatasetConfig(data_root_dir=tmp_path, fold="0", augmentation={"train_policy": "default_nnfoundation", "test_policy": "default_nnfoundation", "patch_size": (4, 4, 4)})
    _, _, test_loader = build_dataloaders(cfg, LOADING)
    assert test_loader is None
    with pytest.raises(ValueError, match="num_classes=2"):
        build_dataloaders(cfg.model_copy(update={"fold": "1"}), LOADING)


# ---------------------------------------------------------------------------
# follow-ups: train_uses_test_policy, precomputed label kinds
# ---------------------------------------------------------------------------


def test_train_uses_test_policy_gives_train_the_test_transform(tmp_path: Path):
    from glovita.configs.augmentation import AugmentationConfig
    from glovita.datasets.factory import resolve_augmentation_config

    if "train_uses_test_policy" not in AugmentationConfig.model_fields:
        pytest.skip("AugmentationConfig has no train_uses_test_policy")
    ids = _flat_image_dataset(tmp_path, splits=None)
    (tmp_path / "splits.json").write_text(json.dumps({"train": ids, "val": ids[:2]}))
    aug = {"train_policy": "default_2d_5", "test_policy": "shared_default_2d", "image_size": 8, "resize_size": 8}
    cfg = GenericImageDatasetConfig(data_root_dir=tmp_path, num_classes=2, augmentation={**aug, "train_uses_test_policy": True})
    train_loader, val_loader, _ = build_dataloaders(cfg, LOADING)
    train, val = train_loader.dataset, val_loader.dataset
    assert torch.equal(train[0][0], val[0][0])  # same image, same deterministic test transform
    assert torch.equal(train[0][0], train[0][0])
    logged = resolve_augmentation_config(cfg)
    assert logged["train_policy"] == logged["test_policy"] and logged["train_uses_test_policy"]


def _write_bags(path: Path, labels: np.ndarray, lengths=(2, 3, 1, 4)) -> None:
    with h5py.File(path, "w") as f:
        f["features"] = np.random.default_rng(0).normal(size=(sum(lengths), 3)).astype(np.float32)
        f["bag_lengths"] = np.asarray(lengths)
        f["labels"] = labels


@pytest.mark.parametrize("preload", [False, True])
def test_precomputed_labels_keep_their_kind(tmp_path: Path, preload: bool):
    from glovita.datasets.factory import _bag_collate_fn

    regression = np.array([0.25, 1.5, -2.0, 3.75], dtype=np.float64)
    _write_bags(tmp_path / "reg.h5", regression)
    ds = PrecomputedFeaturesDataset(tmp_path / "reg.h5", preload=preload)
    assert ds.labels.dtype == np.float32 and ds[1][1].dtype == torch.float32 and float(ds[1][1]) == 1.5
    _, y = _bag_collate_fn([ds[i] for i in range(4)])
    assert y.dtype == torch.float32 and y.tolist() == [0.25, 1.5, -2.0, 3.75]

    multihot = np.array([[1, 0, 1], [0, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=np.int64)
    _write_bags(tmp_path / "ml.h5", multihot)
    ds = PrecomputedFeaturesDataset(tmp_path / "ml.h5", preload=preload)
    assert ds[0][1].tolist() == [1, 0, 1] and ds[0][1].dtype == torch.int64
    x, y = _bag_collate_fn([ds[i] for i in range(4)])
    assert y.shape == (4, 3) and torch.equal(y, torch.from_numpy(multihot)) and x["features"].shape == (4, 4, 3)

    _write_bags(tmp_path / "cls.h5", np.array([0, 1, 0, 1]))
    _, y = _bag_collate_fn([PrecomputedFeaturesDataset(tmp_path / "cls.h5", preload=preload)[i] for i in range(4)])
    assert y.dtype == torch.int64 and y.tolist() == [0, 1, 0, 1]


def test_precomputed_config_regression_and_multilabel(tmp_path: Path):
    _write_bags(tmp_path / "reg.h5", np.array([0.5, 1.5, 2.5, 3.5]))
    cfg = PrecomputedFeaturesConfig(
        data_root_dir=tmp_path, num_classes=1, task="Regression", subtask="regression",
        train_features_file=tmp_path / "reg.h5", val_features_file=tmp_path / "reg.h5",
    )
    train_loader, _, _ = build_dataloaders(cfg, LOADING)
    _, y = next(iter(train_loader))
    assert y.dtype == torch.float32
    with pytest.raises(ValueError, match="Regression"):
        build_dataloaders(cfg.model_copy(update={"task": "Classification", "subtask": "multiclass", "num_classes": 4}), LOADING)
    with pytest.raises(ValueError):
        PrecomputedFeaturesConfig(data_root_dir=tmp_path, num_classes=1, task="Regression", subtask="multiclass",
                                  train_features_file=tmp_path / "reg.h5", val_features_file=tmp_path / "reg.h5")

    _write_bags(tmp_path / "ml.h5", np.array([[1, 0, 1], [0, 0, 0], [0, 1, 0], [1, 1, 1]]))
    ml = PrecomputedFeaturesConfig(
        data_root_dir=tmp_path, num_classes=3, subtask="multilabel",
        train_features_file=tmp_path / "ml.h5", val_features_file=tmp_path / "ml.h5",
    )
    train_loader, _, _ = build_dataloaders(ml, DataloadingConfig(num_workers=0, batch_size=2, sampler="class_balanced"))
    _, y = next(iter(train_loader))
    assert y.shape == (2, 3)
    with pytest.raises(ValueError, match="num_classes=4"):
        build_dataloaders(ml.model_copy(update={"num_classes": 4}), LOADING)

    _write_bags(tmp_path / "fl.h5", np.array([0.0, 1.0, 1.0, 0.0]))  # integral float class labels are accepted
    cls = ml.model_copy(update={"subtask": "multiclass", "num_classes": 2, "train_features_file": tmp_path / "fl.h5", "val_features_file": tmp_path / "fl.h5"})
    train_loader, _, _ = build_dataloaders(cls, LOADING)
    assert train_loader.dataset.labels.dtype == np.int64


def test_encoder_default_tags_survive_and_chestxray14_policy(tmp_path: Path):
    from glovita.augmentation.policies.metadata import mark_encoder_default
    from glovita.datasets.factory import _resolve_augmentation_kwargs

    assert ChestXRay14Config(data_root_dir=tmp_path).augmentation.train_policy == "dataset_specific"
    tagged = {"image_size": mark_encoder_default(224), "mean": mark_encoder_default((0.5, 0.5, 0.5))}
    cfg = GenericImageDatasetConfig(data_root_dir=tmp_path, num_classes=2, augmentation={"train_policy": "default_2d_2", "test_policy": "shared_default_2d", "resize_size": 9})
    kwargs = _resolve_augmentation_kwargs(cfg, tagged)
    assert kwargs["image_size"] is tagged["image_size"] and kwargs["mean"] is tagged["mean"]
    assert kwargs["resize_size"] == 9


def _anisotropic_3d_dataset(root: Path, dataset_json: dict, case_spacing=None):
    (root / "images").mkdir(parents=True)
    for c in ("a", "b", "c"):
        meta = {"spacing": case_spacing} if case_spacing is not None else None
        Blosc2IO.save(np.zeros((1, 8, 16, 16), np.float32), str(root / "images" / f"{c}.b2nd"), metadata=meta)
    (root / "labels.json").write_text(json.dumps({"a": 0, "b": 1, "c": 0}))
    (root / "dataset.json").write_text(json.dumps({"num_classes": 2, "subtask": "multiclass", **dataset_json}))
    (root / "splits.json").write_text(json.dumps({"train": ["a", "b"], "val": ["c"]}))
    return Generic3dDatasetConfig(
        data_root_dir=root,
        augmentation={"train_policy": "default_nnunet", "test_policy": "shared_default_3d", "patch_size": (8, 16, 16)},
    )


def _train_rotation_axes(cfg):
    from glovita.datasets.factory import _build_transforms

    train, _ = _build_transforms(cfg, None)
    spatial = [t for t in train.transform.transforms if type(t).__name__ == "SpatialTransform"]
    if not spatial:
        spatial = [t.transform for t in train.transform.transforms if type(getattr(t, "transform", None)).__name__ == "SpatialTransform"]
    rotation = spatial[0].rotation
    if isinstance(rotation, tuple):  # a plain angle range: every axis
        return (0, 1, 2)
    return tuple(d for d in range(3) if rotation(dim=d) != 0.0)


@pytest.mark.parametrize("dataset_json, case_spacing", [
    ({"spacing": [3.0, 0.7, 0.7]}, None),
    ({"spacing": "per case, see cases.csv", "median_spacing": [3.0, 0.7, 0.7]}, None),
    ({"spacing": "per case"}, [3.0, 0.7, 0.7]),  # median of the per-case metadata
])
def test_generic_3d_spacing_reaches_the_train_policy(tmp_path: Path, dataset_json, case_spacing):
    from glovita.datasets.factory import resolve_augmentation_config
    from glovita.datasets.generic_3d_dataset import dataset_spacing

    dataset_spacing.cache_clear()
    cfg = _anisotropic_3d_dataset(tmp_path, dataset_json, case_spacing)
    assert tuple(resolve_augmentation_config(cfg)["kwargs"]["spacing"]) == (3.0, 0.7, 0.7)
    assert _train_rotation_axes(cfg) == (0,)  # rotate in-plane only (around the low-resolution axis)
    build_dataloaders(cfg, LOADING)  # the test policy ignores the spacing default without warnings or errors

    # an explicit train_kwargs spacing wins
    explicit = cfg.model_copy(update={"augmentation": cfg.augmentation.model_copy(update={"train_kwargs": {"spacing": [1.0, 1.0, 1.0]}})})
    assert _train_rotation_axes(explicit) == (0, 1, 2)


def test_generic_3d_without_spacing_keeps_patch_rule(tmp_path: Path):
    from glovita.datasets.factory import resolve_augmentation_config
    from glovita.datasets.generic_3d_dataset import dataset_spacing

    dataset_spacing.cache_clear()
    cfg = _anisotropic_3d_dataset(tmp_path, {})
    assert "spacing" not in resolve_augmentation_config(cfg)["kwargs"]
