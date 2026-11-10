"""Extract MIL bags from 3D volumes: one encoder feature per sliding-window patch, one bag per case.

Works on a generic_3d_dataset root (images/<case>.b2nd, labels.json, splits.json) and a frozen
nnFoundation encoder. Each volume is tiled with patches of the encoder input shape (nnU-Net style
sliding window with `overlap`), patches with too little body are skipped, and the pooled encoder
features are stored per case. The `merge` stage writes variable-size bag HDF5 files that the
`precomputed_features` dataset reads directly:

    output_dir/
      cases/<case>.npz                 per-case features / coords (resumable, shardable)
      bags_all.h5                      all cases: features, bag_ptr, labels, case_ids, coords, fg_frac
      test.h5                          test split (if splits.json has one)
      fold_<k>/train.h5, fold_<k>/val.h5
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from glovita.configs.cli import parse_cli
from glovita.configs.model import nnFoundationEncoderConfig
from glovita.datasets.blosc2io import Blosc2IO
from glovita.models.factory import build_encoder
from glovita.models.preprocessing import resolve_encoder_preprocessing_defaults


class ExtractBagsConfig(BaseModel):
    """Sliding-window MIL bag extraction for 3D volumes."""

    data_root_dir: Path = Field(description="generic_3d_dataset root with images/, labels.json and splits.json.")
    output_dir: Path = Field(description="Directory for per-case features and the merged bag HDF5 files.")
    encoder: nnFoundationEncoderConfig = Field(description="Frozen nnFoundation encoder used for the patch features.")
    stage: Literal["all", "extract", "merge"] = Field(
        default="all",
        description="extract: per-case features only; merge: write the HDF5 bag files; all: both (merge only when num_shards == 1).",
    )
    images_dir: str = Field(default="images", description="Image folder inside data_root_dir.")
    patch_size: tuple[int, int, int] | None = Field(
        default=None, description="Patch size. Defaults to the encoder input shape (the plan's recommended downstream patch size)."
    )
    overlap: float = Field(default=0.5, ge=0.0, lt=1.0, description="Overlap between neighbouring patches (0 = tiling).")
    min_foreground_fraction: float = Field(
        default=0.01, ge=0.0, le=1.0, description="Skip patches with a smaller fraction of foreground (body) voxels."
    )
    foreground_hu: float = Field(
        default=-500.0,
        description="Foreground threshold in HU. Converted per case with zscore_mean/zscore_std from cases.csv; without those columns no patch is skipped.",
    )
    batch_size: int = Field(default=4, ge=1, description="Patches per encoder forward pass.")
    precision: Literal["bf16", "fp16", "fp32"] = Field(default="bf16", description="Autocast precision of the encoder.")
    num_workers: int = Field(default=2, ge=0, description="Dataloader workers (volume loading).")
    num_shards: int = Field(default=1, ge=1, description="Split the cases over this many jobs.")
    shard_id: int = Field(default=0, ge=0, description="Index of this job's shard.")
    case_ids: list[str] | None = Field(default=None, description="Only process these cases (for testing).")
    feature_dtype: Literal["float16", "float32"] = Field(default="float16", description="Storage dtype of the features.")


# ---------------------------------------------------------------------------
# sliding window


def compute_steps(size: int, patch: int, step_fraction: float) -> list[int]:
    """Patch start positions along one axis covering [0, size), as in nnU-Net's sliding window."""
    if size <= patch:
        return [0]
    n_steps = int(math.ceil((size - patch) / (patch * step_fraction))) + 1
    actual_step = (size - patch) / (n_steps - 1)
    return [int(round(actual_step * i)) for i in range(n_steps)]


def patch_grid(shape, patch_size, overlap: float) -> np.ndarray:
    steps = [compute_steps(s, p, 1.0 - overlap) for s, p in zip(shape, patch_size)]
    return np.array(np.meshgrid(*steps, indexing="ij")).reshape(3, -1).T


class VolumeDataset(Dataset):
    """Yields (case_id, volume, case_info) with case_info looked up per case (None if missing)."""

    def __init__(self, root: Path, images_dir: str, case_ids: list[str], case_info: dict):
        self.img_dir = root / images_dir
        self.case_ids = case_ids
        self.case_info = case_info

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, idx):
        case_id = self.case_ids[idx]
        img, _ = Blosc2IO.load(str(self.img_dir / f"{case_id}.b2nd"), mode="r")
        return case_id, torch.from_numpy(img[...]), self.case_info.get(case_id)


def _foreground_thresholds(root: Path, hu: float) -> dict[str, float | None]:
    cases_csv = root / "cases.csv"
    if not cases_csv.exists():
        return {}
    import pandas as pd

    df = pd.read_csv(cases_csv, dtype={"case_id": str})
    if not {"zscore_mean", "zscore_std"} <= set(df.columns):
        return {}
    return {c: (hu - m) / max(s, 1e-8) for c, m, s in zip(df["case_id"], df["zscore_mean"], df["zscore_std"])}


# ---------------------------------------------------------------------------
# extract


@torch.no_grad()
def extract(config: ExtractBagsConfig) -> None:
    root = config.data_root_dir
    labels = json.loads((root / "labels.json").read_text())
    case_ids = sorted(config.case_ids or labels)[config.shard_id :: config.num_shards]
    case_dir = config.output_dir / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in case_ids if not (case_dir / f"{c}.npz").exists()]
    print(f"shard {config.shard_id}/{config.num_shards}: {len(case_ids)} cases, {len(todo)} to do")
    if not todo:
        return

    patch_size = config.patch_size or resolve_encoder_preprocessing_defaults(config.encoder).patch_size
    patch_size = tuple(int(p) for p in patch_size)
    encoder_config = config.encoder.model_copy(update={"input_shape": patch_size})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_encoder(encoder_config).eval().to(device)
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[config.precision]

    fg_thresholds = _foreground_thresholds(root, config.foreground_hu)
    if config.min_foreground_fraction > 0 and not fg_thresholds:
        print("no zscore_mean/zscore_std in cases.csv: foreground filtering is disabled")
    loader = DataLoader(
        VolumeDataset(root, config.images_dir, todo, fg_thresholds),
        batch_size=None,
        num_workers=config.num_workers,
    )
    meta = {
        "extractor": "glovita_extract_bags",  # selects the instance adapter of glovita_explain (token / input relevance)
        "patch_size": list(patch_size),
        "instance_size": list(patch_size),  # instance geometry for glovita_explain (coords are box starts)
        "image_axes": "zyx",
        "images_dir": config.images_dir,
        "overlap": config.overlap,
        "min_foreground_fraction": config.min_foreground_fraction,
        "foreground_hu": config.foreground_hu,
        "checkpoint": str(config.encoder.checkpoint_path),
        "precision": config.precision,
        "feature_dim": int(encoder.output_dim),
    }
    (config.output_dir / f"extract_config_shard{config.shard_id}.json").write_text(json.dumps(meta, indent=2))

    for case_id, volume, fg_threshold in tqdm(loader, desc="cases"):
        volume = volume.to(device, non_blocking=True)  # (C, z, y, x)
        shape = volume.shape[1:]
        # centre-pad volumes smaller than a patch with the volume minimum (air)
        pad_before = [max(0, (p - s) // 2) for s, p in zip(shape, patch_size)]
        pad_after = [max(0, p - s - b) for s, p, b in zip(shape, patch_size, pad_before)]
        if any(pad_before) or any(pad_after):
            pad = [v for b, a in zip(reversed(pad_before), reversed(pad_after)) for v in (b, a)]
            volume = torch.nn.functional.pad(volume, pad, value=float(volume.min()))

        starts = patch_grid(volume.shape[1:], patch_size, config.overlap)
        if fg_threshold is not None:
            foreground = (volume[0] > fg_threshold).float()
            fg_frac = np.array(
                [foreground[z : z + patch_size[0], y : y + patch_size[1], x : x + patch_size[2]].mean().item() for z, y, x in starts]
            )
            keep = fg_frac >= config.min_foreground_fraction
            if not keep.any():  # never drop a whole case
                keep = fg_frac == fg_frac.max()
            starts, fg_frac = starts[keep], fg_frac[keep]
        else:
            fg_frac = np.full(len(starts), np.nan)

        features = []
        for i in range(0, len(starts), config.batch_size):
            batch = torch.stack(
                [volume[:, z : z + patch_size[0], y : y + patch_size[1], x : x + patch_size[2]] for z, y, x in starts[i : i + config.batch_size]]
            )
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                features.append(encoder.forward_features(batch).float().cpu())
        features = torch.cat(features).numpy().astype(config.feature_dtype)

        coords = starts - np.array(pad_before)  # patch start in original (unpadded) voxel coordinates
        tmp = case_dir / f"{case_id}.tmp.npz"
        np.savez(tmp, features=features, coords=coords.astype(np.int32), fg_frac=fg_frac.astype(np.float32),
                 volume_shape=np.array(shape, dtype=np.int32))
        tmp.replace(case_dir / f"{case_id}.npz")


# ---------------------------------------------------------------------------
# merge


def _write_bags(
    path: Path, case_ids: list[str], labels: dict, case_dir: Path, attrs: dict, feature_keys: tuple[str, ...] = ("features",)
) -> None:
    """Write one variable-size bag HDF5 file; the npz arrays in `feature_keys` are concatenated along the feature axis."""
    if not case_ids:
        print(f"{path}: no cases, skipped")
        return
    feats, coords, fg, ptr = [], [], [], [0]
    for c in case_ids:
        with np.load(case_dir / f"{c}.npz") as z:
            feats.append(np.concatenate([z[k] for k in feature_keys], axis=-1))
            coords.append(z["coords"])
            fg.append(z["fg_frac"])
        ptr.append(ptr[-1] + len(feats[-1]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("features", data=np.concatenate(feats), chunks=True, compression="gzip", compression_opts=4)
        f.create_dataset("labels", data=np.array([int(labels[c]) for c in case_ids], dtype=np.int64))
        f.create_dataset("bag_ptr", data=np.array(ptr, dtype=np.int64))
        f.create_dataset("coords", data=np.concatenate(coords))
        f.create_dataset("fg_frac", data=np.concatenate(fg))
        f.create_dataset("case_ids", data=np.array(case_ids, dtype=h5py.string_dtype()))
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    print(f"{path}: {len(case_ids)} bags, {ptr[-1]} instances")


def merge(config, out_dir: Path | None = None, feature_keys: tuple[str, ...] = ("features",)) -> None:
    """Write bags_all.h5, test.h5 and fold_<k>/{train,val}.h5 from the per-case npz files to `out_dir` (default output_dir)."""
    out_dir = out_dir or config.output_dir
    root = config.data_root_dir
    labels = json.loads((root / "labels.json").read_text())
    case_dir = config.output_dir / "cases"
    all_ids = sorted(config.case_ids or labels)
    missing = [c for c in all_ids if not (case_dir / f"{c}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cases have no features yet, e.g. {missing[:5]}")

    attrs = json.loads(next(config.output_dir.glob("extract_config_shard*.json")).read_text())
    attrs["data_root_dir"] = str(root)
    attrs["feature_keys"] = list(feature_keys)
    attrs["feature_dim"] = int(sum(np.load(case_dir / f"{all_ids[0]}.npz")[k].shape[-1] for k in feature_keys))
    _write_bags(out_dir / "bags_all.h5", all_ids, labels, case_dir, attrs, feature_keys)

    splits = json.loads((root / "splits.json").read_text())
    splits = splits if isinstance(splits, list) else [splits]
    keep = set(all_ids)
    if "test" in splits[0]:
        _write_bags(out_dir / "test.h5", [c for c in splits[0]["test"] if c in keep], labels, case_dir, attrs, feature_keys)
    for k, fold in enumerate(splits):
        for split in ("train", "val"):
            ids = [c for c in fold[split] if c in keep]
            _write_bags(out_dir / f"fold_{k}" / f"{split}.h5", ids, labels, case_dir, attrs, feature_keys)


def main(config: ExtractBagsConfig | None = None) -> None:
    if config is None:
        config = parse_cli(ExtractBagsConfig)
    if config.stage in ("all", "extract"):
        extract(config)
    if config.stage == "merge" or (config.stage == "all" and config.num_shards == 1):
        merge(config)


if __name__ == "__main__":
    main()
