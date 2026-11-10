"""Extract MIL bags of 2D slice features from 3D CT volumes with a frozen Curia encoder.

Works on a generic_3d_dataset root (images/<case>.b2nd in LPS (C, z, y, x), labels.json, splits.json).
Each volume is cut into slices along one plane, put into the orientation Curia expects (PL axial,
IL coronal, IP sagittal) and preprocessed like the CuriaImageProcessor (HU, resize to 512, clip at
-1000 HU, per-slice z-score). Slices with too little body are skipped. The CLS token and the mean
patch token of each slice are stored per case; the `merge` stage writes variable-size bag HDF5 files
that the `precomputed_features` dataset reads directly, one directory per feature set:

    output_dir/
      cases/<case>.npz                          per-case cls / patch_mean / coords (resumable, shardable)
      <features>/bags_all.h5                    all cases: features, bag_ptr, labels, case_ids, coords, fg_frac
      <features>/test.h5                        test split (if splits.json has one)
      <features>/fold_<k>/train.h5, val.h5

Volumes stored as per-case z-scores are converted back to HU with zscore_mean / zscore_std from
cases.csv; without those columns the volumes are taken to be in HU already.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import Field
from torch.utils.data import DataLoader
from tqdm import tqdm

from glovita.cli.extract_bags import ShardingMixin, VolumeDataset, load_labels, merge, shard_case_ids, zscore_params
from glovita.configs.cli import parse_cli
from glovita.configs.model import CuriaEncoderConfig
from glovita.models.factory import build_encoder
from glovita.models.img_encoder.curia import preprocess_curia_slices

FEATURE_KEYS = {"cls": ("cls",), "patch_mean": ("patch_mean",), "cls_patch_mean": ("cls", "patch_mean")}


class ExtractSliceBagsConfig(ShardingMixin):
    """Slice-wise MIL bag extraction for 3D CT volumes with a 2D Curia encoder."""

    data_root_dir: Path = Field(description="generic_3d_dataset root with images/ (LPS-oriented), labels.json and splits.json.")
    output_dir: Path = Field(description="Directory for per-case features and the merged bag HDF5 files.")
    encoder: CuriaEncoderConfig = Field(default_factory=CuriaEncoderConfig, description="Frozen Curia encoder used for the slice features.")
    stage: Literal["all", "extract", "merge"] = Field(
        default="all",
        description="extract: per-case features only; merge: write the HDF5 bag files; all: both (merge only when num_shards == 1).",
    )
    features: Literal["cls", "patch_mean", "cls_patch_mean"] = Field(
        default="cls", description="Per-slice feature written by merge (into output_dir/<features>/): CLS token, mean patch token, or both concatenated."
    )
    images_dir: str = Field(default="images", description="Image folder inside data_root_dir.")
    labels_file: str = Field(default="labels.json", description="Label file inside data_root_dir ({case: class index, one-hot or multi-hot list}).")
    split_file: str = Field(default="splits.json", description="Split file inside data_root_dir (one split dict or a list of per-fold dicts).")
    subtask: Literal["multiclass", "multilabel"] | None = Field(
        default=None,
        description="How list labels are read (see glovita_extract_bags --subtask). None reads it from dataset.json.",
    )
    plane: Literal["axial", "coronal", "sagittal"] = Field(default="axial", description="Slicing plane.")
    slice_step: int = Field(default=1, ge=1, description="Use every n-th slice.")
    image_size: int = Field(default=512, ge=16, description="Square slice size fed to the encoder (Curia-2 was trained at 512).")
    clip_below_air: bool = Field(default=True, description="Clip at -1000 HU after resizing, as in Curia's pretraining preprocessing.")
    min_foreground_fraction: float = Field(
        default=0.05, ge=0.0, le=1.0, description="Skip slices with a smaller fraction of foreground (body) pixels."
    )
    foreground_hu: float = Field(default=-500.0, description="Foreground threshold in HU.")
    batch_size: int = Field(default=64, ge=1, description="Slices per encoder forward pass.")
    precision: Literal["bf16", "fp16", "fp32"] = Field(default="bf16", description="Autocast precision of the encoder.")
    num_workers: int = Field(default=2, ge=0, description="Dataloader workers (volume loading).")
    case_ids: list[str] | None = Field(default=None, description="Only process these cases (for testing).")
    feature_dtype: Literal["float16", "float32"] = Field(default="float16", description="Storage dtype of the features.")


def _hu_params(root: Path) -> dict[str, tuple[float, float]]:
    """Per-case (zscore_mean, zscore_std) from cases.csv, or {} if the volumes are not stored as z-scores."""
    return zscore_params(root)


def to_slice_stack(volume: torch.Tensor, plane: str) -> torch.Tensor:
    """(z, y, x) LPS volume -> (n, rows, cols) slices in Curia's orientation (PL axial, IL coronal, IP sagittal)."""
    if plane == "axial":  # volume[z]: rows -> P, cols -> L
        return volume
    if plane == "coronal":  # volume[:, y]: rows -> S flipped to I, cols -> L
        return volume.permute(1, 0, 2).flip(1)
    if plane == "sagittal":  # volume[:, :, x]: rows -> S flipped to I, cols -> P
        return volume.permute(2, 0, 1).flip(1)
    raise ValueError(f"Unsupported plane {plane!r}.")


@torch.no_grad()
def extract(config: ExtractSliceBagsConfig) -> None:
    root = config.data_root_dir
    labels = load_labels(config)
    case_ids = shard_case_ids(config, labels)
    case_dir = config.output_dir / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in case_ids if not (case_dir / f"{c}.npz").exists()]
    print(f"shard {config.shard_id}/{config.num_shards}: {len(case_ids)} cases, {len(todo)} to do")
    if not todo:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # preprocess_curia_slices already z-scores each slice: no second normalisation inside the encoder
    encoder = build_encoder(config.encoder.model_copy(update={"normalize": "none"})).eval().to(device)
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[config.precision]

    hu_params = _hu_params(root)
    if not hu_params:
        print("no zscore_mean/zscore_std in cases.csv: volumes are taken to be in HU")
    loader = DataLoader(VolumeDataset(root, config.images_dir, todo, hu_params), batch_size=None, num_workers=config.num_workers)
    instance_size = [-1, -1, -1]  # instance geometry for glovita_explain: one voxel thick along the plane axis
    instance_size[{"axial": 0, "coronal": 1, "sagittal": 2}[config.plane]] = 1
    meta = {
        "extractor": "glovita_extract_slice_bags",  # selects the instance adapter of glovita_explain (token / input relevance)
        "encoder": config.encoder.type,
        "plane": config.plane,
        "instance_size": instance_size,
        "image_axes": "zyx",
        "images_dir": config.images_dir,
        "labels_file": config.labels_file,
        "split_file": config.split_file,
        "slice_step": config.slice_step,
        "image_size": config.image_size,
        "clip_below_air": config.clip_below_air,
        "min_foreground_fraction": config.min_foreground_fraction,
        "foreground_hu": config.foreground_hu,
        "precision": config.precision,
        "feature_dim": int(encoder.output_dim),
        "num_shards": config.num_shards,
        "shard_id": config.shard_id,
    }
    (config.output_dir / f"extract_config_shard{config.shard_id}.json").write_text(json.dumps(meta, indent=2))

    for case_id, volume, params in tqdm(loader, desc="cases"):
        volume = volume.to(device, non_blocking=True)[0].float()  # (z, y, x)
        if params is not None:
            volume = volume * params[1] + params[0]  # z-score -> HU
        slices = to_slice_stack(volume, config.plane)
        index = torch.arange(0, slices.shape[0], config.slice_step, device=device)

        fg_frac = (slices[index] > config.foreground_hu).float().mean(dim=(1, 2))
        keep = fg_frac >= config.min_foreground_fraction
        if not keep.any():  # never drop a whole case
            keep = fg_frac == fg_frac.max()
        index, fg_frac = index[keep], fg_frac[keep]

        cls, patch_mean = [], []
        for i in range(0, len(index), config.batch_size):
            batch = preprocess_curia_slices(
                slices[index[i : i + config.batch_size]], size=config.image_size, clip_below_air=config.clip_below_air
            )
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                tokens = encoder.forward_features(batch).float()
            cls.append(tokens[:, 0].cpu())
            patch_mean.append(tokens[:, 1:].mean(dim=1).cpu())

        tmp = case_dir / f"{case_id}.tmp.npz"
        np.savez(
            tmp,
            cls=torch.cat(cls).numpy().astype(config.feature_dtype),
            patch_mean=torch.cat(patch_mean).numpy().astype(config.feature_dtype),
            coords=index.cpu().numpy().astype(np.int32),  # slice index along the plane, in to_slice_stack order
            fg_frac=fg_frac.cpu().numpy().astype(np.float32),
            volume_shape=np.array(volume.shape, dtype=np.int32),
        )
        tmp.replace(case_dir / f"{case_id}.npz")


def main(config: ExtractSliceBagsConfig | None = None) -> None:
    if config is None:
        config = parse_cli(ExtractSliceBagsConfig)
    if config.stage in ("all", "extract"):
        extract(config)
    if config.stage == "merge" or (config.stage == "all" and config.num_shards == 1):
        merge(config, out_dir=config.output_dir / config.features, feature_keys=FEATURE_KEYS[config.features])


if __name__ == "__main__":
    main()
