"""Extract MIL bags from 3D volumes: one encoder feature per sliding-window patch, one bag per case.

Works on a generic_3d_dataset root (images/<case>.b2nd, labels.json, splits.json, optional dataset.json)
and a frozen 3D encoder (nnFoundation, or a residual_encoder / primus config with --encoder_weights).
Each volume is covered with patches of the encoder input shape (nnU-Net style sliding window with
`overlap`), optionally patches with too little foreground are skipped (--foreground_threshold in the
stored intensity units, or --foreground_hu for CT), and the pooled encoder features are stored per case.
The `merge` stage writes variable-size bag HDF5 files that the `precomputed_features` dataset reads directly:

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
from typing import Annotated, Literal, Union

import h5py
import numpy as np
import torch
from pydantic import BaseModel, Field, model_validator
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from glovita.training.checkpoint_io import load_weights_file
from glovita.configs.cli import parse_cli
from glovita.configs.model import PrimusEncoderConfig, ResidualEncoderConfig, nnFoundationEncoderConfig
from glovita.datasets.blosc2io import Blosc2IO
from glovita.models.factory import build_encoder
from glovita.models.preprocessing import resolve_encoder_preprocessing_defaults


BagEncoderConfig = Annotated[
    Union[nnFoundationEncoderConfig, ResidualEncoderConfig, PrimusEncoderConfig],
    Field(discriminator="encoder_type"),
]


class ShardingMixin(BaseModel):
    num_shards: int = Field(default=1, ge=1, description="Split the cases over this many jobs.")
    shard_id: int = Field(default=0, ge=0, description="Index of this job's shard (0 .. num_shards - 1).")

    @model_validator(mode="after")
    def _check_shard(self):
        if self.shard_id >= self.num_shards:
            raise ValueError(f"shard_id={self.shard_id} must be smaller than num_shards={self.num_shards}.")
        return self


class ExtractBagsConfig(ShardingMixin):
    """Sliding-window MIL bag extraction for 3D volumes."""

    data_root_dir: Path = Field(description="generic_3d_dataset root with images/, the label file and the split file.")
    output_dir: Path = Field(description="Directory for per-case features and the merged bag HDF5 files.")
    encoder: BagEncoderConfig = Field(
        description=(
            "Frozen 3D encoder for the patch features: nnfoundation (weights from its checkpoint), or residual_encoder / "
            "primus with --encoder_weights. Any encoder with forward_features(x) -> (B, D) works."
        )
    )
    encoder_weights: Path | None = Field(
        default=None,
        description=(
            "Optional encoder weights loaded on top (strict): a state dict of the encoder, or a glovita run checkpoint "
            "(its 'model' entry; the 'encoder.' keys are used). Needed for residual_encoder / primus encoders."
        ),
    )
    stage: Literal["all", "extract", "merge"] = Field(
        default="all",
        description="extract: per-case features only; merge: write the HDF5 bag files; all: both (merge only when num_shards == 1).",
    )
    images_dir: str = Field(default="images", description="Image folder inside data_root_dir.")
    labels_file: str = Field(default="labels.json", description="Label file inside data_root_dir ({case: class index, one-hot or multi-hot list}).")
    split_file: str = Field(default="splits.json", description="Split file inside data_root_dir (one split dict or a list of per-fold dicts).")
    subtask: Literal["multiclass", "multilabel"] | None = Field(
        default=None,
        description=(
            "How list labels are read: multiclass (argmax of one-hot lists, stored as class indices) or multilabel "
            "(multi-hot lists stored as (B, C)). None reads it from dataset.json, else takes lists with a single 1 as one-hot."
        ),
    )
    patch_size: tuple[int, int, int] | None = Field(
        default=None,
        description="Patch size. Defaults to the encoder input shape (nnFoundation: the plan's recommended downstream patch size; primus: input_shape). Required for residual_encoder.",
    )
    overlap: float = Field(
        default=0.5,
        ge=0.0,
        lt=1.0,
        description=(
            "Target overlap between neighbouring patches (nnU-Net sliding window: the step is at most patch * (1 - overlap) and "
            "the patches are spread evenly so that the first starts at 0 and the last ends at the border). "
            "0 is not a tiling: the patches still overlap whenever the volume size is not a multiple of the patch size."
        ),
    )
    foreground_threshold: float | None = Field(
        default=None,
        description=(
            "Foreground threshold on the first channel in the units the volumes are stored in. Patches with less than "
            "min_foreground_fraction foreground voxels are skipped. None (default) keeps all patches unless foreground_hu is set."
        ),
    )
    foreground_hu: float | None = Field(
        default=None,
        description=(
            "CT only: foreground threshold in HU (e.g. -500 for body vs. air), converted per case with zscore_mean / zscore_std "
            "from cases.csv for z-scored volumes; without those columns the volumes are taken to be in HU. Exclusive with foreground_threshold."
        ),
    )
    min_foreground_fraction: float = Field(
        default=0.01, ge=0.0, le=1.0, description="With a foreground threshold: skip patches with a smaller fraction of foreground voxels."
    )
    batch_size: int = Field(default=4, ge=1, description="Patches per encoder forward pass.")
    precision: Literal["bf16", "fp16", "fp32"] = Field(default="bf16", description="Autocast precision of the encoder.")
    num_workers: int = Field(default=2, ge=0, description="Dataloader workers (volume loading).")
    case_ids: list[str] | None = Field(default=None, description="Only process these cases (for testing).")
    feature_dtype: Literal["float16", "float32"] = Field(default="float16", description="Storage dtype of the features.")

    @model_validator(mode="after")
    def _check_foreground(self):
        if self.foreground_threshold is not None and self.foreground_hu is not None:
            raise ValueError("Set foreground_threshold or foreground_hu, not both.")
        return self


# ---------------------------------------------------------------------------
# sliding window


def compute_steps(size: int, patch: int, step_fraction: float) -> list[int]:
    """Patch start positions along one axis covering [0, size), as in nnU-Net's sliding window.

    The step is at most `patch * step_fraction`; the patches are spread evenly from 0 to `size - patch`,
    so with step_fraction 1 neighbouring patches still overlap unless `size - patch` is a multiple of `patch`.
    """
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


def zscore_params(root: Path) -> dict[str, tuple[float, float]]:
    """Per-case (zscore_mean, zscore_std) from cases.csv, or {} if the volumes are not stored as z-scores."""
    cases_csv = root / "cases.csv"
    if not cases_csv.exists():
        return {}
    import pandas as pd

    df = pd.read_csv(cases_csv, dtype={"case_id": str})
    if not {"zscore_mean", "zscore_std"} <= set(df.columns):
        return {}
    return {c: (float(m), float(s)) for c, m, s in zip(df["case_id"], df["zscore_mean"], df["zscore_std"])}


def _foreground_thresholds(config: ExtractBagsConfig, case_ids: list[str]) -> dict[str, float]:
    """Per-case foreground threshold in stored units; {} disables foreground filtering."""
    if config.foreground_threshold is not None:
        return {c: float(config.foreground_threshold) for c in case_ids}
    if config.foreground_hu is None:
        return {}
    params = zscore_params(config.data_root_dir)
    if not params:
        print("no zscore_mean/zscore_std in cases.csv: volumes are taken to be in HU")
        return {c: float(config.foreground_hu) for c in case_ids}
    missing = [c for c in case_ids if c not in params]
    if missing:
        print(f"{len(missing)} cases are not in cases.csv and keep all patches, e.g. {missing[:5]}")
    wanted = set(case_ids)
    return {c: (config.foreground_hu - m) / max(s, 1e-8) for c, (m, s) in params.items() if c in wanted}


def _dataset_subtask(root: Path) -> str | None:
    dataset_json = root / "dataset.json"
    if not dataset_json.exists():
        return None
    return json.loads(dataset_json.read_text()).get("subtask")


def parse_labels(label_map: dict, subtask: str | None = None) -> dict:
    """Labels per case as in Generic3DDataset: class index (multiclass, argmax of one-hot lists) or multi-hot array (multilabel).

    `subtask` None: lists with exactly one 1 are taken as one-hot (multiclass), other lists as multi-hot (multilabel).
    """
    lists = [v for v in label_map.values() if isinstance(v, (list, tuple))]
    if subtask is None:
        one_hot = all(sum(1 for x in v if x) == 1 and all(x in (0, 1) for x in v) for v in lists)
        subtask = "multilabel" if lists and not one_hot else "multiclass"
    if subtask == "multilabel":
        if len(lists) != len(label_map):
            raise ValueError("multilabel labels must all be multi-hot lists")
        return {c: np.asarray(v, dtype=np.int64) for c, v in label_map.items()}
    return {c: int(np.argmax(v)) if isinstance(v, (list, tuple)) else int(v) for c, v in label_map.items()}


def load_labels(config) -> dict:
    root = config.data_root_dir
    label_map = json.loads((root / getattr(config, "labels_file", "labels.json")).read_text())
    subtask = getattr(config, "subtask", None) or _dataset_subtask(root)
    return parse_labels(label_map, subtask)


def shard_case_ids(config, all_case_ids) -> list[str]:
    return sorted(config.case_ids or all_case_ids)[config.shard_id :: config.num_shards]


def _encoder_state_dict(path: Path) -> dict:
    state = load_weights_file(path)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):  # glovita run checkpoint
        from glovita.cli.infer import _strip_compile_prefix

        model = _strip_compile_prefix(state["model"])
        return {k[len("encoder."):]: v for k, v in model.items() if k.startswith("encoder.")}
    return state.get("state_dict", state) if isinstance(state, dict) else state


def build_bag_encoder(config: ExtractBagsConfig) -> tuple[torch.nn.Module, tuple[int, int, int]]:
    """The frozen encoder at the patch size, and the patch size."""
    encoder_config = config.encoder
    patch_size = config.patch_size
    if patch_size is None:
        if isinstance(encoder_config, nnFoundationEncoderConfig):
            patch_size = resolve_encoder_preprocessing_defaults(encoder_config).patch_size
        else:
            patch_size = getattr(encoder_config, "input_shape", None)
        if patch_size is None:
            raise ValueError(f"Set --patch_size for {encoder_config.encoder_type} encoders.")
    patch_size = tuple(int(p) for p in patch_size)
    if hasattr(encoder_config, "input_shape"):
        encoder_config = encoder_config.model_copy(update={"input_shape": patch_size})
    encoder = build_encoder(encoder_config)
    if config.encoder_weights is not None:
        encoder.load_state_dict(_encoder_state_dict(config.encoder_weights))
    elif not isinstance(encoder_config, nnFoundationEncoderConfig):
        print(f"warning: {encoder_config.encoder_type} encoder without --encoder_weights: the features come from random weights")
    return encoder.eval(), patch_size


def _check_shard_configs(output_dir: Path) -> dict:
    """The extraction settings of all shards, which must agree up to the shard index."""
    files = sorted(output_dir.glob("extract_config_shard*.json"))
    if not files:
        raise FileNotFoundError(f"No extract_config_shard*.json in {output_dir}: run the extract stage first.")
    configs = {f.name: json.loads(f.read_text()) for f in files}
    reference_name, reference = next(iter(configs.items()))
    ignore = {"shard_id"}
    for name, other in configs.items():
        keys = (set(reference) | set(other)) - ignore
        differ = sorted(k for k in keys if reference.get(k) != other.get(k))
        if differ:
            raise ValueError(
                f"{name} and {reference_name} were extracted with different settings ({', '.join(differ)}); "
                "re-extract the affected shards with the same settings."
            )
    return {k: v for k, v in reference.items() if k not in ignore}


# ---------------------------------------------------------------------------
# extract


@torch.no_grad()
def extract(config: ExtractBagsConfig) -> None:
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
    encoder, patch_size = build_bag_encoder(config)
    encoder = encoder.to(device)
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[config.precision]

    fg_thresholds = _foreground_thresholds(config, todo)
    if not fg_thresholds:
        print("no foreground threshold set: all patches are kept")
    loader = DataLoader(
        VolumeDataset(root, config.images_dir, todo, fg_thresholds),
        batch_size=None,
        num_workers=config.num_workers,
    )
    nnfoundation = isinstance(config.encoder, nnFoundationEncoderConfig) and config.encoder_weights is None
    meta = {
        # selects the instance adapter of glovita_explain (token / input relevance), which rebuilds the encoder from
        # encoder_config / encoder_weights (so encoders without weights, i.e. random ones, cannot be reproduced)
        "extractor": "glovita_extract_bags" if nnfoundation else f"glovita_extract_bags:{config.encoder.encoder_type}",
        "encoder_config": json.loads(config.encoder.model_dump_json()),
        "encoder_weights": None if config.encoder_weights is None else str(config.encoder_weights),
        "patch_size": list(patch_size),
        "instance_size": list(patch_size),  # instance geometry for glovita_explain (coords are box starts)
        "image_axes": "zyx",
        "images_dir": config.images_dir,
        "labels_file": config.labels_file,
        "split_file": config.split_file,
        "overlap": config.overlap,
        "min_foreground_fraction": config.min_foreground_fraction,
        "foreground_threshold": config.foreground_threshold,
        "foreground_hu": config.foreground_hu,
        "precision": config.precision,
        "feature_dim": int(encoder.output_dim),
        "num_shards": config.num_shards,
        "shard_id": config.shard_id,
    }
    if nnfoundation:
        meta["checkpoint"] = str(config.encoder.checkpoint_path)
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
        f.create_dataset("labels", data=np.stack([np.asarray(labels[c], dtype=np.int64) for c in case_ids]))
        f.create_dataset("bag_ptr", data=np.array(ptr, dtype=np.int64))
        f.create_dataset("coords", data=np.concatenate(coords))
        f.create_dataset("fg_frac", data=np.concatenate(fg))
        f.create_dataset("case_ids", data=np.array(case_ids, dtype=h5py.string_dtype()))
        for k, v in attrs.items():
            if v is not None:
                f.attrs[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    print(f"{path}: {len(case_ids)} bags, {ptr[-1]} instances")


def merge(config, out_dir: Path | None = None, feature_keys: tuple[str, ...] = ("features",)) -> None:
    """Write bags_all.h5, test.h5 and fold_<k>/{train,val}.h5 from the per-case npz files to `out_dir` (default output_dir)."""
    out_dir = out_dir or config.output_dir
    root = config.data_root_dir
    labels = load_labels(config)
    case_dir = config.output_dir / "cases"
    all_ids = sorted(config.case_ids or labels)
    missing = [c for c in all_ids if not (case_dir / f"{c}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cases have no features yet, e.g. {missing[:5]}")

    attrs = _check_shard_configs(config.output_dir)
    attrs["data_root_dir"] = str(root)
    attrs["feature_keys"] = list(feature_keys)
    attrs["feature_dim"] = int(sum(np.load(case_dir / f"{all_ids[0]}.npz")[k].shape[-1] for k in feature_keys))
    _write_bags(out_dir / "bags_all.h5", all_ids, labels, case_dir, attrs, feature_keys)

    splits = json.loads((root / getattr(config, "split_file", "splits.json")).read_text())
    splits = splits if isinstance(splits, list) else [splits]
    keep = set(all_ids)
    if "test" in splits[0]:
        _write_bags(out_dir / "test.h5", [c for c in splits[0]["test"] if c in keep], labels, case_dir, attrs, feature_keys)
    for k, fold in enumerate(splits):
        for split in ("train", "val"):
            ids = [c for c in fold[split] if c in keep]
            _write_bags(out_dir / f"fold_{k}" / f"{split}.h5", ids, labels, case_dir, attrs, feature_keys)


def with_default_encoder(args: list[str], default: str = "encoder:nn_foundation_encoder_config") -> list[str]:
    """Insert the nnFoundation encoder subcommand when `--encoder.*` options are given without one (the original CLI form)."""
    if any(a.startswith("encoder:") for a in args) or not any(a.startswith("--encoder.") for a in args):
        return list(args)
    rest, encoder_args, in_encoder = [], [], False
    for arg in args:  # each --encoder.* option with its values moves behind the subcommand; root options stay in front
        if arg.startswith("--"):
            in_encoder = arg.startswith("--encoder.")
        (encoder_args if in_encoder else rest).append(arg)
    return [*rest, default, *encoder_args]


def main(config: ExtractBagsConfig | None = None) -> None:
    if config is None:
        import sys

        config = parse_cli(ExtractBagsConfig, with_default_encoder(sys.argv[1:]))
    if config.stage in ("all", "extract"):
        extract(config)
    if config.stage == "merge" or (config.stage == "all" and config.num_shards == 1):
        merge(config)


if __name__ == "__main__":
    main()
