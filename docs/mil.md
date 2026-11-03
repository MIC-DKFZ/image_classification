# Multiple Instance Learning

This document explains the current MIL path in GloViTa.

## Current Scope

MIL is currently supported for:

- bags of precomputed features
- the `precomputed_features` dataset config
- the `precomputed` encoder
- the `clam` head

That means the active MIL workflow is feature-based, not raw-image-bag or
raw-video-bag MIL.

## Runtime Path

The MIL path is built from:

- [precomputed_features.py](../src/glovita/datasets/precomputed_features.py)
- [precomputed.py](../src/glovita/models/img_encoder/precomputed.py)
- [clam.py](../src/glovita/models/heads/mil/clam.py)
- [factory.py](../src/glovita/models/factory.py)
- [factory.py](../src/glovita/datasets/factory.py)

Important design point:

- CLAM consumes raw bag features directly
- it does not use the standard pooled-token feature aggregation path

This is why the model factory distinguishes between:

- normal pooled heads
- raw-feature-consuming heads

## Supported HDF5 Bag Formats

The HDF5 loader supports three layouts.

### Instance Features

```text
features: (N, D)
labels:   (N,)
```

This is not bag MIL. It is just standard feature-based classification or regression.

### Fixed-Size Bags

```text
features: (B, N, D)
labels:   (B,)
```

### Variable-Size Bags

```text
features:    (M, D)
labels:      (B,)
bag_ptr:     (B + 1,)
```

or

```text
features:    (M, D)
labels:      (B,)
bag_lengths: (B,)
```

## Collation Behavior

At dataloader time, MIL bags are collated into:

- `features`: padded tensor `(B, N_max, D)`
- `mask`: boolean tensor `(B, N_max)`

This padded structure is what the CLAM head receives.

## CLAM Head Configuration

The user-facing config class is:

- [ClamHeadConfig](../src/glovita/configs/model.py)

Important options:

- `variant`
  - `sb`
  - `mb`
- `gate`
- `size_arg`
- `dropout`
- `k_sample`
- `subtyping`
- `feature_prep`
- `l2_normalize_features`
- `cosine_head`
- `cosine_scale`
- `instance_eval`
- `instance_loss_weight`
- `attn_drop`
- `stochastic_topk`
- `topk_k`
- `topk_tau`
- `topk_noise_std`
- `topk_consistency_weight`

## Current CLAM Semantics

The main bag prediction is computed from dense attention over the whole bag.

Optional auxiliary behavior:

- instance-level CLAM auxiliary loss:
  - enabled by `instance_eval=True`
- top-k perturbation consistency penalty:
  - enabled by `stochastic_topk=True`

Important detail:

- the top-k branch is auxiliary
- it does not replace the main bag prediction

## Example Training Command

```bash
glovita_train \
  --data.dataset precomputed_features \
  --data.data_root_dir . \
  --data.num_classes 2 \
  --data.train_features_file /path/to/train_bags.h5 \
  --data.val_features_file /path/to/val_bags.h5 \
  --model.encoder.encoder_type precomputed \
  --model.encoder.feature_dim 1024 \
  --model.head.head_type clam \
  --model.head.variant mb \
  --model.head.instance_eval \
  --model.head.stochastic_topk \
  --dataloading.batch_size 8
```

## Practical Notes

- `data.num_classes` must be set explicitly
- `model.encoder.feature_dim` must match the feature tensor dimension
- augmentations are not used for `precomputed_features`
- `model.feature_aggregation_method` is ignored by `clam`
- `full_finetuning` is the right PEFT config for this path unless you are
  reconstructing a checkpoint with a different PEFT method

## 3D Bags from Volumes

`glovita_extract_bags` ([extract_bags.py](../src/glovita/cli/extract_bags.py))
turns a `generic_3d_dataset` into MIL bags with a frozen nnFoundation encoder:

- each volume is tiled with sliding-window patches of the encoder input shape
  (`--overlap`, default 0.5; volumes smaller than a patch are padded)
- patches with less than `--min_foreground_fraction` body voxels (above
  `--foreground_hu`, converted with `zscore_mean` / `zscore_std` from
  `cases.csv`) are skipped
- one pooled encoder feature per patch, one bag per case

Output:

```text
output_dir/
├── cases/<case>.npz            per-case features, coords, fg_frac (resumable)
├── bags_all.h5                 all cases
├── test.h5                     test split (if splits.json has one)
└── fold_<k>/{train,val}.h5     per-fold splits from splits.json
```

The HDF5 files use the variable-size bag layout plus `case_ids`, `coords`
(patch start in voxels, `(z, y, x)`) and `fg_frac`.

Extraction can be sharded over several GPUs or jobs; merge once all shards are done:

```bash
glovita_extract_bags \
  --data_root_dir /path/to/PANORAMA_1mm \
  --output_dir /path/to/features/nnFoundationViT_192_ov50 \
  --encoder.checkpoint_path /path/to/nnFoundationViT/checkpoint_final.pth \
  --stage extract --num_shards 4 --shard_id 0 --batch_size 4

glovita_extract_bags --stage merge \
  --data_root_dir /path/to/PANORAMA_1mm \
  --output_dir /path/to/features/nnFoundationViT_192_ov50 \
  --encoder.checkpoint_path /path/to/nnFoundationViT/checkpoint_final.pth
```

Train one fold with `--data.train_features_file fold_<k>/train.h5`,
`--data.val_features_file fold_<k>/val.h5` and `--data.test_features_file test.h5`.

## Current Limitations

- active MIL support is feature-based, not raw-bag image/video MIL
- inference and evaluation tooling is primarily oriented around standard
  classification use cases
- there is no separate generic MIL dataset abstraction yet

## Related Docs

- [precomputed_features.md](precomputed_features.md): HDF5 file formats and feature extraction
- [../README.md](../README.md): overall config and CLI model
