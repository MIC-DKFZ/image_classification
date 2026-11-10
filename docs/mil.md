# Multiple Instance Learning

This document explains the current MIL path in GloViTa.

## Current Scope

MIL is currently supported for:

- bags of precomputed features
- the `precomputed_features` dataset config
- the `precomputed` encoder
- the `clam` head and the `bag_pool` linear-probe head

That means the active MIL workflow is feature-based, not raw-image-bag or
raw-video-bag MIL.

## Runtime Path

The MIL path is built from:

- [precomputed_features.py](../src/glovita/datasets/precomputed_features.py)
- [precomputed.py](../src/glovita/models/img_encoder/precomputed.py)
- [clam.py](../src/glovita/models/heads/mil/clam.py)
- [bag_pool.py](../src/glovita/models/heads/mil/bag_pool.py)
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

## Linear Probe Head (`bag_pool`)

[BagPoolHeadConfig](../src/glovita/configs/model.py) pools each bag over its valid
instances (padding is masked) and applies one linear layer:

- `pooling`: `mean` (default), `max`, or `mean_max` (both concatenated)
- `dropout`, `init_std`

Mean pooling plus a linear layer is the volume-level protocol of the Curia-2
paper for slice-based models.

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
- both auxiliary losses are only computed while training (the top-k branch adds
  random noise and Gumbel noise to the top-k selection), so validation losses
  are deterministic
- the instance loss accepts class indices (multiclass) and multi-hot targets
  (multilabel): with multi-hot targets every positive class of a bag is an
  in-class branch
- `attn_drop` drops instances only from the attention pooling of the bag; the
  instance selection of the instance loss, the top-k branch and the attention
  returned by `attention_only` / `forward_with_attn` use the undropped attention

## Example Training Command

```bash
glovita_train \
  --dataloading.batch_size 8 \
  data:precomputed-features-config \
  --data.data_root_dir . \
  --data.num_classes 2 \
  --data.train_features_file /path/to/train_bags.h5 \
  --data.val_features_file /path/to/val_bags.h5 \
  model.encoder:precomputed-encoder-config \
  --model.encoder.feature_dim 1024 \
  model.head:clam-head-config \
  --model.head.variant mb \
  --model.head.instance_eval \
  --model.head.stochastic_topk
```

## Practical Notes

- `data.num_classes` must be set explicitly
- `model.encoder.feature_dim` must match the feature tensor dimension
- augmentations are not used for `precomputed_features`
- `model.feature_aggregation_method` is ignored by `clam`
- `full_finetuning` is the right PEFT config for this path unless you are
  reconstructing a checkpoint with a different PEFT method
- `--data.preload` reads each feature file into memory once instead of reopening
  and decompressing it for every bag (needed for good GPU utilization)
- `--data.standardize_features` z-scores every feature channel with the mean and
  std over all instances of the training file and applies the same statistics to
  val and test (`glovita_infer` recomputes them from the run's training file).
  Use it when the features are badly scaled: frozen nnFoundationCNN bags are a
  nearly constant vector (values ~0.005, ~4% spread over patches), and neither
  `bag_pool` nor `clam` learns from them without it
- the right learning rate depends on the feature scale. On PANORAMA (AdamW,
  100 epochs) `bag_pool` needed ~1e-2 on raw nnFoundationViT / Curia-2 features
  (1e-4 underfits) and ~1e-3 once standardized; `clam` worked best around 3e-5
  (1e-5 underfits slightly, from 1e-4 upwards it peaks early and overfits), with or
  without standardization for Curia-2 and with it for nnFoundation features

## 3D Bags from Volumes

`glovita_extract_bags` ([extract_bags.py](../src/glovita/cli/extract_bags.py))
turns a `generic_3d_dataset` into MIL bags with a frozen 3D encoder (an
nnFoundation checkpoint by default; `encoder:residual_encoder_config` or
`encoder:primus_encoder_config` with `--encoder_weights` for other encoders, which
`glovita_explain` cannot re-encode):

- each volume is covered with sliding-window patches of the encoder input shape
  (`--overlap`, default 0.5; as in nnU-Net, the last patch ends at the border, so
  0 means no planned overlap rather than an exact tiling; volumes smaller than a
  patch are padded)
- foreground filtering is off by default. `--foreground_threshold` (stored
  intensity units, first channel) or, for CT, `--foreground_hu` (converted with
  `zscore_mean` / `zscore_std` from `cases.csv`, else taken as HU) together with
  `--min_foreground_fraction` skip patches with too little foreground
- one pooled encoder feature per patch, one bag per case
- labels are read from `--labels_file` (default `labels.json`; one-hot lists are
  turned into class indices, multilabel lists kept, per `dataset.json`'s subtask
  or `--subtask`) and folds from `--split_file`

Output:

```text
output_dir/
├── cases/<case>.npz            per-case features, coords, fg_frac (resumable)
├── bags_all.h5                 all cases
├── test.h5                     test split (if splits.json has one)
└── fold_<k>/{train,val}.h5     per-fold splits from splits.json
```

The HDF5 files use the variable-size bag layout plus `case_ids`, `coords`
(patch start in voxels, `(z, y, x)`) and `fg_frac`. The file attributes describe the
instance geometry (`instance_size`, `image_axes`, `images_dir`, `data_root_dir`) that
[explain.md](explain.md) uses to place the instances on the images.

Extraction can be sharded over several GPUs or jobs (`--shard_id` must be below
`--num_shards`); merge once all shards are done. The merge refuses shards that were
extracted with different settings.

```bash
glovita_extract_bags \
  --data_root_dir /path/to/PANORAMA_1mm \
  --output_dir /path/to/features/nnFoundationViT_192_ov50 \
  --encoder.checkpoint_path /path/to/nnFoundationViT/checkpoint_final.pth \
  --foreground_hu -500 \
  --stage extract --num_shards 4 --shard_id 0 --batch_size 4

glovita_extract_bags --stage merge \
  --data_root_dir /path/to/PANORAMA_1mm \
  --output_dir /path/to/features/nnFoundationViT_192_ov50 \
  --encoder.checkpoint_path /path/to/nnFoundationViT/checkpoint_final.pth
```

Train one fold with `--data.train_features_file fold_<k>/train.h5`,
`--data.val_features_file fold_<k>/val.h5`, `--data.test_features_file test.h5`
and `--data.fold <k>` (it names the run directory
`exp_dir/precomputed_features/<group>/<k>` and adds a `fold_<k>` logger tag). To
train all folds in one command, put `{fold}` in the paths
(`--data.train_features_file 'fold_{fold}/train.h5'`, same for val) and pass
`--training.cv_folds 5`. A run whose directory is already taken logs to a fresh
`<fold>_<time>_<id>` sibling instead of overwriting it.

Evaluate the last checkpoints of all folds on their own validation data, without
touching the test file, or on the test set with a fold ensemble:

```bash
glovita_infer --exp_dir /path/to/exp_dir/precomputed_features/<group> --split val
glovita_infer --exp_dir /path/to/exp_dir/precomputed_features/<group> --split test \
  --pred_output /path/to/test_preds.pt
```

Explain the predictions (which patches speak for or against a class, faithfulness,
agreement with masks, figures) with `glovita_explain`, see
[explain.md](explain.md).

## 2D Slice Bags with Curia

`glovita_extract_slice_bags` ([extract_slice_bags.py](../src/glovita/cli/extract_slice_bags.py))
turns a `generic_3d_dataset` into bags of 2D slice features with a frozen
Curia / Curia-2 encoder ([curia.py](../src/glovita/models/img_encoder/curia.py),
encoder type `curia`, Hugging Face `raidium/curia-2`, gated, research-only license):

- volumes must be LPS-oriented `(C, z, y, x)`; slices are cut along `--plane`
  (`axial` default, `coronal`, `sagittal`) and put into Curia's orientation
  (PL axial, IL coronal, IP sagittal)
- z-scored volumes are converted back to HU with `zscore_mean` / `zscore_std`
  from `cases.csv`
- each slice is preprocessed like the `CuriaImageProcessor`: bicubic resize to
  512², clip at -1000 HU (`--no_clip_below_air` to skip), per-slice z-score
- slices with less than `--min_foreground_fraction` pixels above
  `--foreground_hu` are skipped; `--slice_step` keeps every n-th slice
- the CLS token and the mean patch token of each slice are stored per case;
  `--features` (`cls`, `patch_mean`, `cls_patch_mean`) picks what merge writes,
  into `output_dir/<features>/` with the same file layout as `glovita_extract_bags`
  (`coords` is the slice index)

Point `--encoder.type` at a local copy of the model to avoid Hub downloads in jobs.

For end-to-end training on images, the `curia` encoder config has
`normalize` (`zscore` default: every image is z-scored over its channels and
pixels inside the encoder, as in Curia's preprocessing, without the resize and
the HU clip; `none`: inputs are already normalised) and `input_channels`
(default unset: any channel count, multi-channel images such as RGB are averaged
into Curia's single channel; an explicit value adapts the patch embedding to that
many channels).
Merging another feature set needs no re-extraction:

```bash
glovita_extract_slice_bags \
  --data_root_dir /path/to/PANORAMA_median \
  --output_dir /path/to/features/curia2_axial \
  --encoder.type /path/to/pretrained_weights/curia-2 \
  --stage extract --num_shards 4 --shard_id 0

glovita_extract_slice_bags --stage merge --features cls_patch_mean \
  --data_root_dir /path/to/PANORAMA_median \
  --output_dir /path/to/features/curia2_axial
```

Linear probe on one fold (use `model.head:clam-head-config` for CLAM):

```bash
glovita_train logger:no-logger-config \
  data:precomputed-features-config --data.data_root_dir . --data.num_classes 2 \
  --data.train_features_file /path/to/features/curia2_axial/cls/fold_0/train.h5 \
  --data.val_features_file /path/to/features/curia2_axial/cls/fold_0/val.h5 \
  --data.test_features_file /path/to/features/curia2_axial/cls/test.h5 --data.fold 0 \
  model.encoder:precomputed-encoder-config --model.encoder.feature_dim 768 \
  model.head:bag-pool-head-config --model.head.pooling mean
```

## Current Limitations

- active MIL support is feature-based, not raw-bag image/video MIL
- there is no separate generic MIL dataset abstraction yet

## Related Docs

- [explain.md](explain.md): explanations of MIL (and end-to-end) predictions
- [precomputed_features.md](precomputed_features.md): HDF5 file formats and feature extraction
- [../README.md](../README.md): overall config and CLI model
