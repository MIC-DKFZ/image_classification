# Precomputed Features

This document explains how GloViTa handles training from precomputed HDF5
feature files and how `glovita_extract_features` produces those files.

## Supported Runtime Path

Training from precomputed features uses:

- dataset config: `precomputed_features`
- encoder config: `precomputed`
- a standard head such as `classification`
- or the MIL `clam` head for bag data

The `precomputed` encoder is effectively an identity backbone. This lets the
rest of the normal model stack keep working:

- model config
- head selection
- PEFT reconstruction
- trainer logic

## Supported HDF5 Layouts

Each HDF5 file must contain:

- `features`
- `labels`

The current loader supports three shapes.

### 1. Instance Features

```text
features: (N, D)
labels:   (N,)
```

### 2. Fixed-Size Bags

```text
features: (B, N, D)
labels:   (B,)
```

### 3. Variable-Size Bags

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

## Loader Behavior

The active loader lives in:

- [../src/glovita/datasets/precomputed_features.py](../src/glovita/datasets/precomputed_features.py)

The dataset factory integrates it through:

- [../src/glovita/datasets/factory.py](../src/glovita/datasets/factory.py)

For bag-style data, the dataloader pads bags within a batch and returns:

- `features`: padded tensor `(B, N_max, D)`
- `mask`: boolean tensor `(B, N_max)`

This is intended for bag-aware heads such as `clam`.

Optional HDF5 datasets and loader options:

- `case_ids`: shape `(B,)` (or `(N,)` for instance features), strings; one id per
  sample/bag. When present they are exposed as `dataset.case_ids` and used by
  the explanation and inference tools to name cases.
- `data.preload true`: read each feature file into memory once instead of
  reopening it for every sample. Samples are returned as copies, so in-place
  changes of a sample never alter the cache.
- `data.standardize_features true`: per-channel mean and std over all
  training instances (float64 accumulation, std floored at `1e-6`) are
  computed once and applied as `(x - mean) / std` to train, val and test.
  With `preload` the cached arrays are standardised once; otherwise every
  sample is standardised when it is read.

Cross-validation folds: the feature file paths may contain `{fold}`, which is
replaced by `data.fold` (`glovita_train` sets it for each of
`training.cv_folds`), e.g. the `fold_<k>/train.h5` layout written by
`glovita_extract_bags`:

```bash
--data.train_features_file /path/to/bags/fold_{fold}/train.h5 \
--data.val_features_file /path/to/bags/fold_{fold}/val.h5 \
--data.test_features_file /path/to/bags/test.h5
```

Without a `{fold}` placeholder only `data.fold` unset or `0` is accepted.
Without `test_features_file` there is no test loader (`None`); the val file is
never reused as test data.

## Training Examples

### Standard Classification On Feature Files

```bash
glovita_train \
  --dataloading.batch_size 512 \
  data:precomputed_features_config \
  --data.data_root_dir . \
  --data.num_classes 1000 \
  --data.train_features_file /path/to/train_features.h5 \
  --data.val_features_file /path/to/val_features.h5 \
  model.encoder:precomputed_encoder_config --model.encoder.feature_dim 1536 \
  model.head:classification_head_config
```

### MIL With CLAM On Bag Files

```bash
glovita_train \
  --dataloading.batch_size 8 \
  data:precomputed_features_config \
  --data.data_root_dir . \
  --data.num_classes 2 \
  --data.train_features_file /path/to/train_bags.h5 \
  --data.val_features_file /path/to/val_bags.h5 \
  model.encoder:precomputed_encoder_config --model.encoder.feature_dim 1024 \
  model.head:clam_head_config --model.head.variant sb --model.head.instance_eval
```

If a separate test file exists:

```bash
--data.test_features_file /path/to/test_features.h5
```

## Important Notes

- `data.data_root_dir` is part of the shared data schema but is not used
  for feature loading in the same way as image datasets
- `data.num_classes` must be set explicitly
- `model.encoder.feature_dim` must match the stored feature dimension
- augmentations are not used for `precomputed_features`
- `clam` consumes raw bag features directly, so `model.feature_aggregation_method`
  is ignored for that head

## Feature Extraction

`glovita_extract_features` writes the same HDF5 format.

It supports:

- explicit config mode
- checkpoint reconstruction mode

### Explicit Config Mode

```bash
glovita_extract_features \
  --method joint \
  --output_dir ./precomputed_features \
  --dataloading.batch_size 128 \
  data:cifar10_config --data.data_root_dir ./data \
  model:model_config \
  model.encoder:timm_encoder_config --model.encoder.type vit_base_patch16_224 \
  model.head:classification_head_config
```

### Checkpoint Reconstruction Mode

```bash
glovita_extract_features \
  --checkpoint_path ./experiments/cifar10/my_run/0/checkpoints/last.pt \
  --output_dir ./precomputed_features \
  --output_filename "{checkpoint}_{dataset}_{split}_{method}.h5"
```

In checkpoint mode, the script:

1. finds `config.json` next to the checkpoint run directory
2. reconstructs the saved model and PEFT configuration
3. loads checkpoint weights
4. extracts features from the selected split(s)

## Extraction Options

Important extraction fields:

- `method` (default: `joint` for token encoders, `avg` = the pooled features as
  returned for all others)
  - `cls_token`
  - `avg`
  - `sum`
  - `mean_all`
  - `joint`
- `split`
  - `train`
  - `val`
  - `test`
  - or all when unset
- `precision`
- `compression`
- `output_dir`
- `output_filename`
- `overwrite` (an existing output file is an error without it)
- `use_eval_transform_for_train`

Notes:

- `joint` corresponds to concatenated CLS-token + average patch-token features;
  `cls_token` and `joint` need an encoder with a CLS token, and register tokens are
  never pooled
- `peft` defaults to `full_finetuning`
- by default, extraction uses the evaluation transform for the train split as well
  (`augmentation.train_uses_test_policy`), so train features are deterministic
- every split is read in dataset order without shuffling or dropped batches; the
  files store `case_ids` (dataset case ids, image paths relative to the image
  folder, or indices), labels in their own type (class indices, multi-hot rows or
  float targets) and the dataset, split, method, fold and checkpoint as attributes
- a split the dataset does not have (e.g. no test split) is skipped with a message

## Output Filename Template

If `--output_filename` is unset, the script uses:

```text
agg_{method}_{model}_{dataset}_fold{fold}_{source}_{split}_size{imgsize}_float{precision}.h5
```

Supported placeholders:

- `method`
- `model`
- `dataset`
- `fold`
- `source` (`run<hash of the run directory>-<checkpoint>` or `pretrained`)
- `run` (hash of the run directory)
- `split`
- `imgsize`
- `precision`
- `checkpoint`

Two splits that map to the same file name are an error.

## Related Docs

- [mil.md](mil.md): MIL/CLAM path for bag features
- [../README.md](../README.md): main config and CLI model
