# Dataset Structure And Split Conventions

This document describes the dataset structure expected by the current GloViTa
runtime.

## Design Principle

Datasets in the active runtime are plain PyTorch `Dataset` classes.

They are assembled centrally in:

- [../../src/glovita/datasets/factory.py](../../src/glovita/datasets/factory.py)

The goal is:

- no duplicated train/val/test orchestration per dataset
- a small number of dataset construction patterns that the factory can reuse

## The Three Main Dataset Styles

### 1. Built-In Torchvision Datasets

These do not rely on `splits.json`:

- CIFAR-10
- CIFAR-100
- ImageNet

They are built through dedicated branches in the dataset factory. They have no
cross-validation folds, and their official validation/test set is used as both
val and test (stated in their config descriptions).

### 2. Generic Image Dataset

The runtime now also provides a reusable generic image dataset:

- `dataset="generic_image_dataset"`

This is intended for common image-dataset layouts where users should not need to
write a custom dataset class.

Supported split sources:

- `splits_json`
- `subdirs`

Supported label sources:

- `folder`
- `json`
- `csv`

Supported target types:

- scalar multiclass classification
- scalar regression

It does not currently implement generic multilabel parsing.

JSON/CSV labels may be class indices (`1`, `"1"`, `"1.0"`) or class names
(`"cat"`). Names map to their position in `data.class_names`, or, without
`class_names`, to their index among the sorted names found in the labels file.
Folder labels take the first directory below `images_dir` (below
`images_dir/<split name>` when the path contains a split folder); the class list
is discovered from the same resolved paths, and an image that is not inside a
class directory is an error.

`dataset.case_ids` are the image paths relative to `images_dir`, without
suffix, with `/` separators (e.g. `cat/cat_001`).

### Image Bit Depth And Channels

All 2D image datasets load images through
[`glovita.datasets.image_io.load_image`](../../src/glovita/datasets/image_io.py):

- `data.channels rgb` (default): 8-bit RGB PIL images, as the 2D augmentation
  policies expect. 8-bit images are converted exactly as before; 16-bit and
  float images are rescaled to [0, 255] (never clipped); greyscale is repeated
  three times; more than three channels is an error.
- `data.channels native`: float32 `(H, W, C)` arrays with the stored channels
  (TIFFs read with `tifffile`, any channel count). The augmentation policy must
  accept arrays with that many channels (and `mean`/`std` of that length).
- `data.intensity`: `dtype` (default; integer images scaled from their dtype
  range to [0, 255], floats unchanged), `minmax` (each image scaled to
  [0, 255]) or `raw` (stored values, needs `channels native`).

`generic_image_dataset` has `channels`/`intensity` as config fields; the
split-aware repo datasets accept them through `data.dataset_kwargs`.

This path is implemented in:

- [../../src/glovita/datasets/generic_image_dataset.py](../../src/glovita/datasets/generic_image_dataset.py)

For preprocessed 3D volumes there is also:

- `dataset="generic_3d_dataset"`

It reads `num_classes` and `subtask` from a `dataset.json` (plus, optionally,
`median_spacing` or a numeric `spacing` in the volumes' spatial axis order,
which the 3D train policies use for anisotropy-aware augmentation),
labels from `labels.json` (one-hot / integer for multiclass, multi-hot for
multilabel), and accepts a single split or a list of per-fold splits in
`splits.json`. Volumes are returned as float32 whatever their stored dtype; a
channel-less `(X, Y, Z)` volume gets a leading channel axis of size 1. See
[../nnfoundation.md](../nnfoundation.md), and
[../preprocessing_3d.md](../preprocessing_3d.md) for creating such a dataset from raw volumes.

### 3. Split-Aware Repo Datasets

Most repo datasets follow a split-aware pattern:

- a plain `Dataset` class in `src/glovita/datasets/<name>.py`
- a `splits.json`
- usually a `labels.json`

These are built via `_build_generic_split_datasets(...)` in the dataset factory.
They share `SplitFileImageDataset`
([../../src/glovita/datasets/split_image_dataset.py](../../src/glovita/datasets/split_image_dataset.py)),
so split/fold selection, image loading and targets behave the same for all of
them; each module only defines how a sample id becomes an image path and a
label. ChestXray14 is multilabel: `labels.json` holds multi-hot lists over its
14 findings ("No Finding" = all zeros), as written by
`glovita.datasets.helpers.chestxray14_split`.

## Generic Image Dataset Layouts

### A. split file + external labels

Example:

```text
dataset_root/
├── images/
│   ├── cat/
│   │   └── cat_001.jpg
│   └── dog/
│       └── dog_001.jpg
├── splits.json
└── labels.json
```

Example `splits.json`:

```json
{
  "train": ["cat/cat_001.jpg"],
  "val": ["dog/dog_001.jpg"]
}
```

Example `labels.json`:

```json
{
  "cat/cat_001.jpg": 0,
  "dog/dog_001.jpg": 1
}
```

### B. split subdirectories + folder labels

```text
dataset_root/
└── images/
    ├── train/
    │   ├── cat/
    │   └── dog/
    ├── val/
    │   ├── cat/
    │   └── dog/
    └── test/
        ├── cat/
        └── dog/
```

In this case:

- `split_source=subdirs`
- `label_source=folder`

No `splits.json` or `labels.json` is required.

## Expected Split File Contract

For the current datasets, the standard split file looks like:

```json
{
  "train": ["sample_a", "sample_b"],
  "val": ["sample_c"],
  "test": ["sample_d"]
}
```

Important points:

- the exact sample IDs are dataset-specific
- some datasets use image-relative paths
- some datasets use sample IDs that the dataset class resolves internally

If `test` is missing:

- the test dataset and test loader are `None` (the validation set is never
  silently reused as test data); tools that need a test split fail with a clear
  error or skip it

## Cross-Validation Folds

`data.fold` is honoured by every dataset (rules in
[../../src/glovita/datasets/splits.py](../../src/glovita/datasets/splits.py)).
`glovita_train` sets it to `0..cv_folds-1` when `training.cv_folds > 1`.
A split file may contain:

- a single split (`{"train": [...], "val": [...], "test": [...]}`): one fold
  named `0`; `data.fold` unset or `0` selects it, any other fold is an error
- a list of per-fold splits, `data.fold` is the list index:

```json
[
  {"train": ["a", "b"], "val": ["c"], "test": ["d"]},
  {"train": ["b", "c"], "val": ["a"], "test": ["d"]}
]
```

- a dict of per-fold splits, `data.fold` is the key:

```json
{
  "0": {"train": ["a", "b"], "val": ["c"]},
  "1": {"train": ["b", "c"], "val": ["a"]}
}
```

With several folds, `data.fold` must be set (a file with exactly one fold also
works without it); negative, out-of-range or unknown folds are errors.
Datasets without folds (CIFAR, ImageNet, `split_source=subdirs`, precomputed
feature files without `{fold}` in their paths) reject any fold other than `0`.

## labels.json / labels.csv

Most custom datasets also use a `labels.json` file, typically of the form:

```json
{
  "sample_a": 0,
  "sample_b": 1
}
```

Again, the exact key convention is dataset-specific. The dataset class owns the
mapping logic.

The generic image dataset also supports a CSV labels file. The relevant config
fields are:

- `path_column`
- `label_column`

## Recommended Dataset Directory Layout

The runtime does not enforce one single universal directory tree, but the
following pattern is recommended for split-aware custom datasets:

```text
<dataset_root>/
├── images/                # or any dataset-specific raw-data directory
├── splits.json
├── labels.json
└── class_map.json         # optional helper file
```

The important part is not the exact folder name. The important part is that the
dataset class and split file agree on how to resolve sample IDs.

## How The Dataset Factory Uses The Split Files

The generic path in [factory.py](../../src/glovita/datasets/factory.py) does the following:

1. resolve train/test transforms
2. instantiate the dataset class with:
   - `split="train"`
   - `split="val"`
   - optionally `split="test"`
   - `fold=data.fold`
3. pass `split_file="splits.json"` unless `data.dataset_kwargs.split_file` is set
4. check whether a `test` split exists in the selected fold (else test is `None`)
5. check the labels of all splits against `data.num_classes`
   (multiclass: indices in `0..num_classes-1`, `0/1` for `num_classes=1`;
   multilabel: multi-hot rows of length `num_classes`)
6. optionally subsample the training set (`data.data_fraction`, default: full
   data); the subset is stratified by class when the labels are single class
   indices with at least two samples per class, otherwise drawn at random with
   a warning, and keeps at least one sample
7. build dataloaders; `dataloading.sampler class_balanced` draws training
   samples with replacement weighted by inverse class frequency (multilabel:
   frequency of the sample's rarest positive label, samples without positives
   form their own group; not available for regression)

So the dataset class contract is simple:

- accept `split`
- accept `transform`
- accept `split_file` and `fold`
- expose `.labels` as a numpy array (class indices, multi-hot rows, or floats
  for regression)

## Adding A New Dataset

For a new dataset, decide first whether the generic path is enough.

### Reuse The Generic Image Dataset When:

- samples are ordinary image files
- labels are scalar targets
- splits come from a split file or split subdirectories
- labels come from folder names, JSON, or CSV

### Write A Custom Dataset Class When:

- the dataset has custom metadata resolution
- you need grouped or patient-level logic
- you decode videos or volumes
- one sample contains multiple files
- targets are more complex than one scalar per sample

For a new custom split-aware dataset:

1. Add a config class in [../../src/glovita/configs/data.py](../../src/glovita/configs/data.py)
2. Add a dataset class in `src/glovita/datasets/<name>.py`
3. Add a factory entry in [../../src/glovita/datasets/factory.py](../../src/glovita/datasets/factory.py)
4. Add augmentation defaults and, if needed, policy implementations

If your dataset follows the standard split-aware pattern, try to reuse:

- `_build_generic_split_datasets(...)`

rather than writing a new custom builder.

## Dataset-Specific Constructor Args

If a dataset needs special constructor arguments that are not part of the shared
data schema, use:

- `data.dataset_kwargs`

Example:

```bash
glovita_train \
  data:<your_dataset_config> --data.data_root_dir /data/YourDataset \
  --data.dataset_kwargs '{"some_flag": true}' \
  model.encoder:timm_encoder_config model.head:classification_head_config
```

This is the same escape-hatch design used elsewhere in the project:

- keep common parameters explicit
- use typed `*_kwargs` only for the rare family-specific extras

## Notes On Existing Docs

For runtime behavior, the source of truth is:

- [../../src/glovita/configs/data.py](../../src/glovita/configs/data.py)
- [../../src/glovita/datasets/factory.py](../../src/glovita/datasets/factory.py)
- the dataset class itself
