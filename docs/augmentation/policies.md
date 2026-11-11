# Augmentation Policies

This document explains how augmentation is organized in the current GloViTa
runtime, how policy selection works from the CLI, and how to add new shared or
dataset-specific policies.

## Design Intent

Augmentation is split into three layers on purpose:

1. user-facing override surface in [configs/augmentation.py](../../src/glovita/configs/augmentation.py)
2. dataset-specific defaults in [configs/data.py](../../src/glovita/configs/data.py)
3. implementation code in [src/glovita/augmentation/policies](../../src/glovita/augmentation/policies)

Why this split exists:

- users should be able to inspect defaults in config classes
- implementation details should live next to augmentation code, not in config
- dataset defaults should be easy to find without reading registry logic

## Where Things Live

Important files:

- [../../src/glovita/configs/augmentation.py](../../src/glovita/configs/augmentation.py): user-facing augmentation override block
- [../../src/glovita/configs/data.py](../../src/glovita/configs/data.py): per-dataset default `train_policy` and `test_policy`
- [../../src/glovita/augmentation/policies/registry.py](../../src/glovita/augmentation/policies/registry.py): resolves policy names to builders
- [../../src/glovita/augmentation/policies/two_dim/defaults.py](../../src/glovita/augmentation/policies/two_dim/defaults.py): shared 2D policies
- [../../src/glovita/augmentation/policies/three_dim/defaults.py](../../src/glovita/augmentation/policies/three_dim/defaults.py): shared 3D policies
- [../../src/glovita/augmentation/policies/dataset_specific](../../src/glovita/augmentation/policies/dataset_specific): dataset-specific policy modules

## User-Facing Config

The augmentation config block is:

- `data.augmentation`

Key fields:

- `train_policy`
- `test_policy`
- `image_size`
- `resize_size`
- `crop_size`
- `cutout_size`
- `patch_size`
- `mean`
- `std`
- `train_uses_test_policy`
- `train_kwargs`
- `test_kwargs`

Runtime behavior:

- dataset config provides default train/test policy names
- encoder preprocessing may fill in unset size/normalization fields
- explicit augmentation values always override encoder-derived defaults
- `train_uses_test_policy=True` gives the train split the resolved test
  transform (same policy, same kwargs). Feature extraction uses it so that
  train features are not augmented.
- `patch_size` is the 3D crop shape of 3D policies. 2D encoders' token patch
  sizes (ViT patch 14/16) are never passed to the policies.

## Shared Policy Names

### Shared 2D Train Policies

Defined in [two_dim/defaults.py](../../src/glovita/augmentation/policies/two_dim/defaults.py):

- `default_2d_1`
- `default_2d_2`
- `default_2d_3`
- `default_2d_4`
- `default_2d_5`
- `default_2d_randaugment`

The intent is progressive strength:

- `default_2d_1`: close to evaluation-style preprocessing
- `default_2d_2`: mild geometric augmentation
- `default_2d_3`: moderate geometry + color
- `default_2d_4`: stronger and broader perturbations
- `default_2d_5`: the most aggressive shared 2D default

### Shared 2D Test Policy

- `shared_default_2d`

### Shared 3D Train Policies

Defined in [three_dim/defaults.py](../../src/glovita/augmentation/policies/three_dim/defaults.py):

- `default_3d_1`
- `default_3d_2`
- `default_3d_3`
- `default_3d_4`
- `default_nnunet`
- `default_nnunet_DA5`
- `default_nnfoundation`

### Shared 3D Test Policies

- `shared_default_3d`: center crop / pad to `patch_size` when it is set,
  otherwise the volume unchanged
- `default_nnfoundation`: center crop / pad to `patch_size` (128^3 when unset)

### 3D Assumptions And Kwargs

The 3D policies (batchgeneratorsv2) expect a channel-first volume that is
already intensity-normalized per channel (z-scored, as nnU-Net does). Gaussian
noise variances, brightness/contrast/gamma ranges and the zero padding of
regions outside the volume are tuned for z-scored data. The 3D policies take no
`mean`/`std`; setting them explicitly with a 3D dataset produces a warning.
Integer and half-precision volumes are cast to float32.

All train policies take a random crop of `patch_size` (nnU-Net style;
`default_3d_1` only crops, without other augmentation). Without `patch_size`
they crop 128^3.

Policy kwargs (pass them as a JSON object with `train_kwargs` / `test_kwargs`):

- `mirror_axes` (train, default `[0, 1, 2]`): spatial axes that may be flipped.
  Mirroring swaps left and right: restrict it (e.g. `[0, 1]`, or `[]`) when
  labels depend on laterality.
- `spacing` (train; for `generic_3d_dataset` read automatically from
  `dataset.json`, see below; otherwise unset), `anisotropy_threshold` (default 3): when
  max/min of `spacing` exceeds the threshold (or, without `spacing`, max/min of
  `patch_size`, nnU-Net's do_dummy_2D_data_aug rule), rotations and scaling are
  restricted to the plane of the high-resolution axes and low-resolution
  simulation leaves the low-resolution axis alone. Isotropic data and patches
  keep full 3D rotations.
  For `generic_3d_dataset` the spacing comes from `dataset.json`
  (`median_spacing`, else a numeric `spacing`, both in the volumes' spatial
  axis order, e.g. `[z, y, x]` for `(C, z, y, x)` arrays), or, when neither is
  numeric, from the median of the per-case `spacing` in the `.b2nd` metadata.
  An explicit `train_kwargs.spacing` overrides it.
- `rotation_axes` (train, default unset = all axes, or the low-resolution axis
  for anisotropic data): axes to rotate around.
- `padding_mode_image` (`"zeros"`, `"constant"`, `"border"`, `"reflection"`)
  and `padding_value_image` (train and test): how regions outside the volume
  are filled. A nonzero `padding_value_image` implies `"constant"`; use it when
  the data is not zero-centred (e.g. the background value of unnormalized CT).

Example:

```bash
glovita_train ... \
  --data.augmentation.train_policy default_nnunet \
  --data.augmentation.patch_size 64 160 160 \
  --data.augmentation.train_kwargs '{"mirror_axes": [0, 1], "spacing": [3.0, 0.8, 0.8]}'
```

### 2D Channels And Pixel Types

2D policies fit `mean`/`std` to each image's channel count: matching counts
are used as they are, a single value is used for every channel, and any other
count (e.g. ImageNet RGB statistics on a grayscale or 4+-channel image) is
replaced by the average of the given values for every channel. uint8 images
are scaled by 1/255, uint16 by 1/65535; float images (and CHW tensors) are
taken to be on the 0..255 scale of glovita's native image loading. The
albumentations-based policies (`default_2d_1`..`default_2d_5`,
`shared_default_2d`, AID, PCam, ChestXray14) handle grayscale, RGB and
multi-channel uint8/uint16/float input; for images with 2 or 4+ channels
colour jitter only changes brightness/contrast per channel.

RandAugment / AutoAugment (`default_2d_randaugment`, all CIFAR and ImageNet
policies except `timm_randaugment`) run as float tensor ops
([randaugment.py](../../src/glovita/augmentation/policies/two_dim/randaugment.py)):
any channel count, uint8/uint16/float input, with full float precision (16-bit
data is never quantised to 8 bits). Images are converted to float CHW in [0, 1]
with the scale above; float images outside [0, 255] (e.g. `intensity="raw"`)
raise a `ValueError`. The ops follow PIL's definitions (8-bit inputs agree with
PIL within about one grey level) with these generalisations:

- shear uses bilinear instead of bicubic interpolation (no tensor bicubic affine);
- contrast blends towards the mean luma for RGB and the mean over all channels
  otherwise; colour (saturation) is the identity for non-RGB images;
- posterize / solarize act on the 8-bit scale (`x * 255`); posterize to 8 bits
  is the identity;
- autocontrast stretches each channel to [0, 1]; equalize uses PIL's 256-level
  lookup table per channel, interpolated between levels;
- fill colours (0..255 RGB) are fitted to the channel count like `mean`/`std`.

`timm_randaugment` stays on timm's PIL implementation: 8-bit grayscale or RGB
only (other input raises a `ValueError`).

## Dataset-Specific Defaults

Dataset defaults live in [configs/data.py](../../src/glovita/configs/data.py), not in the augmentation registry.

Examples:

- `Cifar10Config`
  - `train_policy="randaugment"`
  - `test_policy="default"`
- `ImagenetConfig`
  - `train_policy="randaugment_448"`
  - `test_policy="default_448"`
- `ChestXRay14Config`
  - `train_policy="default_2d_2"`
  - `test_policy="shared_default_2d"`

This is intentional. A user should be able to inspect dataset defaults without
reading augmentation implementation code.

Dataset-specific notes:

- CIFAR: the native policies work at 32 px. When `image_size` is not 32 (e.g.
  from a pretrained encoder), images are upscaled to `image_size` first, in
  both the train policies and the `default` test policy; crop padding and the
  default cutout size (`image_size // 2`) scale along.
- AID: `aid_large_crop` and the `default` test policy crop `crop_size` (600) of
  an image resized to `resize_size` (640) and resize the crop to `image_size`.
  An encoder only sets `image_size` there; an explicit `resize_size` without
  `crop_size` keeps the 600/640 ratio.
- ImageNet: `default_448` resizes the shorter side to `round(448 / 0.875)`
  before the center crop, like `default_224`.
- ChestXray14: the `dataset_specific` train policy avoids vertical flips and
  large rotations (+-10 deg, mild scale/shift, brightness/contrast).

## Runtime Resolution

At runtime, the path is:

1. dataset config provides default policy names
2. CLI may override them via `data.augmentation.*`
3. the augmentation registry validates and resolves the names
4. the registry resolves each builder's kwargs from these layers, lowest
   priority first:
   - the builder's signature defaults
   - the train policy's own defaults (`TrainPolicySpec.default_kwargs`); its
     `image_size`/`resize_size`/`crop_size`/`mean`/`std` also reach the test
     builder, so changing only the train policy keeps train and test matching
   - encoder preprocessing defaults (`image_size`, `resize_size`, `mean`,
     `std`, 3D `patch_size`) from `glovita.models.preprocessing`: timm
     encoders use their data config at the configured `model_kwargs` (e.g.
     `img_size`), without pretrained weights only the sizes; `mean`/`std` are
     fitted to the encoder's `input_channels` (averaged when the counts
     differ); Curia, which z-scores each image itself (`normalize="zscore"`),
     sets mean 0 / std 1, i.e. only 8-bit inputs are scaled to [0, 1]
   - explicit `data.augmentation.*` values and `train_kwargs`/`test_kwargs`

Sizes are kept consistent between the layers:

- when `image_size` comes from a higher layer than `resize_size` (e.g. an
  explicit `--data.augmentation.image_size 448` with an encoder's resize of
  236), `resize_size = round(image_size / 0.875)`
- policies with their own resize/crop pair (`crop_size`, AID) ignore an
  encoder's `resize_size`; an explicit `resize_size` without `crop_size`
  derives the crop with the policy's ratio
- `resize_size < image_size` (or `crop_size > resize_size`) raises a
  `ValueError` at build time, and so do train/test policies that disagree on
  `image_size`, `mean`, `std` or `patch_size`, or of which only one resizes
- `train_kwargs`/`test_kwargs` keys the selected policy does not accept
  (e.g. misspellings) raise; explicit shared values that no selected policy
  uses produce a warning

The dataset factory ([../../src/glovita/datasets/factory.py](../../src/glovita/datasets/factory.py))
merges encoder defaults and explicit values into one dict; encoder values are
tagged (`glovita.augmentation.policies.metadata.mark_encoder_default`) so the
registry still knows which is which.

## CLI Examples

### Override Only The Train Policy

```bash
glovita_train \
  data:chest_x_ray14_config --data.data_root_dir /data/ChestXray14 \
  --data.augmentation.train_policy default_2d_4 \
  model.encoder:timm_encoder_config model.head:classification_head_config
```

### Override Both Policies And Sizes

```bash
glovita_train \
  data:imagenet_config --data.data_root_dir /data/ILSVRC \
  --data.augmentation.train_policy randaugment_224 \
  --data.augmentation.test_policy default_224 \
  --data.augmentation.image_size 224 \
  --data.augmentation.resize_size 256 \
  model.encoder:timm_encoder_config model.head:classification_head_config
```

### Change A Shared Value

`cutout_size` is part of the shared schema:

```bash
glovita_train \
  data:cifar10_config --data.data_root_dir ./data \
  --data.augmentation.cutout_size 12 \
  model.encoder:timm_encoder_config model.head:classification_head_config
```

### Pass Policy-Specific Escape-Hatch Values

```bash
glovita_train \
  data:generic3d_dataset_config --data.data_root_dir /data/my3d \
  --data.augmentation.train_kwargs '{"mirror_axes": [0, 1]}' \
  model.encoder:residual_encoder_config model.head:classification_head_config
```

Use `train_kwargs` and `test_kwargs` only for genuinely policy-specific values
that are not worth promoting into the shared schema.

## Adding A New Dataset-Specific Policy

To add a dataset-specific policy module:

1. Create or update:
   - `src/glovita/augmentation/policies/dataset_specific/<dataset>.py`
2. Export:
   - `SPATIAL_DIM`
   - `TRAIN_POLICIES`
   - `TEST_POLICIES`
3. Set dataset defaults in the matching config class in:
   - [configs/data.py](../../src/glovita/configs/data.py)

The registry does not own dataset defaults. It only resolves available policy
names and builders.

## Adding A New Shared Policy

For a new shared 2D or 3D policy:

1. Add the builder to:
   - [two_dim/defaults.py](../../src/glovita/augmentation/policies/two_dim/defaults.py)
   - or [three_dim/defaults.py](../../src/glovita/augmentation/policies/three_dim/defaults.py)
2. Export it in:
   - `TRAIN_POLICIES`
   - or `TEST_POLICIES`
3. Add the policy name to the type alias in:
   - [configs/augmentation.py](../../src/glovita/configs/augmentation.py)

That last step matters because policy names are part of the typed user-facing
config surface.
