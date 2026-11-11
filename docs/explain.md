# Explaining Predictions

`glovita_explain` ([explain.py](../src/glovita/cli/explain.py)) explains trained
classification runs. It reads each run's `config.json` and picks the matching path:

- **MIL runs** on bags of precomputed features (heads `clam`, `bag_pool`;
  [mil_run.py](../src/glovita/explain/mil_run.py)): which instances (patches, slices, ...)
  speak for or against a class, optionally split further into encoder tokens or carried
  through the encoder down to the pixels/voxels. See [MIL Runs](#mil-runs).
- **End-to-end runs** on images (any encoder with a classification head, multi-class or
  multilabel; [model_run.py](../src/glovita/explain/model_run.py)): which voxels or pixels
  speak for or against a class. See [End-to-End Runs](#end-to-end-runs).

Both paths explain the same score, can measure faithfulness, compare the explanations
with segmentation masks when there are any, draw figures and write the same outputs.
Options that apply to one path only are marked "MIL:" or "End-to-end:" in
`glovita_explain --help`. Nothing in the command is tied to a dataset: masks, case
tables, images and token maps are used when they exist and skipped otherwise.

Every run under `--exp_dir` is explained on its own. Runs that cannot be explained
(regression, linear probes on precomputed instance features) are skipped with a message;
a run that fails is reported with its traceback, the other runs continue, and the command
exits with status 1 at the end. `summary.json` records `skipped` / `error` for such runs.

## Common Concepts

**The explained score.** Every method explains one score per case, `target @ logits`.
By default that is the logit of the explained class minus the mean of the other logits;
for two classes it is `logit_1 - logit_0`, explained for class 1, and for more classes
the predicted class is explained (`--target_class`, `--contrast`). Multilabel runs explain
the logit of one label (`--target_class`, default: the most probable label; the contrast is
always `none`); their `label` / `prediction` columns are that label's presence (p > 0.5).
Signed methods give positive values to evidence for the class and negative values to
evidence against it.

**Faithfulness** (`--faithfulness`, off by default). Instances (MIL) or image blocks
(end-to-end) are removed in the order of their relevance for the explained score, most
relevant first (MoRF: the score should fall fast) and least relevant first (LeRF: it
should stay). Where the explained score is two-sided it is oriented towards the
prediction: for two classes (contrast `rest`) and multilabel labels, a case predicted as
the other class (label absent) is measured for that prediction, i.e. with the score and
the signed relevances negated. A class chosen with `--target_class` in a multi-class task
is measured for that class, whatever the prediction. Per case and method the table holds the areas under both curves and
`srg = aupc_lerf - aupc_morf` (higher is more faithful), plus a random ordering as a
baseline. It needs no labels, masks or images, and the printed summary averages `srg`
over correctly classified cases. It is off by default because it costs
`2 × faithfulness_steps` forward passes per method and case, which dominates the
runtime of large end-to-end models. **Turn it on for final evaluations**: it is the
check that tells which explanation method can be trusted for a model.

**Region agreement (masks).** If `<root>/<masks_dir>/<case>` (default `masks/`) holds a
label map on the image grid, or on a coarser grid with the same extent (e.g. a slide mask
at a lower resolution; it is scaled to the image), the relevances are compared with a target region
(`--target_labels`, e.g. the lesion; default: every non-zero label, i.e. a binary
mask) and an optional context region (`--context_labels`, e.g. the organ), for every
case in which the region is not empty:

- `<method>_target_chance`: fraction of instances (MIL) or blocks (end-to-end)
  overlapping the region, i.e. what a uniform explanation would put there
- `<method>_target_share`: share of the positive evidence (attention: of the attention)
  on them
- `<method>_target_auroc`: do region instances/blocks get higher relevance than the others
- `<method>_target_top1`, `_top3`: does the most relevant instance/block (or one of the
  three most relevant) overlap the region

The same columns exist with `context` instead of `target`. `--group_by` summarises all
columns by columns of a case table (default `<root>/cases.csv`, `--case_table`), e.g.
scanner or centre.

**Figures** are drawn for `--num_figures` cases (the most confident of every
label/prediction cell) or exactly the `--figure_cases`, with `--figure_method`
(default `lrp`). 3D images get orthogonal planes through the strongest evidence for
and against the class (red: for, blue: against, transparent near zero), target
(yellow) and context (white, dashed) contours, and a relevance profile along the
slicing axis (slice bags) or the first axis. A sign that holds less than 5% of the
absolute relevance gets no row of its own. Unsigned methods (`attention`) are drawn in a
single-hue map through their highest value and labelled with their name.
`--first_axis_up` draws the first axis upwards (z = superior for LPS-oriented volumes).

**Output.**

```text
output_dir/
├── <run>/per_case.csv              prediction, score and all metrics per case
├── <run>/summary.json              means over all cases, correct cases, labels and groups
├── <run>/relevance/<case>.npz      relevances per method (see the two paths)
├── <run>/figures/<case>.png
└── summary.json                    all runs
```

Case ids that contain folders (images in sub-folders, e.g. `cls0/img1`) are written as
`cls0__img1`. `<run>/summary.json` also holds `checks`: whether the LRP rules cover the
model (see [rule coverage](#rule-coverage)).

**Image and mask formats** ([readers.py](../src/glovita/explain/readers.py), picked from the
file suffixes or with `--image_format`): `blosc2` (`.b2nd`, channel first), `image`
(`.png`, `.jpg`, ...; palette masks give their label indices), `nifti` (`.nii`, `.nii.gz`;
returned in (z, y, x) order like SimpleITK and nnU-Net) and `slide` (whole-slide images and
other TIFFs: `.svs`, `.ndpi`, `.scn`, `.bif`, `.mrxs`, `.tif`, ...; through OpenSlide or
TiffSlide when installed, else tifffile for TIFF-based formats). Slides are only read at
the pyramid level that a figure or mask needs, never fully at level 0.

`--path_map OLD=NEW` rewrites path prefixes stored in run configs and data files, e.g.
when the data sits at another path than during training (another machine, a moved
folder): `--path_map /old/data/root=/new/data/root`.
`--case_ids` and `--max_cases` restrict the cases, e.g. to split a long run over several
jobs (each with its own `--output_dir`).

## MIL Runs

| method | signed | what it is |
|---|---|---|
| `lrp` | yes | xMIL-LRP (Hense et al., NeurIPS 2024): attention weights (AH-rule) and the norm of a cosine classifier (LN-rule) are held constant, so the score splits exactly over the instances: `sum(lrp) + bias = score` |
| `single` | yes | score of a bag that holds only that instance |
| `ig` | yes | integrated gradients on the projected instances (zero baseline) |
| `attention` | no | CLAM attention of the explained branch; not class-specific, reference only |
| `instance` | yes | CLAM instance classifier of the explained class |

All five run by default. Recent benchmarks found attention heatmaps almost always less
faithful than LRP, single-instance scores and integrated gradients, and LRP to be the
only method whose sign directly reads as evidence for or against a class (Jamshidi
Idaji, Hense et al., arXiv 2603.08328, 2026). `lrp` is therefore the default for figures.

Notes:

- `lrp` is exact for `clam` (single- and multi-branch, cosine or linear classifiers)
  and `bag_pool` (mean, max, mean_max); the per-case `lrp_conservation_error` checks it.
- Input gradients are degenerate for CLAM: its feature preparation (LayerNorm + L2
  norm) makes the head scale-invariant in the input features. `ig` is therefore
  computed on the projected instances. With a cosine classifier the zero baseline sits
  at a discontinuity, so IG does not sum exactly to the score.
- Bag files are read like the training run read them: variable-size bags (`bag_ptr` or
  `bag_lengths`) or fixed-size bags `(B, N, D)`, with the key names of the run's
  `dataset_kwargs`. Runs whose head does not take bags, or whose file holds single
  instances, are skipped.
- New heads get `lrp` by implementing `explain_instances(features, target)` and
  `lrp_linearized(features)` (see [clam.py](../src/glovita/models/heads/mil/clam.py),
  [bag_pool.py](../src/glovita/models/heads/mil/bag_pool.py)); `single` and `ig` work
  for any head that accepts `(B, N, D)` bags.
- Without masks the MIL path still produces relevances, faithfulness and figures;
  without images the figures show the relevance alone; without instance positions it
  produces relevances and faithfulness only.

### Sub-Patch Relevance (Tokens)

With `--token_relevance`, the LRP relevance of every instance of a case (or only of the
`--token_top_k` most positive and most negative ones) is split over the encoder's
output tokens. Splitting all instances keeps the figure comparable everywhere; with
`--token_top_k` the other instances stay spread uniformly over their boxes and look
weaker than they are. This works when the instance feature is the mean of the encoder
tokens, as for bags from `glovita_extract_bags` with nnFoundation encoders: PRIMUS gives
8³-voxel tokens, ResEnc its last-stage feature map. The instances keep the patch size
the encoder was trained on; the finer resolution comes from the tokens. The explained
patches are re-encoded from all image channels (one forward pass, no backward pass through
the encoder, at `--precision`), and the head is linearised as for `lrp`, so the split is
exact up to the share of the head's biases (`token_assigned_fraction_median`, per instance
in the `.npz`).
`token_feature_cosine_min` checks that the re-encoded features match the stored ones.
Features from a CLS token (e.g. Curia slice bags) cannot be split this way.

Token positions are those of the encoder's output tokens. After many attention layers a
token can also carry information from elsewhere in the patch, so token maps show where
the encoder holds the evidence, which is usually but not necessarily where it saw it.

Token relevance needs the images, an instance adapter for the bag file (see below; it
loads the encoder once for token and input relevance), the encoder described in the bag
file (`encoder_config` / `encoder_weights`, older files: `checkpoint`) and preferably a GPU (PRIMUS-X at 192³ on an RTX 3090: about
1.5 s per patch including the volume read, i.e. 1-3 minutes per case). By default only
the figure cases get token maps (`--token_cases all` for every case).

### Down to the Image (Input Relevance)

With `--input_relevance`, every instance's LRP relevance is carried through the encoder
that produced its feature onto the image. With the head linearised as for `lrp`, the
relevance of an instance is an affine function of its feature; the instance is
re-encoded from the image with the bag's encoder and this function is propagated through
the encoder (and its preprocessing) with the conservative LRP rules of the end-to-end
path ([rules.py](../src/glovita/explain/rules.py)). Summing over the instances gives a
relevance map of the case on the image grid, so CLS-token features (e.g. Curia slice
bags), which cannot be split into tokens, get pixel-level explanations too.

Instance adapters in [instance_input.py](../src/glovita/explain/instance_input.py)
reproduce the feature extraction of the bag files. The adapter is chosen by the bag file's
`extractor` attribute (written by the extractors; older files are recognised from their
attributes); bags of other extractors get instance relevances, faithfulness, masks and
figures, but no token or input relevance until an adapter is registered in
`INSTANCE_ADAPTERS` (an entry `name:*` matches every `name:<suffix>`).

- 3D patch bags of `glovita_extract_bags` with any of its encoders (nnFoundation,
  `residual_encoder`, `primus`; extractor `glovita_extract_bags` or
  `glovita_extract_bags:<encoder_type>`): the encoder is rebuilt from the bag file's
  `encoder_config` and `encoder_weights` exactly as the extraction built it (older
  nnFoundation files: from `checkpoint`), the patch is cropped from all image channels and
  padded as in the extraction, and the feature is the mean of the output tokens (PRIMUS)
  or of the last-stage feature map (ResEnc), so token relevance works for all of them.
  Encoders extracted without weights (random) cannot be rebuilt identically: the
  `input_feature_cosine_min` column shows it.
- 2D slice bags of `glovita_extract_slice_bags` (Curia): the slice is taken in the
  extraction's orientation and converted to HU (`zscore_mean`/`zscore_std` of
  `cases.csv`), then resized, clipped and z-scored per slice as in the extraction; the
  z-score denominator is held constant (LN-rule) and relevance is measured relative to the
  slice mean, so the map lies on the original slice grid.
- 2D tile bags (extractor `tiles`; whole-slide images or other 2D images): any glovita
  image encoder described by the `tile_*` attributes (see Whole-Slide Images). Tiles are
  read at their pyramid level, resized and normalised inside the explained function;
  relevance is measured relative to the pixel value that normalises to 0
  (`255 × tile_mean`), and the map lies on the level-0 grid downsampled to at most
  4096 × 4096 pixels (never finer than the read level). No token relevance.

Per case the table holds `input_feature_cosine_min` (re-encoded vs stored features),
`input_assigned_fraction` and `_median` (share of the instance relevance that reaches the
image; the rest stays with the encoder's biases, CLS token and position embeddings, about a
third reaches the pixels for Curia-2), `input_outside_share` (relevance on padding outside
the image) and the region metrics with the prefix `input_` on blocks of `--input_block`
voxels (at most the instance extent per axis, i.e. 1 × 8 × 8 for slices by default).
Before the first case, the rules are checked on the adapter's encoder with its constants
zeroed (`checks.input_rule_ratio` in `summary.json`, 1 if conservative; printed).
`relevance/<case>.npz` holds the block sums (`input_relevance`, `input_block`) and the
relevance per instance that reached the image (`input_assigned`); `figures/<case>_input.png`
draws the block sums on the image. The cases are those of `--token_cases`. Cost: about
35 s per case for Curia slice bags on an RTX 3090 (`--token_batch_size 16`); for
PRIMUS-X patches one LRP pass of about 5 s per patch.

### Instance Geometry

Instances are axis-aligned boxes in their case's image grid (full resolution; level 0 of
a slide pyramid). The bag HDF5 file describes them in its attributes:

- `instance_size`: one entry per image axis, `-1` = the full extent of that axis
  (a 3D patch: `[192, 192, 192]`, an axial slice: `[1, -1, -1]`, a slide tile of 256
  pixels at 20x read from a 40x slide: `[512, 512]`)
- `image_axes`: axis names, e.g. `zyx`, `yx`
- `coords_axes` (optional): the axis order of `coords` if it differs, e.g. `xy` for
  whole-slide tools that store (x, y) tile corners
- `images_dir`: image folder inside `data_root_dir`
- `data_root_dir`: root of the images and masks
- `extractor`: the extractor that wrote the file (selects the instance adapter)

`coords` holds the box starts `(N, ndim)` (fixed-size bags: `(B, N, ndim)`), or `(N,)`
indices along the single axis whose size is not `-1`. `glovita_extract_bags` and
`glovita_extract_slice_bags` write these attributes; older files are recognised from
`patch_size` and `plane`. MIL figures are drawn for 3D images (orthogonal planes) and 2D
images (an overlay of the instance relevance on the image, downsampled to at most
2048 × 2048 pixels).

### Whole-Slide Images

Bags of slide tiles (e.g. converted from CLAM or TRIDENT feature files) need
`instance_size` in level-0 pixels, `image_axes = "yx"`, `coords_axes = "xy"` for (x, y)
tile corners, and the slides in `<data_root_dir>/<images_dir>/<case><suffix>`. Masks
(e.g. tissue or tumour annotations rasterised as `.png` at a lower resolution, or a
pyramidal `.tif`) are scaled to the slide; without the slide, a mask is taken to be on
the level-0 grid. Figures draw the tile relevances on a pyramid level of at most
2048 × 2048 pixels.

Input relevance (`--input_relevance`) re-encodes the tiles; the bag file then describes
the tile encoder in these attributes (or glovita_explain gets them as `--tile_*` options,
which replace the file's, e.g. for bags converted from CLAM or TRIDENT):

| attribute | option | meaning |
|---|---|---|
| `extractor = "tiles"` | (implied by `--tile_encoder`) | selects the tile adapter |
| `tile_encoder` | `--tile_encoder` | glovita encoder config as JSON (like `model.encoder`, e.g. `{"encoder_type": "timm", "type": "vit_small_patch16_224"}`), or a path to a JSON file |
| `tile_encoder_weights` | `--tile_encoder_weights` | optional state dict of the encoder (or a glovita run checkpoint: its `encoder.` keys) |
| `tile_read_level` | `--tile_read_level` | pyramid level the tiles were read at (default 0); `instance_size` stays in level-0 pixels |
| `tile_size` | `--tile_size` | encoder input size after resizing the read tile (default: no resize) |
| `tile_mean`, `tile_std` | `--tile_mean`, `--tile_std` | normalisation of [0, 1] intensities (default ImageNet) |
| `tile_feature` | `--tile_feature` | stored feature from `forward_features`: `auto` (pooled output as is; tokens: CLS if the encoder has prefix tokens, else their mean), `pooled`, `cls`, `mean`, `patch_mean` |
| `tile_pad_value` | | value of pixels outside the slide (default 0, as OpenSlide pads) |

Tiles are read with OpenSlide or TiffSlide (`pip install -e .[explain]` installs
TiffSlide); with tifffile alone the tile's pyramid level is read whole once per case.
`input_feature_cosine_min` near 1 confirms that the re-encoded tiles match the stored
features (it is lower if the extraction's reading or preprocessing differed).

`relevance/<case>.npz` holds the relevance of every method per instance, the boxes and,
with tokens, `token_relevance`, `token_instances` and `token_size` (input relevance: see
above).

```bash
glovita_explain \
  --exp_dir /path/to/exp_dir/precomputed_features/<group> \
  --output_dir /path/to/explanations/<group> \
  --target_labels 1 --context_labels 4 5 --group_by scanner \
  --token_relevance --faithfulness
```

Pixel-level maps of a Curia slice-bag run:

```bash
glovita_explain \
  --exp_dir /path/to/exp_dir/precomputed_features/<curia_group> \
  --output_dir /path/to/explanations/<curia_group> \
  --target_labels 1 --context_labels 4 5 \
  --input_relevance --token_batch_size 16
```

## End-to-End Runs

Every case of the split is loaded exactly as in validation (the run's dataset and test
transform), and the explained score is attributed to the input:

| method | signed | cost per case | what it is |
|---|---|---|---|
| `lrp` | yes | one forward + backward | conservative LRP through the whole network ([rules.py](../src/glovita/explain/rules.py)) |
| `tokens` | yes | one forward | exact split over the encoder's output tokens when the pooled feature is their mean and the head is affine (nnFoundation PRIMUS: 8³-voxel tokens); skipped for other encoders |
| `ig` | yes | `ig_steps` (default 32) × LRP | integrated gradients from a constant input (`--baseline`) |
| `occlusion` | yes | one forward per block | score drop when a block of `--occlusion_size` (default 32) is set to `--baseline` |

`lrp` and `tokens` run by default. `ig` and `occlusion` are references and only run for
the first `--comparison_cases` (default 30) cases. `--baseline` (default 0) is the input
value of removed and occluded blocks and of the IG start point; 0 is the mean of z-scored
or mean/std-normalised images.

**Conservative LRP.** Gradient × input of a network whose non-linear parts are held
constant in the backward pass (Ali et al., ICML 2022, the rules AttnLRP builds on):
attention weights (AH-rule), the denominators of LayerNorm (also channels-first variants
such as ConvNeXt's `LayerNorm2d`), RMSNorm, GroupNorm and InstanceNorm (LN-rule), the gain
of element-wise activations such as GELU, SiLU, Mish, Hardswish, ELU, Softplus and Tanh
(identity rule; torch, timm and Hugging Face classes), sigmoid-type gates such as
squeeze-and-excitation (held constant like attention weights), and gated products such
as SwiGLU (timm, Hugging Face DINOv2) split their relevance half and half. ReLU-type
activations, linear, convolution and pooling layers need no rule. The forward pass is unchanged (`lrp_logit_deviation`
checks it). The input relevances add up to the score minus the share absorbed by biases
and other constants such as absolute position embeddings; `lrp_input_fraction` is the
part that reaches the input (about 0.55 for the fine-tuned PRIMUS-X). Attention must go
through `F.scaled_dot_product_attention`, as in timm, nnFoundation PRIMUS and Hugging Face
models (which are switched to the `sdpa` backend); other attention implementations are not
covered by the AH-rule.

<a id="rule-coverage"></a>**Rule coverage.** Rules never change the prediction: each patched module is compared
once with its own forward, and a module whose rule does not reproduce it keeps its own
forward. Before the first case the rules are checked on the model with its biases,
BatchNorm means and position/class tokens zeroed: then LRP must sum to the score.
`summary.json` holds `checks.lrp_rule_ratio` (1 if every non-linearity is covered) and
`checks.lrp_rules_conservative`; if the check fails, the modules without a rule, the
modules whose rule did not fit, and attention modules that bypass
`F.scaled_dot_product_attention` are printed. Checked to be exact: ResNet, RegNetY, ViT,
Swin, ConvNeXt (timm and torchvision), EfficientNet and MobileNetV3 (timm and
torchvision), Eva/PRIMUS, DINOv2 and ResEnc. Functional non-linearities (`torch.tanh(x)`
inside a forward) cannot be patched and show up as a failed check.

At the input layer gradient × input favours very bright and very dark voxels (air,
contrast agent, bone edges), so voxel maps show intensity edges. Sums over a patch do
not depend on that, which is why figures, faithfulness and mask metrics work on blocks.

**Blocks.** `--faithfulness_block` sets the block edge length (all axes). By default it
is the encoder's token size (from `tokens`) or its patch-embedding size (the first
convolution with stride = kernel > 1, as in ViTs), per axis (e.g. 2 × 16 × 16 for
tubelets), else 16 (CNNs). Faithfulness removes blocks,
the mask metrics count blocks (`chance` = share of blocks touching the region, plus
`<method>_<region>_voxel_share` and `_voxel_chance` at voxel level), and figures show
`lrp`/`ig` summed per block (`--figure_resolution voxels` for voxel maps, smoothed for
display by `--figure_smoothing`).

**Masks** are used when the model input is the raw image or its centre crop/pad, up to
an affine intensity transform (z-scoring, mean/std normalisation, scaling to [0, 1]),
which is checked on the first image channel of every case; transforms that resize or
resample skip the mask metrics. The images are found through the dataset's image folder
(`img_dir` or `images_root`), e.g. `.b2nd` volumes or `.png` files, and the masks under
`<root>/<masks_dir>` with the same relative path.

**Precision and memory.** `--precision auto` (default) runs bf16 on GPUs with native
bf16 (Ampere and newer) and fp16 on older ones, where the memory-efficient attention
kernels do not run in bf16; fp16 runs record `logit_fp32_deviation` against an fp32
pass for the comparison cases. All passes zero-pad attention heads whose size the
efficient kernels reject (PRIMUS-X: 66), which does not change the result but avoids
materialising the full attention matrix (11 GiB at 192³). With `--grad_checkpointing`
(default) transformer blocks are recomputed in the LRP backward pass. Measured for the
fine-tuned PRIMUS-X at 192³: LRP about 5.5 s and 5.3 GiB per case on an RTX 3090 (bf16);
about 16 GB VRAM at full GPU utilisation on A100/L40S including faithfulness with
`--perturbation_batch_size 8`; about 2.5 minutes per case with faithfulness on an RTX 2080
(fp16). Cases with `ig` and `occlusion` take about 4 minutes on A100/L40S.

**Output.** `relevance/<case>.npz` holds the logits, the token relevances
(`relevance_tokens`, `token_size`), the block sums of every method (`blocks_<method>`,
`block_size`) and the occlusion grid. Full-resolution maps (`voxels_lrp`, `voxels_ig`,
float16) are saved for the figure cases (`--save_voxel_relevance all` for every case,
`none` for none). Figures use the MIL layout on the model input (3D) or an overlay (2D).

```bash
glovita_explain \
  --exp_dir /path/to/B_ViT/0 \
  --output_dir /path/to/explanations/B_ViT \
  --target_labels 1 --context_labels 4 5 \
  --case_table /path/to/cases.csv --group_by scanner \
  --perturbation_batch_size 8 --faithfulness
```

## Extending

- **A new MIL head**: implement `explain_instances` and `lrp_linearized` (above).
- **A new image model or MIL encoder**: nothing to do if its non-linearities are among the rules above
  and attention uses `F.scaled_dot_product_attention`; otherwise add a rule to
  [rules.py](../src/glovita/explain/rules.py) and a test in
  [test_explain_model.py](../tests/test_explain_model.py) that checks the forward pass
  is unchanged and that relevance is conserved once biases are zeroed.
- **Input / token relevance for another bag extractor**: an adapter class in
  [instance_input.py](../src/glovita/explain/instance_input.py) that crops an instance
  from the image, reproduces the feature extraction and places the relevance back
  (plus `token_grids` if its features are token means), registered under the
  extractor's name in `INSTANCE_ADAPTERS`; the extractor writes that name as the bag
  file's `extractor` attribute.
- **Token maps for another encoder**: give the encoder a `forward_token_grid(x)`
  returning `(B, D, *grid)` whose mean over the grid is its pooled feature.
- **Another image or mask format**: a reader class in
  [readers.py](../src/glovita/explain/readers.py).
- **Masks for a dataset with resizing transforms**: not supported yet; the mask would
  have to go through the same spatial transform as the image.

## References

- Hense et al., xMIL: Insightful Explanations for Multiple Instance Learning in
  Histopathology, NeurIPS 2024, https://arxiv.org/abs/2406.04280
- Jamshidi Idaji, Hense et al., Beyond Attention Heatmaps: How to Get Better
  Explanations for Multiple Instance Learning Models in Histopathology, arXiv 2026,
  https://arxiv.org/abs/2603.08328
- Ali et al., XAI for Transformers: Better Explanations through Conservative
  Propagation, ICML 2022 (AH- and LN-rules)
- Achtibat et al., AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for
  Transformers, ICML 2024
