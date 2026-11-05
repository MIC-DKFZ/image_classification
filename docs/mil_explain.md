# Explaining MIL Predictions

`glovita_explain_mil` ([explain_mil.py](../src/glovita/cli/explain_mil.py)) explains
trained MIL runs on bags of precomputed features (heads `clam` and `bag_pool`). For
every case it computes which instances (patches, slices, ...) speak for or against a
class, checks how faithful these explanations are, compares them with segmentation
masks when there are any, and draws them on the case image.

The command is not tied to a dataset or modality: it only needs the bag HDF5 file of
each run and, for figures and mask metrics, the instance positions (`coords` plus the
geometry attributes below) and readable images. Without masks it still produces
relevances, faithfulness and figures; without images the figures show the relevance
alone; without instance positions it produces relevances and faithfulness only.

## Explanation Methods

Every method explains one score per bag, `target @ logits`. By default that is the
logit of the explained class minus the mean of the other logits; for two classes it is
`logit_1 - logit_0`, explained for class 1 (`--target_class`, `--contrast`). Signed
methods give positive values to evidence for the class and negative values to
evidence against it.

| method | signed | what it is |
|---|---|---|
| `lrp` | yes | xMIL-LRP (Hense et al., NeurIPS 2024): attention weights (AH-rule) and the norm of a cosine classifier (LN-rule) are held constant, so the score splits exactly over the instances: `sum(lrp) + bias = score` |
| `single` | yes | score of a bag that holds only that instance |
| `ig` | yes | integrated gradients on the projected instances (zero baseline) |
| `attention` | no | CLAM attention of the explained branch; not class-specific, reference only |
| `instance` | yes | CLAM instance classifier of the explained class |

Recent benchmarks found attention heatmaps almost always less faithful than LRP,
single-instance scores and integrated gradients, and LRP to be the only method whose
sign directly reads as evidence for or against a class (Jamshidi Idaji, Hense et al.,
arXiv 2603.08328, 2026). `lrp` is therefore the default for figures.

Notes:

- `lrp` is exact for `clam` (single- and multi-branch, cosine or linear classifiers)
  and `bag_pool` (mean, max, mean_max); the per-case `lrp_conservation_error` checks it.
- Input gradients are degenerate for CLAM: its feature preparation (LayerNorm + L2
  norm) makes the head scale-invariant in the input features. `ig` is therefore
  computed on the projected instances. With a cosine classifier the zero baseline sits
  at a discontinuity, so IG does not sum exactly to the score.
- New heads get `lrp` by implementing `explain_instances(features, target)` and
  `lrp_linearized(features)` (see [clam.py](../src/glovita/models/heads/mil/clam.py),
  [bag_pool.py](../src/glovita/models/heads/mil/bag_pool.py)); `single` and `ig` work
  for any head that accepts `(B, N, D)` bags.

## Faithfulness

Instances are dropped from the bag in order of relevance, for the predicted class:
most relevant first (MoRF: the score should fall fast) and least relevant first (LeRF:
it should stay). Per case and method the table holds the areas under both curves and
`srg = aupc_lerf - aupc_morf` (higher is more faithful), plus a random ordering as a
baseline. This needs no labels, masks or images. The printed summary averages `srg`
over correctly classified cases.

## Region Agreement (Masks)

If `<root>/<masks_dir>/<case>` exists (a label map on the image grid), the relevances
are compared with the target region (`--target_labels`, e.g. the lesion) and an
optional context region (`--context_labels`, e.g. the organ), for every case in which
the region is not empty:

- `<method>_target_chance`: fraction of instances overlapping the region, i.e. what a
  uniform explanation would put there
- `<method>_target_share`: share of the positive evidence (attention: of the attention)
  on those instances
- `<method>_target_auroc`: do region instances get higher relevance than the others
- `<method>_target_top1`, `_top3`: does the most relevant instance (or one of the
  three most relevant) overlap the region

The same columns exist with `context` instead of `target`. `--group_by` summarises all
columns by columns of a case table (default `<root>/cases.csv`), e.g. scanner or
centre.

## Sub-Patch Relevance (Tokens)

With `--token_relevance`, the LRP relevance of every instance of a case (or only of the
`--token_top_k` most positive and most negative ones) is split over the encoder's
output tokens. Splitting all instances keeps the figure comparable everywhere; with
`--token_top_k` the other instances stay spread uniformly over their boxes and look
weaker than they are. This
works when the instance feature is the mean of the encoder tokens, as for bags from
`glovita_extract_bags` with nnFoundation encoders: PRIMUS gives 8³-voxel tokens,
ResEnc its last-stage feature map. The instances keep the patch size the encoder was
trained on; the finer resolution comes from the tokens. The explained patches are
re-encoded (one forward pass, no backward pass through the encoder), and the head is
linearised as for `lrp`, so the split is exact up to the share of the head's biases
(`token_assigned_fraction_median`, per instance in the `.npz`).
`token_feature_cosine_min` checks that the re-encoded features match the stored ones.
Features from a CLS token (e.g. Curia slice bags) cannot be split this way.

Token positions are those of the encoder's output tokens. After many attention layers a
token can also carry information from elsewhere in the patch, so token maps show where
the encoder holds the evidence, which is usually but not necessarily where it saw it.

Token relevance needs the images, the encoder checkpoint stored in the bag file
(`checkpoint` attribute) and preferably a GPU (PRIMUS-X at 192³ on an RTX 3090: about
1.5 s per patch including the volume read, i.e. 1-3 minutes per case). By default only
the figure cases get token maps (`--token_cases all` for every case).

## Instance Geometry

Instances are axis-aligned boxes in their case's image grid. The bag HDF5 file
describes them in its attributes:

- `instance_size`: one entry per image axis, `-1` = the full extent of that axis
  (a 3D patch: `[192, 192, 192]`, an axial slice: `[1, -1, -1]`)
- `image_axes`: axis names, e.g. `zyx`
- `images_dir`: image folder inside `data_root_dir`
- `data_root_dir`: root of the images and masks

`coords` holds the box starts `(N, ndim)`, or `(N,)` indices along the single axis
whose size is not `-1`. `glovita_extract_bags` and `glovita_extract_slice_bags` write
these attributes; older files are recognised from `patch_size` and `plane`. Images
and masks are read by [readers.py](../src/glovita/explain/readers.py) (`blosc2` so
far); another format needs one small reader class there. Figures are drawn for 3D
images.

## Usage

```bash
glovita_explain_mil \
  --exp_dir /path/to/exp_dir/precomputed_features/<group> \
  --output_dir /path/to/explanations/<group> \
  --split val \
  --context_labels 4 5 --group_by scanner \
  --token_relevance
```

`--path_map OLD=NEW` rewrites path prefixes stored in run configs and bag files, e.g.
to run on a workstation that mounts the cluster share elsewhere:
`--path_map /omics/groups/OE0441/E132-Projekte=/home/user/E132-Projekte`.

Output:

```text
output_dir/
├── <run>/per_case.csv              prediction, score and all metrics per case
├── <run>/summary.json              means over all cases, correct cases, labels and groups
├── <run>/relevance/<case>.npz      relevances per method, boxes, token relevances
├── <run>/figures/<case>.png        most confident cases of every label/prediction cell
└── summary.json                    all runs
```

Figures show the relevance as a density on orthogonal planes through the strongest
evidence for and against the class (red: for, blue: against, transparent near zero),
target (yellow) and context (white, dashed) contours, and a relevance profile along the
slicing axis (slice bags) or the first axis (patch bags). `--figure_cases` picks the
cases, `--figure_method` the method.

## References

- Hense et al., xMIL: Insightful Explanations for Multiple Instance Learning in
  Histopathology, NeurIPS 2024, https://arxiv.org/abs/2406.04280
- Jamshidi Idaji, Hense et al., Beyond Attention Heatmaps: How to Get Better
  Explanations for Multiple Instance Learning Models in Histopathology, arXiv 2026,
  https://arxiv.org/abs/2603.08328
- Ali et al., XAI for Transformers: Better Explanations through Conservative
  Propagation, ICML 2022 (AH- and LN-rules)
