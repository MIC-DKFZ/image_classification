"""glovita_explain: explain the predictions of trained classification runs.

The kind of run is detected from its config.json:

- MIL runs on bags of precomputed features (heads `clam`, `bag_pool`) get signed instance relevances
  (xMIL-LRP and others), instance-dropping faithfulness, mask agreement, figures and optional token maps
  (glovita.explain.mil_run).
- End-to-end runs on images (any encoder + classification head; multi-class or multilabel) get signed
  voxel/pixel relevances (conservative LRP through the whole network), an exact split over the encoder's
  output tokens where the features are their mean, optional integrated gradients and occlusion,
  region-perturbation faithfulness, mask agreement and figures (glovita.explain.model_run).

Runs that cannot be explained (regression, linear probes on instance features) are skipped; a run that
fails is reported and the others continue (the command then exits with status 1).

Both write the same layout:

    output_dir/<run>/per_case.csv            one row per case: prediction, score, metrics per method
    output_dir/<run>/summary.json            means over all cases, correct cases, labels and groups
    output_dir/<run>/relevance/<case>.npz    relevances per method
    output_dir/<run>/figures/<case>.png
    output_dir/summary.json                  the summaries of all runs
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from glovita.configs.cli import parse_cli
from glovita.explain.report import SkipRun, path_mapper

Method = Literal["lrp", "single", "ig", "attention", "instance", "tokens", "occlusion"]


class ExplainConfig(BaseModel):
    """Explanations of trained runs: MIL runs on precomputed bags or end-to-end runs on images (detected per run)."""

    exp_dir: Path = Field(description="Run directory, or any parent of run directories; checkpoints are searched recursively.")
    output_dir: Path = Field(description="Directory for the per-case tables, relevances, figures and summaries.")
    checkpoint: Literal["last", "best"] = Field(default="last", description="Which checkpoint to explain: last.pt or best.pt.")
    fold: str | None = Field(default=None, description="Only explain run directories with this fold name.")
    split: Literal["train", "val", "test"] = Field(default="val", description="Split of each run's data to explain.")
    case_ids: list[str] | None = Field(default=None, description="Only explain these cases.")
    max_cases: int | None = Field(default=None, ge=1, description="Only explain the first n cases (for quick tests).")
    path_map: list[str] = Field(
        default_factory=list,
        description="Path prefix replacements OLD=NEW for paths stored in run configs and data files (e.g. cluster -> local mount).",
    )
    device: str | None = Field(default=None, description="Device for networks run on images. None: cuda if available.")

    methods: list[Method] | None = Field(
        default=None,
        description=(
            "Explanation methods; unsupported ones are skipped. None: MIL runs lrp, single, ig, attention, instance; "
            "end-to-end runs lrp and tokens. End-to-end runs also offer ig and occlusion (slow, see comparison_cases)."
        ),
    )
    target_class: int | None = Field(
        default=None,
        description=(
            "Class (multilabel: label) to explain. None: class 1 for binary tasks (evidence for/against it), the predicted class "
            "for multi-class tasks, the most probable label for multilabel tasks."
        ),
    )
    contrast: Literal["rest", "none"] = Field(
        default="rest",
        description="Explain the class logit minus the mean of the other logits (rest) or the class logit alone (none; always for multilabel).",
    )
    ig_steps: int | None = Field(default=None, ge=1, description="Integration steps of integrated gradients. None: 64 (MIL), 32 (end-to-end).")
    faithfulness: bool = Field(
        default=False,
        description=(
            "Measure faithfulness by removing instances or image blocks (MoRF/LeRF, SRG): of the explained score, oriented towards "
            "the prediction where that score is two-sided (two classes with contrast rest, multilabel). "
            "Off by default because it is slow for end-to-end models; turn it on for final evaluations."
        ),
    )
    faithfulness_steps: int | None = Field(default=None, ge=2, description="Removal fractions per curve. None: 20 (MIL), 10 (end-to-end).")

    data_root_dir: Path | None = Field(default=None, description="Root with the images and masks. None: the one stored in the bag file or run config.")
    images_dir: str | None = Field(default=None, description="MIL: image folder inside the root. None: the bag file's images_dir, else 'images'.")
    image_format: Literal["auto", "blosc2", "image", "nifti", "slide"] = Field(
        default="auto",
        description="Image and mask file format (glovita.explain.readers): blosc2, image (png/jpg), nifti, slide (WSI, TIFF). auto: from the file suffixes.",
    )
    use_images: bool = Field(default=True, description="Draw the relevance on the case images (if found).")
    masks_dir: str = Field(
        default="masks",
        description="Mask folder inside the root (label maps on the image grid or a coarser one, e.g. a slide thumbnail). Missing masks are fine.",
    )
    use_masks: bool = Field(default=True, description="Compare the relevances with the masks (if found).")
    target_labels: list[int] | None = Field(
        default=None, description="Mask labels of the target region (e.g. the lesion). None: every non-zero label (binary masks)."
    )
    context_labels: list[int] = Field(default_factory=list, description="Mask labels of a context region (e.g. the organ); empty = none.")
    case_table: Path | None = Field(default=None, description="CSV with a case_id column for group summaries. None: <root>/cases.csv if it exists.")
    group_by: list[str] = Field(default_factory=list, description="case_table columns to summarise by (e.g. scanner).")

    num_figures: int = Field(default=12, ge=0, description="Figures for the most confident cases of every label/prediction combination.")
    figure_cases: list[str] | None = Field(default=None, description="Draw figures for exactly these cases instead.")
    figure_method: Method = Field(default="lrp", description="Relevance drawn in the figures.")
    first_axis_up: bool = Field(default=True, description="Draw the first image axis upwards in views that contain it (z = superior in LPS).")

    # MIL only
    bags_file: Path | None = Field(default=None, description="MIL: explain this bag file instead of the split file of each run.")
    token_relevance: bool = Field(default=False, description="MIL: split instance relevances over the encoder tokens (3D patch bags, needs a GPU).")
    token_cases: Literal["figures", "all"] = Field(default="figures", description="MIL: cases that get token and input relevances.")
    token_top_k: int | None = Field(
        default=None,
        ge=1,
        description="MIL: split only the k most positive and k most negative instances into tokens. None: all instances.",
    )
    token_batch_size: int = Field(default=2, ge=1, description="MIL: patches or slices per encoder pass (tokens, input relevance).")
    input_relevance: bool = Field(
        default=False,
        description=(
            "MIL: carry each instance's LRP relevance through the bag's encoder onto the image (conservative LRP; bags of an extractor "
            "with an instance adapter: glovita_extract_bags (any encoder), glovita_extract_slice_bags, tile bags with tile_* attributes "
            "or options; needs the images and preferably a GPU)."
        ),
    )
    tile_encoder: str | None = Field(
        default=None,
        description=(
            "MIL tile bags: the encoder that extracted the tile features, as glovita encoder config JSON (e.g. "
            "'{\"encoder_type\": \"timm\", \"type\": \"vit_small_patch16_224\"}') or a path to such a JSON file; replaces the bag file's "
            "tile_encoder attribute (needed for bags converted from CLAM / TRIDENT, see docs/explain.md)."
        ),
    )
    tile_encoder_weights: Path | None = Field(default=None, description="MIL tile bags: weights of the tile encoder (state dict or glovita run checkpoint).")
    tile_read_level: int | None = Field(default=None, ge=0, description="MIL tile bags: pyramid level the tiles were read at. None: the bag attribute, else 0.")
    tile_size: list[int] | None = Field(default=None, description="MIL tile bags: encoder input size [h, w] (or one int) after resizing the read tile. None: the bag attribute, else no resize.")
    tile_mean: list[float] | None = Field(default=None, description="MIL tile bags: per-channel mean of [0, 1] intensities. None: the bag attribute, else ImageNet.")
    tile_std: list[float] | None = Field(default=None, description="MIL tile bags: per-channel std of [0, 1] intensities. None: the bag attribute, else ImageNet.")
    tile_feature: Literal["auto", "pooled", "cls", "mean", "patch_mean"] | None = Field(
        default=None,
        description="MIL tile bags: how the stored feature comes from forward_features (see TileInputs). None: the bag attribute, else auto.",
    )
    input_block: int = Field(
        default=8, ge=1, description="MIL: edge length of the blocks the input relevance is summed over (at most the instance extent per axis)."
    )

    # end-to-end only
    precision: Literal["auto", "bf16", "fp16", "fp32"] = Field(
        default="auto",
        description=(
            "Autocast precision of encoder/network passes (end-to-end runs, MIL input relevance). auto: bf16 on GPUs with native bf16 (Ampere and newer), "
            "else fp16 (older GPUs fall back to slow, memory-hungry attention kernels in bf16); fp16 runs are checked against fp32."
        ),
    )
    grad_checkpointing: bool = Field(default=True, description="Recompute transformer blocks in LRP backward passes (end-to-end, MIL input relevance; saves memory).")
    comparison_cases: int = Field(default=30, ge=0, description="End-to-end: ig and occlusion are computed for the first n explained cases only.")
    occlusion_size: int = Field(default=32, ge=1, description="End-to-end: edge length of the occluded blocks (voxels/pixels).")
    faithfulness_block: int | None = Field(
        default=None,
        ge=1,
        description=(
            "End-to-end: edge length of the blocks used for faithfulness, mask metrics and block figures (all axes). "
            "None: the encoder's token size or patch-embedding size per axis, else 16."
        ),
    )
    baseline: float = Field(
        default=0.0,
        description="End-to-end: input value of removed/occluded blocks and of the integrated-gradients baseline (0 = the mean of z-scored or mean/std-normalised images).",
    )
    perturbation_batch_size: int = Field(default=2, ge=1, description="End-to-end: perturbed inputs per forward pass.")
    save_voxel_relevance: Literal["figures", "all", "none"] = Field(
        default="figures", description="End-to-end: cases whose full-resolution relevance maps are saved (float16) in the .npz."
    )
    figure_resolution: Literal["blocks", "voxels"] = Field(
        default="blocks",
        description=(
            "End-to-end: draw lrp/ig summed per block (patch-embedding size for ViTs, see faithfulness_block) or per voxel. "
            "Voxel maps of gradient x input favour very bright and very dark voxels; block sums do not depend on that."
        ),
    )
    figure_smoothing: float = Field(default=1.5, ge=0.0, description="End-to-end: Gaussian sigma (voxels) for voxel-resolution figures, display only.")


def main(config: ExplainConfig | None = None) -> None:
    from glovita.cli.infer import _collect_checkpoints, _load_run_config

    if config is None:
        config = parse_cli(ExplainConfig)
    map_path = path_mapper(config.path_map)
    summaries, failed = {}, []
    for ckpt_path in _collect_checkpoints(config.exp_dir, config.fold, config.checkpoint):
        run = str(ckpt_path.parent.parent)
        try:
            run_config = _load_run_config(ckpt_path)
            if run_config.data.dataset == "precomputed_features":
                from glovita.explain.mil_run import explain_run
            else:
                from glovita.explain.model_run import explain_run
            summaries[run] = explain_run(ckpt_path, config, map_path)
        except SkipRun as reason:
            print(f"\n{run}: skipped ({reason})")
            summaries[run] = {"skipped": str(reason)}
        except Exception as error:  # one broken run must not stop the others
            traceback.print_exc()
            print(f"\n{run}: failed ({type(error).__name__}: {error})")
            summaries[run] = {"error": f"{type(error).__name__}: {error}"}
            failed.append(run)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "summary.json").write_text(json.dumps(summaries, indent=1, default=str))
    if failed:
        print(f"\n{len(failed)} run(s) failed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
