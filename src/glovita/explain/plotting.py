"""Figures of signed instance (and token) relevance on the case image.

Relevance is shown as a density (relevance per voxel, spread uniformly over each box) in a diverging
map: red = evidence for the explained class, blue = evidence against it, transparent near zero.
Unsigned scores (e.g. attention, `signed=False`) use a single-hue map and are labelled with their name.
3D images get orthogonal planes through the strongest positive and negative evidence plus a profile
along the stacking axis (slices) or the first axis (patches). Dense relevance maps (`VolumeFigure`: end-to-end
models, MIL input relevance, and MIL instances on 2D or whole-slide images rasterised on a downsampled image)
use the same layout in 3D and an overlay in 2D.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from glovita.explain.geometry import InstanceBoxes  # noqa: E402

FOR_COLOR, AGAINST_COLOR = "#b2182b", "#2166ac"
TARGET_COLOR, CONTEXT_COLOR = "#ffcc00", "#e0e0e0"
UNSIGNED_CMAP, UNSIGNED_COLOR = "Purples", "#54278f"


@dataclass
class VolumeFigure:
    """A dense relevance map on the image grid (end-to-end models): (*spatial), 2D or 3D."""

    case_id: str
    title: str
    relevance: np.ndarray
    image: np.ndarray | None = None
    target_mask: np.ndarray | None = None
    context_mask: np.ndarray | None = None
    axes_names: str = "zyx"
    first_axis_up: bool = True
    signed: bool = True
    value_name: str = "relevance"
    smoothing: float = 0.0  # Gaussian sigma in voxels, display only
    unit: str = "voxel"  # grid unit in labels ("pixel" for 2D images)


@dataclass
class CaseFigure:
    case_id: str
    title: str
    shape: tuple[int, ...]
    boxes: InstanceBoxes
    relevance: np.ndarray
    axes_names: str = "zyx"
    stack_axis: int | None = None
    image_reader: object | None = None
    target_mask: np.ndarray | None = None
    context_mask: np.ndarray | None = None
    token_boxes: InstanceBoxes | None = None
    token_relevance: np.ndarray | None = None
    token_instances: np.ndarray | None = None  # instances whose relevance is shown by their tokens instead
    first_axis_up: bool = True
    signed: bool = True  # False: a non-negative score (e.g. attention) without for/against meaning
    value_name: str = "relevance"  # what the values are, for titles and labels of unsigned scores
    unit: str = "voxel"


def _all_boxes(fig: CaseFigure) -> tuple[InstanceBoxes, np.ndarray]:
    values = np.asarray(fig.relevance, dtype=np.float64).copy()
    if fig.token_boxes is None:
        return fig.boxes, values
    values[fig.token_instances] = 0.0
    boxes = InstanceBoxes(np.concatenate([fig.boxes.start, fig.token_boxes.start]), np.concatenate([fig.boxes.size, fig.token_boxes.size]))
    return boxes, np.concatenate([values, np.asarray(fig.token_relevance, dtype=np.float64)])


def _rgba(density: np.ndarray, vmax: float, signed: bool = True) -> np.ndarray:
    rgba = plt.get_cmap("RdBu_r")(Normalize(-vmax, vmax)(density)) if signed else plt.get_cmap(UNSIGNED_CMAP)(Normalize(0, vmax)(density))
    rgba[..., 3] = np.clip(np.abs(density) / vmax, 0, 1) * 0.85
    return rgba


MIN_SIGN_SHARE = 0.05  # a sign with less of the absolute relevance gets no row of its own


def _window(images: list[np.ndarray]) -> tuple[float, float]:
    """One display window for all planes of a case, so planes through air do not stretch noise to full contrast."""
    lo, hi = np.percentile(np.concatenate([image.ravel() for image in images]), [0.5, 99.5])
    return float(lo), float(hi if hi > lo else lo + 1)


def _anchors(values: np.ndarray, density: np.ndarray) -> list[tuple[str, int]]:
    """Rows to draw: the strongest evidence of the dominant sign first, the other sign if it holds a notable share."""
    positive, negative = np.clip(values, 0, None).sum(), -np.clip(values, None, 0).sum()
    total = max(positive + negative, 1e-30)
    rows = [
        (positive, f"strongest evidence for ({positive / total:.0%} of |relevance|)", int(np.argmax(density))),
        (negative, f"strongest evidence against ({negative / total:.0%} of |relevance|)", int(np.argmin(density))),
    ]
    rows.sort(key=lambda row: -row[0])
    return [(label, anchor) for share, label, anchor in rows if share / total >= MIN_SIGN_SHARE or share == rows[0][0]]


def plot_case(fig_data: CaseFigure, path: Path) -> None:
    """Instance (box) relevances of one MIL case."""
    if len(fig_data.shape) != 3:
        raise NotImplementedError(f"Figures are implemented for 3D images only, got {len(fig_data.shape)}D.")
    shape = fig_data.shape
    boxes, values = _all_boxes(fig_data)
    lo, hi = boxes.clipped(shape)
    volume = np.maximum(np.prod(hi - lo, axis=1), 1)
    density = np.where(np.prod(hi - lo, axis=1) > 0, values / volume, 0.0)
    if fig_data.signed:
        anchors = _anchors(values, density)
    else:
        anchors = [(f"highest {fig_data.value_name}", int(np.argmax(density)))]
    centers = boxes.centers(shape)
    profile_axis = fig_data.stack_axis if fig_data.stack_axis is not None else 0

    def image(region):
        return fig_data.image_reader.read(fig_data.case_id, region) if fig_data.image_reader is not None else None

    _render(
        fig_data,
        shape,
        [(label, tuple(centers[anchor])) for label, anchor in anchors],
        lambda axis, index: boxes.plane(values, axis, index, shape),
        image,
        boxes.profile(values, profile_axis, shape[profile_axis]),
        profile_axis,
        path,
    )


def plot_volume(fig_data: VolumeFigure, path: Path) -> None:
    """A dense relevance map (end-to-end models) on its image: 3D as planes + profile, 2D as overlays."""
    relevance = np.asarray(fig_data.relevance, dtype=np.float64)
    shown = relevance
    if fig_data.smoothing > 0:
        from scipy.ndimage import gaussian_filter

        shown = gaussian_filter(relevance, fig_data.smoothing)
    if fig_data.signed:
        positive, negative = np.clip(relevance, 0, None).sum(), -np.clip(relevance, None, 0).sum()
        total = max(positive + negative, 1e-30)
        rows = [
            (positive, f"strongest evidence for ({positive / total:.0%} of |relevance|)", np.unravel_index(np.argmax(shown), shown.shape)),
            (negative, f"strongest evidence against ({negative / total:.0%} of |relevance|)", np.unravel_index(np.argmin(shown), shown.shape)),
        ]
        rows.sort(key=lambda row: -row[0])
        anchors = [(label, pos) for share, label, pos in rows if share / total >= MIN_SIGN_SHARE or share == rows[0][0]]
    else:
        anchors = [(f"highest {fig_data.value_name}", np.unravel_index(np.argmax(shown), shown.shape))]
    if relevance.ndim == 2:
        _render_2d(fig_data, shown, anchors, path)
        return
    if relevance.ndim != 3:
        raise NotImplementedError(f"Figures are implemented for 2D and 3D images, got {relevance.ndim}D.")

    def plane(axis, index):
        return np.take(shown, index, axis=axis)

    def image(region):
        return fig_data.image[region] if fig_data.image is not None else None

    profile = relevance.sum(axis=(1, 2))
    _render(fig_data, relevance.shape, [(label, tuple(pos)) for label, pos in anchors], plane, image, profile, 0, path)


def _render(fig_data, shape, anchors, plane, image_at, profile, profile_axis, path: Path) -> None:
    """Shared 3D layout: one row of orthogonal planes per anchor, a colour bar and a profile along `profile_axis`."""
    planes = []
    for _, position in anchors:
        row = []
        for axis in range(3):
            index = int(np.clip(position[axis], 0, shape[axis] - 1))
            region = tuple(index if a == axis else slice(None) for a in range(3))
            row.append((axis, index, plane(axis, index), image_at(region), region))
        planes.append(row)
    magnitudes = np.concatenate([np.abs(p[2]).ravel() for row in planes for p in row])
    vmax = float(np.percentile(magnitudes[magnitudes > 0], 99.5)) if (magnitudes > 0).any() else 1.0
    images = [p[3] for row in planes for p in row if p[3] is not None]
    window = _window(images) if images else None

    n_rows = len(planes)
    fig = plt.figure(figsize=(13, 4.2 * n_rows + 3.0))
    grid = fig.add_gridspec(n_rows + 1, 4, height_ratios=[4.2] * n_rows + [2.6], width_ratios=[1, 1, 1, 0.04], hspace=0.35, wspace=0.08)
    names = fig_data.axes_names
    for r, ((label, _), row) in enumerate(zip(anchors, planes)):
        for axis, index, dens, image, region in row:
            ax = fig.add_subplot(grid[r, axis])
            origin = "lower" if fig_data.first_axis_up and axis != 0 else "upper"
            if image is not None:
                ax.imshow(image, cmap="gray", vmin=window[0], vmax=window[1], origin=origin, interpolation="nearest")
            else:
                ax.imshow(np.full(dens.shape, 0.92), cmap="gray", vmin=0, vmax=1, origin=origin)
            ax.imshow(_rgba(dens, vmax, fig_data.signed), origin=origin, interpolation="nearest")
            for mask, color, style in ((fig_data.target_mask, TARGET_COLOR, "solid"), (fig_data.context_mask, CONTEXT_COLOR, "dashed")):
                if mask is not None and mask[region].any():
                    # no `origin` here: contour places row i at y = i like imshow; with origin="upper" it would mirror the rows
                    ax.contour(mask[region].astype(float), levels=[0.5], colors=color, linewidths=1.0, linestyles=style)
            ax.set_title(f"{label}\n{names[axis]} = {index}" if axis == 0 else f"\n{names[axis]} = {index}", fontsize=10, loc="left" if axis == 0 else "center")
            ax.set_xticks([])
            ax.set_yticks([])
    _colorbar(fig, fig.add_subplot(grid[:n_rows, 3]), vmax, fig_data)

    ax = fig.add_subplot(grid[n_rows, :3])
    for mask, color, label in ((fig_data.context_mask, CONTEXT_COLOR, "context region"), (fig_data.target_mask, TARGET_COLOR, "target region")):
        if mask is not None and mask.any():
            covered = np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != profile_axis)))[0]
            ax.axvspan(covered.min(), covered.max() + 1, color=color, alpha=0.35, lw=0, label=f"{label} extent")
    positions = np.arange(len(profile))
    if fig_data.signed:
        ax.bar(positions, np.clip(profile, 0, None), width=1.0, color=FOR_COLOR, label="evidence for")
        ax.bar(positions, np.clip(profile, None, 0), width=1.0, color=AGAINST_COLOR, label="evidence against")
    else:
        ax.bar(positions, profile, width=1.0, color=UNSIGNED_COLOR, label=fig_data.value_name)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlim(0, len(profile))
    ax.set_xlabel(f"{names[profile_axis]} (voxels)")
    ax.set_ylabel(f"{fig_data.value_name if not fig_data.signed else 'relevance'} per {names[profile_axis]} step")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.suptitle(fig_data.title, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def _colorbar(fig, cax, vmax: float, fig_data) -> None:
    unit = getattr(fig_data, "unit", "voxel")
    if fig_data.signed:
        mappable, bar_label = plt.cm.ScalarMappable(Normalize(-vmax, vmax), "RdBu_r"), f"relevance per {unit} (+ for, - against)"
    else:
        mappable, bar_label = plt.cm.ScalarMappable(Normalize(0, vmax), UNSIGNED_CMAP), f"{fig_data.value_name} per {unit}"
    colorbar = fig.colorbar(mappable, cax=cax, label=bar_label)
    colorbar.formatter.set_powerlimits((-2, 3))


def _render_2d(fig_data: VolumeFigure, shown: np.ndarray, anchors, path: Path) -> None:
    magnitudes = np.abs(shown[shown != 0])
    vmax = float(np.percentile(magnitudes, 99.5)) if magnitudes.size else 1.0
    fig, (ax, cax) = plt.subplots(1, 2, figsize=(7, 6), gridspec_kw={"width_ratios": [1, 0.04]})
    if fig_data.image is not None:
        image = fig_data.image
        if image.ndim == 3 and image.shape[0] in (1, 3):
            image = np.moveaxis(image, 0, -1).squeeze()
        lo, hi = np.percentile(image, [0.5, 99.5])
        ax.imshow(np.clip((image - lo) / max(hi - lo, 1e-12), 0, 1), cmap="gray" if image.ndim == 2 else None)
    ax.imshow(_rgba(shown, vmax, fig_data.signed), interpolation="nearest")
    for mask, color, style in ((fig_data.target_mask, TARGET_COLOR, "solid"), (fig_data.context_mask, CONTEXT_COLOR, "dashed")):
        if mask is not None and mask.any():
            ax.contour(mask.astype(float), levels=[0.5], colors=color, linewidths=1.0, linestyles=style)
    ax.set_title("\n".join(label for label, _ in anchors), fontsize=10, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    _colorbar(fig, cax, vmax, fig_data)
    fig.suptitle(fig_data.title, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)
