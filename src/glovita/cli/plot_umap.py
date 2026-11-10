from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from glovita.configs.cli import parse_cli

try:
    import umap as umap_module
except ImportError as exc:
    raise ImportError("Install umap-learn: pip install umap-learn") from exc


MAX_SAMPLES = 5000
MAX_PER_CLASS = 200


class PlotUmapConfig(BaseModel):
    """UMAP plot configuration for an extracted feature file."""

    h5_path: Path = Field(description="HDF5 feature file produced by glovita_extract_features.")
    title: str | None = Field(default=None, description="Optional plot title. Defaults to the HDF5 file stem.")
    output_path: Path | None = Field(default=None, description="Optional output image path. Defaults to umap_plots/single/<h5_stem>.png.")
    max_samples: int = Field(default=MAX_SAMPLES, ge=1, description="Maximum total number of samples to plot after subsampling.")
    max_per_class: int | None = Field(
        default=MAX_PER_CLASS,
        ge=1,
        description="Maximum number of samples kept per class (always applied, before the global max_samples cap). None keeps all. Ignored for regression labels.",
    )
    class_names: list[str] | None = Field(
        default=None,
        description="Legend names in class-index order. Defaults to the file's 'class_names' attribute, else the label values.",
    )
    seed: int = Field(default=42, description="Random seed used for subsampling and UMAP initialization.")
    dpi: int = Field(default=200, ge=1, description="Output image resolution in dots per inch.")
    n_neighbors: int = Field(default=15, ge=2, description="UMAP n_neighbors parameter controlling local neighborhood size.")
    min_dist: float = Field(default=0.1, ge=0.0, description="UMAP min_dist parameter controlling cluster compactness.")


def _is_regression(labels: np.ndarray) -> bool:
    return np.issubdtype(labels.dtype, np.floating) and not np.all(np.equal(np.mod(labels, 1), 0))


def load_and_subsample(h5_path: Path, max_samples: int, max_per_class: int | None, seed: int):
    with h5py.File(h5_path, "r") as f:
        if "features" not in f or "labels" not in f:
            raise KeyError(f"{h5_path} must contain 'features' and 'labels' datasets.")
        features = f["features"][:].astype(np.float32)
        labels = f["labels"][:]

    if features.ndim != 2:
        raise ValueError(
            f"{h5_path} contains features with shape {features.shape}. "
            "glovita_plot_umap expects instance-level features with shape (N, D)."
        )
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 1:
        raise ValueError(
            f"{h5_path} contains labels with shape {labels.shape} (multilabel?). "
            "glovita_plot_umap colours by one label per sample and expects labels with shape (N,)."
        )
    if len(features) != len(labels):
        raise ValueError(
            f"{h5_path} contains {len(features)} features but {len(labels)} labels."
        )

    rng = np.random.default_rng(seed)
    keep = np.arange(len(labels))
    if max_per_class is not None and not _is_regression(labels):
        keep = []
        for cls in np.unique(labels):
            idx = np.where(labels == cls)[0]
            keep.append(idx if len(idx) <= max_per_class else rng.choice(idx, max_per_class, replace=False))
        keep = np.sort(np.concatenate(keep))
    if len(keep) > max_samples:
        keep = np.sort(rng.choice(keep, max_samples, replace=False))
    return features[keep], labels[keep]


def read_class_names(h5_path: Path) -> list[str] | None:
    with h5py.File(h5_path, "r") as f:
        names = f.attrs.get("class_names")
    if names is None:
        return None
    if isinstance(names, str):
        import json

        names = json.loads(names)
    return [n.decode() if isinstance(n, bytes) else str(n) for n in names]


def fit_umap(features: np.ndarray, n_neighbors: int, min_dist: float, seed: int) -> np.ndarray:
    reducer = umap_module.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=seed,
    )
    return reducer.fit_transform(features)


def colormap_for(n: int):
    name = "tab10" if n <= 10 else "tab20" if n <= 20 else "turbo"
    return plt.get_cmap(name, n)


def _legend_name(value, class_names: list[str] | None) -> str:
    if class_names is not None and float(value).is_integer() and 0 <= int(value) < len(class_names):
        return class_names[int(value)]
    return str(value.item() if hasattr(value, "item") else value)


def plot_umap(xy: np.ndarray, labels: np.ndarray, title: str, output_path: Path, dpi: int, class_names: list[str] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter_kwargs = {"s": 6, "alpha": 0.6, "linewidths": 0, "rasterized": True}
    if _is_regression(labels):
        points = ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="viridis", **scatter_kwargs)
        fig.colorbar(points, ax=ax, label="label")
    else:
        # colour by the index of each label value, so non-contiguous labels get distinct colours
        values, index = np.unique(labels, return_inverse=True)
        cmap = colormap_for(len(values))
        for i, value in enumerate(values):
            mask = index == i
            ax.scatter(xy[mask, 0], xy[mask, 1], color=cmap(i), label=_legend_name(value, class_names), **scatter_kwargs)
        if len(values) <= 30:
            ax.legend(markerscale=3, fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title(title, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {output_path}")


def _resolve_output_path(config: PlotUmapConfig) -> Path:
    if config.output_path is not None:
        return config.output_path
    return Path("umap_plots/single") / f"{config.h5_path.stem}.png"


def _resolve_title(config: PlotUmapConfig, num_samples: int, num_classes: int) -> str:
    prefix = config.title or config.h5_path.stem
    return f"{prefix}\nn={num_samples:,}  classes={num_classes}"


def run_plot(config: PlotUmapConfig) -> None:
    if not config.h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {config.h5_path}")

    print(f"H5 file: {config.h5_path}")
    print("Loading embeddings...")
    features, labels = load_and_subsample(
        config.h5_path, config.max_samples, config.max_per_class, config.seed
    )
    n_cls = len(np.unique(labels))
    print(f"  {len(labels):,} samples, {n_cls} distinct labels")

    print("Fitting UMAP...")
    xy = fit_umap(features, config.n_neighbors, config.min_dist, config.seed)

    title = _resolve_title(config, len(labels), n_cls)
    out = _resolve_output_path(config)
    class_names = config.class_names or read_class_names(config.h5_path)
    plot_umap(xy, labels, title, out, config.dpi, class_names)


def main(config: PlotUmapConfig | None = None) -> None:
    if config is None:
        config = parse_cli(PlotUmapConfig)
    run_plot(config)


if __name__ == "__main__":
    main()
