"""MIL explanations below the instance level: encoder tokens and the image itself.

xMIL-LRP splits the bag score exactly over the instances. With the head linearised as for `lrp`
(`lrp_linearized`, normalisation denominators held constant), the relevance of instance i is an affine
function of its feature, r_i(f) = lrp_scale_i . pre_activation(f). To go further, an instance adapter
re-encodes the instance from the image exactly as its bag extractor did:

- input relevance: r_i is propagated through the encoder and its preprocessing with conservative LRP
  (glovita.explain.rules), i.e. gradient x input of the re-encoded instance; summing the instance maps gives
  a relevance map of the case on the image grid;
- token relevance (adapters with `token_grids`): when the feature is the mean of the encoder's output
  tokens, r_i splits exactly over the tokens (glovita.explain.relevance.token_relevance).

Adapters are registered per bag extractor in INSTANCE_ADAPTERS and chosen by the bag file's `extractor`
attribute (an entry ending in ":*" matches every `<name>:<suffix>`; files without the attribute are
recognised from the attributes of the extractors below):

- `glovita_extract_bags` / `glovita_extract_bags:<encoder_type>` -> `PatchInputs`: 3D patches of any
  glovita_extract_bags encoder (nnFoundation, residual_encoder, primus), rebuilt from the bag file's
  `encoder_config` / `encoder_weights` (older nnFoundation files: `checkpoint`); feature = mean of the
  encoder's output tokens / last feature map, so token relevance is available for all of them;
- `glovita_extract_slice_bags` -> `SliceInputs`: 2D CT slices, Curia encoders, CLS token and/or mean patch
  token; the slice preprocessing (resize, clip, per-slice z-score) is part of the explained function, with
  the z-score denominator held constant (LN-rule), so the map lies on the original slice grid;
- `tiles` -> `TileInputs`: 2D tiles of whole-slide images or other 2D images, encoded by any glovita image
  encoder described in the bag attributes (`tile_encoder`, see TileInputs); tiles are read at their pyramid
  level, resized and normalised as part of the explained function, and the map lies on a (downsampled)
  level-0 grid. Bag files converted from other tools (CLAM, TRIDENT) get the attributes from
  glovita_explain's `--tile_encoder` options.

A new extractor gets an adapter class with `from_attrs`, `prepare_case`, `raw`, `features`, `relevance`
and `place` (and `token_grids`/`token_size` if its features are token means; `case_source`/`map_shape`
if it reads the image itself instead of receiving the whole case array).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from glovita.explain.geometry import bag_attr
from glovita.explain.rules import _frozen, conservative_lrp, prefer_sdpa, rule_warnings, zeroed_constants
from glovita.explain.tokens import crop_channels, token_size

PLANE_AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}


def from_slice(values: np.ndarray, plane: str) -> np.ndarray:
    """Inverse of glovita_extract_slice_bags' slice orientation for one slice: (rows, cols) -> the volume plane."""
    if plane == "axial":  # volume[z]: rows y, cols x
        return values
    return values[::-1]  # coronal (z flipped, x) -> volume[:, y]; sagittal (z flipped, y) -> volume[:, :, x]


def to_slice(volume: np.ndarray, index: int, plane: str) -> np.ndarray:
    """One slice of the (z, y, x) volume in the orientation glovita_extract_slice_bags encodes it."""
    plane_values = np.take(volume, index, axis=PLANE_AXIS[plane])
    return from_slice(plane_values, plane)  # the flip is its own inverse


def _token_grid_fn(encoder: torch.nn.Module):
    """(B, D, *grid) output tokens whose mean is the encoder's feature, or None if the feature is not such a mean."""
    if hasattr(encoder, "forward_token_grid"):
        return encoder.forward_token_grid
    from glovita.models.img_encoder.dynamic import PrimusEncoder, ResidualEncoder, primus_forward_token_grid

    if isinstance(encoder, PrimusEncoder):
        return lambda x: primus_forward_token_grid(encoder.model, x)
    if isinstance(encoder, ResidualEncoder):  # forward_features = spatial mean of the last-stage feature map
        return encoder.model
    return None


def build_patch_encoder(attrs: dict, map_path) -> tuple[torch.nn.Module, tuple[int, ...]]:
    """The frozen encoder of a glovita_extract_bags file, rebuilt exactly as the extraction built it, and the patch size."""
    from pydantic import TypeAdapter

    from glovita.cli.extract_bags import BagEncoderConfig, _encoder_state_dict
    from glovita.configs.model import nnFoundationEncoderConfig
    from glovita.models.factory import build_encoder

    size = bag_attr(attrs, "patch_size") or bag_attr(attrs, "instance_size")
    if size is None:
        raise ValueError("patch bags need the 'patch_size' attribute of glovita_extract_bags")
    patch_size = tuple(int(p) for p in size)
    encoder_config = bag_attr(attrs, "encoder_config")
    if encoder_config is not None:
        config = TypeAdapter(BagEncoderConfig).validate_python(encoder_config)
    elif "checkpoint" in attrs:  # files written before encoder_config was stored: nnFoundation only
        config = nnFoundationEncoderConfig(checkpoint_path=bag_attr(attrs, "checkpoint"))
    else:
        raise ValueError("patch bags need the 'encoder_config' (or, older files, 'checkpoint') attribute of glovita_extract_bags")
    updates = {}
    if isinstance(config, nnFoundationEncoderConfig):
        updates["checkpoint_path"] = map_path(config.checkpoint_path)
    if hasattr(config, "input_shape"):
        updates["input_shape"] = patch_size
    encoder = build_encoder(config.model_copy(update=updates))
    weights = bag_attr(attrs, "encoder_weights")
    if weights:
        encoder.load_state_dict(_encoder_state_dict(map_path(weights)))
    return encoder.eval(), patch_size


class PatchInputs:
    """3D patches of glovita_extract_bags: all image channels, feature = encoder.forward_features (the token mean)."""

    def __init__(self, encoder: torch.nn.Module, patch_size: tuple[int, ...], autocast_dtype: torch.dtype | None = None, batch_size: int = 2):
        self.encoder = encoder
        self.patch_size = tuple(int(p) for p in patch_size)
        self.autocast_dtype = autocast_dtype
        self.batch_size = batch_size
        self._token_grid = _token_grid_fn(encoder)

    @property
    def has_tokens(self) -> bool:
        return self._token_grid is not None

    @classmethod
    def from_attrs(cls, attrs: dict, map_path, device: torch.device, root: Path | None = None,
                   autocast_dtype: torch.dtype | None = None, batch_size: int = 2) -> PatchInputs:
        encoder, patch_size = build_patch_encoder(attrs, map_path)
        return cls(encoder.to(device), patch_size, autocast_dtype, batch_size)

    def prepare_case(self, case_id: str, volume: np.ndarray) -> None:
        """`volume`: all channels (C, *spatial), as the extraction encodes them."""
        self.volume = volume
        self.fill = float(volume.min())  # extraction pads volumes smaller than a patch with the volume minimum

    def raw(self, box_start: np.ndarray, coord) -> np.ndarray:
        return crop_channels(self.volume, box_start, self.patch_size, self.fill)

    def features(self, raw: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_features(raw)

    def relevance(self, raw: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        return (raw * grad).sum(dim=1)  # summed over the channels

    def place(self, case_map: np.ndarray, values: np.ndarray, box_start: np.ndarray, coord) -> float:
        """Add the patch map at its box; returns the relevance that falls outside the volume (padding)."""
        src = tuple(slice(max(int(s), 0) - int(s), min(int(s) + n, dim) - int(s)) for s, n, dim in zip(box_start, values.shape, case_map.shape))
        dst = tuple(slice(max(int(s), 0), min(int(s) + n, dim)) for s, n, dim in zip(box_start, values.shape, case_map.shape))
        case_map[dst] += values[src]
        return float(values.sum() - values[src].sum())

    @torch.no_grad()
    def token_grids(self, starts: np.ndarray) -> torch.Tensor:
        """Token grids (k, D, *grid) on the CPU for the patches starting at `starts`, padded as in the extraction."""
        if self._token_grid is None:
            raise ValueError(f"{type(self.encoder).__name__} features are not a mean of output tokens")
        device = next(self.encoder.parameters(), torch.empty(0)).device
        grids = []
        for i in range(0, len(starts), self.batch_size):
            x = torch.from_numpy(np.stack([self.raw(s, None) for s in starts[i : i + self.batch_size]])).to(device)
            with torch.autocast(device.type, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
                grids.append(self._token_grid(x).float().cpu())
        return torch.cat(grids)

    def token_size(self, grid: tuple[int, ...]) -> tuple[int, ...]:
        return token_size(self.patch_size, grid)


class SliceInputs:
    """2D slices of glovita_extract_slice_bags (Curia, single-channel CT): preprocessing and encoder as in the extraction."""

    def __init__(self, encoder: torch.nn.Module, plane: str, image_size: int, clip_below_air: bool, feature_keys: list[str],
                 hu_params: dict[str, tuple[float, float]]):
        self.encoder = encoder
        self.plane = plane
        self.image_size = int(image_size)
        self.clip_below_air = bool(clip_below_air)
        self.feature_keys = list(feature_keys)
        self.hu_params = hu_params

    @classmethod
    def from_attrs(cls, attrs: dict, map_path, device: torch.device, root: Path | None = None,
                   autocast_dtype: torch.dtype | None = None, batch_size: int = 2) -> SliceInputs:
        from glovita.cli.extract_slice_bags import _hu_params
        from glovita.models.img_encoder.curia import CuriaEncoder

        missing = [k for k in ("encoder", "plane", "image_size") if k not in attrs]
        if missing:
            raise ValueError(f"slice bags need the attributes {missing} of glovita_extract_slice_bags")
        encoder_path = str(bag_attr(attrs, "encoder"))
        if Path(str(map_path(encoder_path))).exists():
            encoder_path = str(map_path(encoder_path))
        encoder = CuriaEncoder(type=encoder_path, pretrained=True).eval().to(device)
        prefer_sdpa(encoder)  # the AH-rule acts on scaled_dot_product_attention
        keys = bag_attr(attrs, "feature_keys") if "feature_keys" in attrs else ["cls"]
        keys = [keys] if isinstance(keys, str) else list(keys)
        clip = bag_attr(attrs, "clip_below_air") if "clip_below_air" in attrs else True
        clip = clip if isinstance(clip, bool) else str(clip).lower() == "true"
        return cls(encoder, str(bag_attr(attrs, "plane")), int(bag_attr(attrs, "image_size")), clip, keys,
                   _hu_params(root) if root is not None else {})

    def prepare_case(self, case_id: str, volume: np.ndarray) -> None:
        """`volume`: (C, z, y, x); the extraction encodes the first channel."""
        mean, std = self.hu_params.get(case_id, (0.0, 1.0))
        self.volume = volume[0]
        self.hu = (mean, std)  # stored z-scores -> HU, as in the extraction

    def raw(self, box_start: np.ndarray, coord) -> np.ndarray:
        index = int(np.atleast_1d(coord)[0])
        mean, std = self.hu
        return np.ascontiguousarray(to_slice(self.volume, index, self.plane), dtype=np.float32) * std + mean

    def features(self, raw: torch.Tensor) -> torch.Tensor:
        from glovita.models.img_encoder.curia import preprocess_curia_slices

        x = preprocess_curia_slices(raw, size=self.image_size, clip_below_air=self.clip_below_air, hold_std=True)
        tokens = self.encoder.forward_features(x)
        parts = {"cls": tokens[:, 0], "patch_mean": tokens[:, 1:].mean(dim=1)}
        return torch.cat([parts[k] for k in self.feature_keys], dim=-1)

    def relevance(self, raw: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        # relative to the slice mean: the per-slice z-score removes it, so the gradient sums to zero per slice
        return (raw - raw.mean(dim=(-2, -1), keepdim=True)) * grad

    def place(self, case_map: np.ndarray, values: np.ndarray, box_start: np.ndarray, coord) -> float:
        index = int(np.atleast_1d(coord)[0])
        region = [slice(None)] * 3
        region[PLANE_AXIS[self.plane]] = index
        case_map[tuple(region)] += from_slice(values, self.plane)
        return 0.0


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_MAP_MAX_SIZE = 4096 * 4096  # pixels of the case map of 2D tile bags (slides: a downsampled level-0 grid)
TILE_ATTRS = ("tile_encoder", "tile_encoder_weights", "tile_read_level", "tile_size", "tile_mean", "tile_std", "tile_feature", "tile_pad_value")


class CaseSource:
    """Lazy access to one case's image for adapters that read their instances themselves (gigapixel slides)."""

    def __init__(self, reader, case_id: str):
        self.reader = reader
        self.case_id = case_id

    @property
    def shape(self) -> tuple[int, ...]:
        return (1, *self.reader.shape(self.case_id))  # channel axis first, like a case array


def _pair(value, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    values = [int(v) for v in (value if isinstance(value, (list, tuple)) else [value, value])]
    values = values * 2 if len(values) == 1 else values
    if len(values) != 2:
        raise ValueError(f"{name} must be one int or [height, width], got {value!r}")
    return values[0], values[1]


class TileInputs:
    """2D tiles (whole-slide images, other 2D images) encoded by a glovita image encoder.

    Bag attributes (besides the geometry: `instance_size` = level-0 tile size [h, w], `image_axes` "yx",
    `coords_axes` "xy" for (x, y) tile corners):

        extractor              "tiles"
        tile_encoder           JSON glovita encoder config (as `model.encoder`, e.g. {"encoder_type": "timm", "type": ...})
        tile_encoder_weights   optional state dict of that encoder (or a glovita run checkpoint: its 'encoder.' keys)
        tile_read_level        pyramid level the tiles were read at (default 0)
        tile_size              encoder input size after resizing the read tile, int or [h, w] (default: the read size)
        tile_mean, tile_std    per-channel normalisation of [0, 1] intensities (default: ImageNet)
        tile_feature           stored feature from forward_features: auto (pooled output as is; tokens: the CLS token
                               if the encoder has prefix tokens, else their mean), pooled, cls, mean, patch_mean
        tile_pad_value         value of pixels outside the slide (default 0)

    Reading (pyramid level), resizing and normalisation are part of the explained function. The relevance of an
    input pixel is (pixel - 255 * mean) * gradient (the normalised input times its gradient), summed over the
    channels, and lies on the read level; it is collected on a level-0 grid downsampled to at most
    INPUT_MAP_MAX_SIZE pixels.
    """

    def __init__(self, encoder: torch.nn.Module, instance_size, read_level: int = 0, tile_size=None, mean=IMAGENET_MEAN,
                 std=IMAGENET_STD, feature: str = "auto", pad_value: float = 0.0, autocast_dtype: torch.dtype | None = None):
        if feature not in ("auto", "pooled", "cls", "mean", "patch_mean"):
            raise ValueError(f"tile_feature must be auto, pooled, cls, mean or patch_mean, got {feature!r}")
        self.encoder = encoder
        self.instance_size = tuple(int(s) for s in instance_size)
        if len(self.instance_size) != 2 or min(self.instance_size) < 1:
            raise ValueError(f"tile bags need a 2D instance_size in level-0 pixels, got {instance_size!r}")
        self.read_level = int(read_level)
        self.tile_size = _pair(tile_size, "tile_size")
        self.mean = torch.tensor([float(m) for m in mean])
        self.std = torch.tensor([float(v) for v in std])
        self.feature = feature
        self.pad_value = float(pad_value)
        self.autocast_dtype = autocast_dtype

    @classmethod
    def from_attrs(cls, attrs: dict, map_path, device: torch.device, root: Path | None = None,
                   autocast_dtype: torch.dtype | None = None, batch_size: int = 2) -> TileInputs:
        from pydantic import TypeAdapter

        from glovita.cli.extract_bags import _encoder_state_dict
        from glovita.configs.model import EncoderConfig
        from glovita.models.factory import build_encoder

        config = bag_attr(attrs, "tile_encoder")
        if config is None:
            raise ValueError("tile bags need the 'tile_encoder' attribute (or glovita_explain --tile_encoder)")
        if isinstance(config, str):  # a path to a JSON file
            config = json.loads(Path(map_path(config)).read_text())
        encoder = build_encoder(TypeAdapter(EncoderConfig).validate_python(config))
        weights = bag_attr(attrs, "tile_encoder_weights")
        if weights:
            encoder.load_state_dict(_encoder_state_dict(map_path(weights)))
        prefer_sdpa(encoder)  # the AH-rule acts on scaled_dot_product_attention
        size = bag_attr(attrs, "instance_size")
        if size is None:
            raise ValueError("tile bags need the 'instance_size' attribute (level-0 tile size)")

        def get(key, default):
            value = bag_attr(attrs, key)
            return default if value is None else value

        return cls(encoder.eval().to(device), size, int(get("tile_read_level", 0)), get("tile_size", None),
                   get("tile_mean", IMAGENET_MEAN), get("tile_std", IMAGENET_STD), str(get("tile_feature", "auto")),
                   float(get("tile_pad_value", 0.0)), autocast_dtype)

    def case_source(self, reader, case_id: str) -> CaseSource:
        return CaseSource(reader, case_id)

    def prepare_case(self, case_id: str, source) -> None:
        if not isinstance(source, CaseSource):
            raise TypeError("TileInputs reads the tiles itself: pass case_source(reader, case_id)")
        self.source = source
        downsample = float(source.reader.level_downsamples(case_id)[self.read_level])
        self.read_size = tuple(max(1, int(round(s / downsample))) for s in self.instance_size)
        full = source.reader.shape(case_id)
        factor = min(1.0 / downsample, math.sqrt(INPUT_MAP_MAX_SIZE / max(int(np.prod(full)), 1)))
        self.map_scale = factor
        self.case_map_shape = tuple(max(1, int(math.ceil(s * factor))) for s in full)

    def map_shape(self) -> tuple[int, ...]:
        return self.case_map_shape

    def raw(self, box_start: np.ndarray, coord) -> np.ndarray:
        tile = self.source.reader.read_region(self.source.case_id, box_start, self.read_size, self.read_level, self.pad_value)
        return np.ascontiguousarray(tile, dtype=np.float32)

    def _normalised(self, raw: torch.Tensor) -> torch.Tensor:
        x = raw / 255.0
        if self.tile_size is not None and tuple(x.shape[-2:]) != self.tile_size:
            x = F.interpolate(x, size=self.tile_size, mode="bilinear", align_corners=False)
        channels = x.shape[1]
        mean, std = self._stats(channels, x)
        return (x - mean) / std

    def _stats(self, channels: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.mean, self.std
        if len(mean) != channels:
            mean, std = mean.mean().repeat(channels), std.mean().repeat(channels)
        return mean.to(like).view(1, -1, 1, 1), std.to(like).view(1, -1, 1, 1)

    def features(self, raw: torch.Tensor) -> torch.Tensor:
        out = self.encoder.forward_features(self._normalised(raw))
        if out.ndim == 2:
            if self.feature not in ("auto", "pooled"):
                raise ValueError(f"tile_feature={self.feature!r} needs token outputs, the encoder gives pooled features")
            return out
        prefix = int(getattr(self.encoder, "num_prefix_tokens", 0))
        feature = self.feature
        if feature == "auto":
            feature = "cls" if prefix > 0 else "mean"
        if feature == "pooled":
            raise ValueError("tile_feature='pooled' but the encoder returns tokens; use cls, mean or patch_mean")
        if feature == "cls":
            return out[:, 0]
        return out.mean(dim=1) if feature == "mean" else out[:, prefix:].mean(dim=1)

    def relevance(self, raw: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        mean, _ = self._stats(raw.shape[1], raw)
        return ((raw - 255.0 * mean) * grad).sum(dim=1)  # relative to the pixel value that normalises to 0

    def place(self, case_map: np.ndarray, values: np.ndarray, box_start: np.ndarray, coord) -> float:
        """Add the tile map (read-level pixels) onto the downsampled level-0 case map; returns the relevance outside it."""
        h, w = values.shape
        rows = ((int(box_start[0]) + (np.arange(h) + 0.5) * self.instance_size[0] / h) * self.map_scale).astype(np.int64)
        cols = ((int(box_start[1]) + (np.arange(w) + 0.5) * self.instance_size[1] / w) * self.map_scale).astype(np.int64)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        inside = (rr >= 0) & (rr < case_map.shape[0]) & (cc >= 0) & (cc < case_map.shape[1])
        np.add.at(case_map, (rr[inside], cc[inside]), values[inside])
        return float(values[~inside].sum())


INSTANCE_ADAPTERS = {
    "glovita_extract_bags": PatchInputs,
    "glovita_extract_bags:*": PatchInputs,  # any encoder type (residual_encoder, primus, nnfoundation with weights)
    "glovita_extract_slice_bags": SliceInputs,
    "tiles": TileInputs,
}


def has_tokens(inputs) -> bool:
    """Whether the adapter's features are token means (token relevance possible)."""
    return bool(getattr(inputs, "has_tokens", hasattr(inputs, "token_grids")))


def _adapter_class(extractor: str | None):
    if extractor is None:
        return None
    if extractor in INSTANCE_ADAPTERS:
        return INSTANCE_ADAPTERS[extractor]
    prefix = extractor.split(":", 1)[0]
    return INSTANCE_ADAPTERS.get(f"{prefix}:*") if ":" in extractor else None


def bag_extractor(attrs: dict) -> str | None:
    """The extractor that wrote a bag file: its `extractor` attribute, else recognised from older attributes."""
    extractor = bag_attr(attrs, "extractor")
    if extractor is not None:
        return str(extractor)
    if "plane" in attrs and "encoder" in attrs:
        return "glovita_extract_slice_bags"
    if "patch_size" in attrs and ("checkpoint" in attrs or "encoder_config" in attrs):
        return "glovita_extract_bags"
    if "tile_encoder" in attrs:
        return "tiles"
    return None


def build_instance_inputs(attrs: dict, map_path, device: torch.device, root: Path | None = None,
                          autocast_dtype: torch.dtype | None = None, batch_size: int = 2, overrides: dict | None = None):
    """The adapter that reproduces a bag file's feature extraction (see INSTANCE_ADAPTERS).

    `overrides`: attributes that replace or complete the file's (e.g. the tile encoder of a bag file converted from
    CLAM or TRIDENT); given tile attributes select the `tiles` adapter for files that name no known extractor.
    """
    attrs = dict(attrs)
    for key, value in (overrides or {}).items():
        if value is not None:
            attrs[key] = json.dumps(value) if isinstance(value, (list, dict)) else str(value) if isinstance(value, Path) else value
    extractor = bag_extractor(attrs)
    adapter = _adapter_class(extractor)
    if adapter is None and "tile_encoder" in (overrides or {}) and overrides["tile_encoder"] is not None:
        extractor, adapter = "tiles", TileInputs
    if adapter is None:
        known = ", ".join(INSTANCE_ADAPTERS)
        raise ValueError(
            f"no instance adapter for bag extractor {extractor!r} (known: {known}); add one to glovita.explain.instance_input"
            if extractor is not None
            else f"the bag file does not name its extractor (attribute 'extractor'; known: {known})"
        )
    return adapter.from_attrs(attrs, map_path, device, root, autocast_dtype, batch_size)


def case_input_relevance(head: torch.nn.Module, inputs, case_id: str, volume: np.ndarray, box_starts: np.ndarray, coords: np.ndarray,
                         lrp_scale: torch.Tensor, stored: torch.Tensor, standardize, instances: np.ndarray, device: torch.device,
                         dtype: torch.dtype | None, batch_size: int, grad_checkpointing: bool = True, report: dict | None = None) -> dict:
    """Relevance map of one case on its image grid from the chosen instances (rows of `lrp_scale` / `stored`).

    `volume` holds all channels (C, *spatial), or is the adapter's `case_source` for adapters that read the image
    themselves. Returns the map (*spatial; adapters with `map_shape`: on their grid, `map_scale` map pixels per
    image pixel), the relevance per instance that reached the image, the relevance that fell on padding, and the
    cosine of re-encoded and stored features per instance.
    """
    inputs.prepare_case(case_id, volume)
    case_map = np.zeros(inputs.map_shape() if hasattr(inputs, "map_shape") else volume.shape[1:], dtype=np.float32)
    assigned, cosines, outside = [], [], 0.0
    for start in range(0, len(instances), batch_size):
        chosen = instances[start : start + batch_size]
        raw = torch.from_numpy(np.stack([inputs.raw(box_starts[i], coords[i]) for i in chosen])).to(device).float().requires_grad_()
        with _frozen(inputs.encoder), _frozen(head), conservative_lrp(inputs.encoder, grad_checkpointing, report=report):
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                features = inputs.features(raw).float()
            standardized = features
            if standardize is not None:
                standardized = (features - standardize[0].to(device)) / standardize[1].to(device)
            pre = head.lrp_linearized(standardized)
            score = (lrp_scale[torch.as_tensor(chosen)].to(device) * pre).sum()
            (grad,) = torch.autograd.grad(score, raw)
        values = inputs.relevance(raw.detach(), grad).cpu().numpy()
        reference = stored[torch.as_tensor(chosen)]
        cosines += F.cosine_similarity(features.detach().cpu(), reference.float(), dim=1).tolist()
        for j, i in enumerate(chosen):
            assigned.append(float(values[j].sum()))
            outside += inputs.place(case_map, values[j], box_starts[i], coords[i])
    return {"map": case_map, "assigned": np.array(assigned), "outside": outside, "cosines": np.array(cosines),
            "map_scale": float(getattr(inputs, "map_scale", 1.0))}


def adapter_rule_check(inputs, case_id: str, volume: np.ndarray, box_start: np.ndarray, coord, device: torch.device,
                       dtype: torch.dtype | None, grad_checkpointing: bool = True) -> dict:
    """Do the LRP rules cover the adapter's encoder? A random linear read-out of the feature of one instance,
    with the encoder's constants zeroed, must be conserved by the input relevance (ratio 1)."""
    inputs.prepare_case(case_id, volume)
    raw = torch.from_numpy(inputs.raw(box_start, coord)[None]).to(device).float().requires_grad_()
    report: dict = {}
    with zeroed_constants(inputs.encoder), _frozen(inputs.encoder), conservative_lrp(inputs.encoder, grad_checkpointing, report=report):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            features = inputs.features(raw).float()
        weight = torch.randn(features.shape[-1], generator=torch.Generator().manual_seed(0)).to(device)
        score = (features * weight).sum()
        (grad,) = torch.autograd.grad(score, raw)
    relevance = float(inputs.relevance(raw.detach(), grad).sum())
    value = float(score.detach())
    return {"ratio": relevance / value if value != 0 else float("nan"), "warnings": rule_warnings(report)}
