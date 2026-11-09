"""MIL explanations down to the image: carry each instance's LRP relevance through its encoder onto the pixels/voxels.

xMIL-LRP splits the bag score exactly over the instances. With the head linearised as for `lrp`
(`lrp_linearized`, normalisation denominators held constant), the relevance of instance i is an affine
function of its feature, r_i(f) = lrp_scale_i . pre_activation(f). The instance is re-encoded from the
image with the bag's encoder, and r_i is propagated through the encoder and its preprocessing with
conservative LRP (glovita.explain.rules): gradient x input of the re-encoded instance. Summing the
instance maps over all instances gives a relevance map of the case on the image grid.

Adapters reproduce the feature extraction of the bag files:

- `PatchInputs`: 3D patch bags of glovita_extract_bags (nnFoundation encoders, feature = mean of the tokens);
- `SliceInputs`: 2D slice bags of glovita_extract_slice_bags (Curia, features from the CLS token and/or the
  mean patch token); the slice preprocessing (resize, clip, per-slice z-score) is part of the explained
  function, with the z-score denominator held constant (LN-rule), so the map is on the original slice grid.

The share of each instance's relevance that reaches the image (the rest stays with the encoder's biases
and constants) is reported per instance, and the re-encoded features are compared with the stored ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from glovita.explain.geometry import bag_attr
from glovita.explain.rules import _frozen, conservative_lrp
from glovita.explain.tokens import crop_padded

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


class PatchInputs:
    """3D patches of glovita_extract_bags: the feature is the mean of the encoder's output tokens."""

    def __init__(self, encoder: torch.nn.Module, patch_size: tuple[int, ...]):
        self.encoder = encoder
        self.patch_size = tuple(int(p) for p in patch_size)

    @classmethod
    def from_attrs(cls, attrs: dict, map_path, device: torch.device) -> PatchInputs:
        from glovita.configs.model import nnFoundationEncoderConfig
        from glovita.models.factory import build_encoder

        if "checkpoint" not in attrs or "patch_size" not in attrs:
            raise ValueError("patch bags need the 'checkpoint' and 'patch_size' attributes of glovita_extract_bags")
        patch_size = tuple(int(p) for p in bag_attr(attrs, "patch_size"))
        config = nnFoundationEncoderConfig(checkpoint_path=map_path(bag_attr(attrs, "checkpoint")), input_shape=patch_size)
        return cls(build_encoder(config).eval().to(device), patch_size)

    def prepare_case(self, case_id: str, volume: np.ndarray) -> None:
        self.volume = volume
        self.fill = float(volume.min())  # extraction pads volumes smaller than a patch with the volume minimum

    def raw(self, box_start: np.ndarray, coord) -> np.ndarray:
        return crop_padded(self.volume, box_start, self.patch_size, self.fill)

    def features(self, raw: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_features(raw.unsqueeze(1))

    def relevance(self, raw: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        return raw * grad

    def place(self, case_map: np.ndarray, values: np.ndarray, box_start: np.ndarray, coord) -> float:
        """Add the patch map at its box; returns the relevance that falls outside the volume (padding)."""
        src = tuple(slice(max(int(s), 0) - int(s), min(int(s) + n, dim) - int(s)) for s, n, dim in zip(box_start, values.shape, case_map.shape))
        dst = tuple(slice(max(int(s), 0), min(int(s) + n, dim)) for s, n, dim in zip(box_start, values.shape, case_map.shape))
        case_map[dst] += values[src]
        return float(values.sum() - values[src].sum())


class SliceInputs:
    """2D slices of glovita_extract_slice_bags (Curia): preprocessing and encoder as in the extraction."""

    def __init__(self, encoder: torch.nn.Module, plane: str, image_size: int, clip_below_air: bool, feature_keys: list[str],
                 hu_params: dict[str, tuple[float, float]]):
        self.encoder = encoder
        self.plane = plane
        self.image_size = int(image_size)
        self.clip_below_air = bool(clip_below_air)
        self.feature_keys = list(feature_keys)
        self.hu_params = hu_params

    @classmethod
    def from_attrs(cls, attrs: dict, map_path, device: torch.device, root: Path | None) -> SliceInputs:
        from glovita.cli.extract_slice_bags import _hu_params
        from glovita.models.img_encoder.curia import CuriaEncoder

        missing = [k for k in ("encoder", "plane", "image_size") if k not in attrs]
        if missing:
            raise ValueError(f"slice bags need the attributes {missing} of glovita_extract_slice_bags")
        encoder_path = str(bag_attr(attrs, "encoder"))
        if Path(str(map_path(encoder_path))).exists():
            encoder_path = str(map_path(encoder_path))
        encoder = CuriaEncoder(type=encoder_path, pretrained=True).eval().to(device)
        if hasattr(encoder.model, "set_attn_implementation"):
            try:
                encoder.model.set_attn_implementation("sdpa")  # the AH-rule acts on scaled_dot_product_attention
            except (ValueError, ImportError):
                pass
        keys = bag_attr(attrs, "feature_keys") if "feature_keys" in attrs else ["cls"]
        keys = [keys] if isinstance(keys, str) else list(keys)
        clip = bag_attr(attrs, "clip_below_air") if "clip_below_air" in attrs else True
        clip = clip if isinstance(clip, bool) else str(clip).lower() == "true"
        return cls(encoder, str(bag_attr(attrs, "plane")), int(bag_attr(attrs, "image_size")), clip, keys,
                   _hu_params(root) if root is not None else {})

    def prepare_case(self, case_id: str, volume: np.ndarray) -> None:
        mean, std = self.hu_params.get(case_id, (0.0, 1.0))
        self.volume = volume
        self.hu = (mean, std)  # stored z-scores -> HU, as in the extraction

    def raw(self, box_start: np.ndarray, coord) -> np.ndarray:
        index = int(np.atleast_1d(coord)[0])
        mean, std = self.hu
        return np.ascontiguousarray(to_slice(self.volume, index, self.plane), dtype=np.float32) * std + mean

    def features(self, raw: torch.Tensor) -> torch.Tensor:
        x = raw.unsqueeze(1)  # (B, 1, rows, cols) in HU
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bicubic", align_corners=False, antialias=True)
        if self.clip_below_air:
            x = x.clamp_min(-1000.0)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6).detach()  # LN-rule for the per-slice z-score
        tokens = self.encoder.forward_features((x - mean) / std)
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


def build_instance_inputs(attrs: dict, map_path, device: torch.device, root: Path | None):
    """The adapter that reproduces a bag file's feature extraction (slice bags: 'plane'; patch bags: 'patch_size')."""
    if "plane" in attrs:
        return SliceInputs.from_attrs(attrs, map_path, device, root)
    return PatchInputs.from_attrs(attrs, map_path, device)


def case_input_relevance(head: torch.nn.Module, inputs, case_id: str, volume: np.ndarray, box_starts: np.ndarray, coords: np.ndarray,
                         lrp_scale: torch.Tensor, stored: torch.Tensor, standardize, instances: np.ndarray, device: torch.device,
                         dtype: torch.dtype | None, batch_size: int, grad_checkpointing: bool = True) -> dict:
    """Relevance map of one case on its image grid from the chosen instances (rows of `lrp_scale` / `stored`).

    Returns the map, the relevance per instance that reached the image, the relevance that fell on padding,
    and the cosine of re-encoded and stored features per instance.
    """
    inputs.prepare_case(case_id, volume)
    case_map = np.zeros(volume.shape, dtype=np.float32)
    assigned, cosines, outside = [], [], 0.0
    for start in range(0, len(instances), batch_size):
        chosen = instances[start : start + batch_size]
        raw = torch.from_numpy(np.stack([inputs.raw(box_starts[i], coords[i]) for i in chosen])).to(device).float().requires_grad_()
        with _frozen(inputs.encoder), _frozen(head), conservative_lrp(inputs.encoder, grad_checkpointing):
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
    return {"map": case_map, "assigned": np.array(assigned), "outside": outside, "cosines": np.array(cosines)}
