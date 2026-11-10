from __future__ import annotations

import numpy as np
import torch


class AlbumentationsTransformAdapter:
    """Run an albumentations pipeline on PIL images, HW/HWC arrays or CHW tensors.

    When `mean` and `std` are given, the pipeline is expected to end before
    normalization: non-uint8 inputs are converted to float32 in [0, 1] first, and
    the adapter normalizes per channel afterwards (statistics fitted to the
    image's channel count; see `two_dim.normalization`) and returns a float32
    CHW tensor.
    """

    def __init__(self, transform, mean=None, std=None):
        self.transform = transform
        self.mean = mean
        self.std = std

    def __call__(self, image):
        from glovita.augmentation.policies.two_dim.normalization import (
            normalize_hwc_to_tensor,
            to_albumentations_input,
            to_hwc_array,
        )

        image = to_hwc_array(image)
        if self.mean is not None and self.std is not None:
            image = to_albumentations_input(image)
        image = self.transform(image=image)["image"]
        if self.mean is None or self.std is None:
            return image
        return normalize_hwc_to_tensor(image, self.mean, self.std)


class BatchgeneratorsTransformAdapter:
    """Adapter for single-sample 3D volumes.

    Expects a channel-first volume and returns the transformed image payload as
    a float32 tensor. batchgeneratorsv2 transforms operate on float torch
    tensors, so integer or half-precision inputs are cast to float32 first.
    """

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(np.asarray(image)))
        if image.dtype != torch.float32:
            image = image.float()
        result = self.transform(image=image)
        if isinstance(result, dict) and "image" in result:
            image = result["image"]
        else:
            image = result
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(np.ascontiguousarray(image))
        return image.float()
