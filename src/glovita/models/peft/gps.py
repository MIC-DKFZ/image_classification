"""GPS — Gradient-based Parameter Selection (CVPR 2024).

Before training, the gradients of a few calibration batches select, for every weight matrix of the
backbone, the top-k elements per row (output neuron) by |gradient|; only these elements (plus
biases / layer-scale gammas, and the head) are trained.

Selected elements are trained with per-element masks: the gradients of all other elements are
zeroed by tensor hooks, and weight decay is applied to the selected elements only (the optimizer's
own decay is switched off for these tensors and applied with the mask in an optimizer pre-hook),
so frozen elements stay exactly at their pretrained values with any optimizer.

Paper: https://arxiv.org/abs/2312.10136
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import inspect
import logging
from contextlib import nullcontext

import numpy as np
import torch
from accelerate import Accelerator

_logger = logging.getLogger("train")


@dataclass
class _GPSRuntime:
    """Internal runtime configuration for GPS, kept separate from the Pydantic config."""
    topk_per_row: int = 1
    calib_batches: int = 1
    keep_trainable_name_substrings: Tuple[str, ...] = ("bias", "gamma")
    always_freeze_name_substrings: Tuple[str, ...] = ("norm", "pos_embed", "cls_token")


class GPS:
    """Lightweight mixin that stores GPS configuration on a plain ``nn.Module``."""

    def __init__(self, gps_topk_per_row: int = 1, gps_calib_batches: int = 1, *args, **kwargs):
        self.gps_cfg = _GPSRuntime(topk_per_row=gps_topk_per_row, calib_batches=gps_calib_batches)
        self._gps_done = False
        self._gps_masks: Dict[str, torch.Tensor] = {}
        self._gps_hook_handles = []


def maybe_apply_gps(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader,
    loss_fn,
    accelerator: Accelerator,
    masks: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Select the GPS elements once before the main training loop starts.

    *model*, *optimizer* and *train_loader* may be Accelerate-prepared; the calibration batches are
    the first batches of *train_loader* itself (same collate function, sampler and batch size).
    *masks*: the masks of a resumed run (``load_gps_masks``), applied without calibrating again.
    """
    base_model = accelerator.unwrap_model(model)
    gps_cfg = getattr(base_model, "gps_cfg", None)
    if gps_cfg is None or getattr(base_model, "_gps_done", False):
        return

    target_model = getattr(base_model, "model", base_model)
    if masks is None:
        calculate_gradient(
            model=model,
            batches=calibration_batches(train_loader, gps_cfg.calib_batches),
            loss_fn=loss_fn,
            device=accelerator.device,
            autocast_ctx=accelerator.autocast,
        )
        masks = build_train_masks_percell_topk(
            model=target_model,
            topk_per_row=int(gps_cfg.topk_per_row),
            always_freeze=gps_cfg.always_freeze_name_substrings,
            always_trainable=gps_cfg.keep_trainable_name_substrings,
        )
    else:
        names = {name for name, _ in target_model.named_parameters()}
        if set(masks) - names:
            raise ValueError(f"GPS masks of the resumed run do not fit this model: {sorted(set(masks) - names)[:5]} ...")
        if accelerator.is_main_process:
            print("[GPS] Using the element selection of the resumed run.")
    base_model._gps_masks = masks
    device_masks = apply_gradient_masks_(target_model, masks, store_handles_list=base_model._gps_hook_handles)
    base_model.zero_grad(set_to_none=True)
    _prune_frozen_params_from_optimizer(optimizer)
    install_masked_weight_decay(optimizer, device_masks)
    base_model._gps_done = True

    if accelerator.is_main_process:
        print(f"[GPS] Applied per-cell top-{gps_cfg.topk_per_row} gradient masking.")


def gps_state_dict(model: torch.nn.Module, accelerator: Accelerator) -> Optional[dict]:
    """The selected GPS elements, bit-packed for last.pt (None without GPS or before calibration)."""
    base_model = accelerator.unwrap_model(model)
    if getattr(base_model, "gps_cfg", None) is None or not getattr(base_model, "_gps_done", False):
        return None
    packed = {}
    for name, mask in base_model._gps_masks.items():
        flat = mask.detach().cpu().reshape(-1).bool()
        if bool(flat.all()):
            packed[name] = {"shape": tuple(mask.shape), "fill": 1}
        elif not bool(flat.any()):
            packed[name] = {"shape": tuple(mask.shape), "fill": 0}
        else:
            packed[name] = {"shape": tuple(mask.shape), "bits": torch.from_numpy(np.packbits(flat.numpy()))}
    return packed


def load_gps_masks(packed: Optional[dict]) -> Optional[Dict[str, torch.Tensor]]:
    """Unpack ``gps_state_dict`` output into float32 CPU masks (as built by calibration)."""
    if not packed:
        return None
    masks = {}
    for name, entry in packed.items():
        shape = tuple(entry["shape"])
        if "fill" in entry:
            masks[name] = torch.full(shape, float(entry["fill"]), dtype=torch.float32)
        else:
            n = int(np.prod(shape)) if shape else 1
            bits = np.unpackbits(entry["bits"].numpy())[:n]
            masks[name] = torch.from_numpy(bits.astype(np.float32)).reshape(shape)
    return masks


def calibration_batches(loader, num_batches: int) -> list:
    """The first *num_batches* batches of *loader* (any wrapping), without disturbing its iteration state.

    An Accelerate-prepared loader is read through its base DataLoader (same dataset, sharded batch
    sampler and collate function): abandoning an iterator of the prepared loader would leave it
    registered as the active dataloader of the gradient state.
    """
    source = getattr(loader, "base_dataloader", loader)
    had_workers = getattr(source, "_iterator", None) is not None
    batches = []
    iterator = iter(source)
    try:
        for _ in range(max(1, int(num_batches))):
            try:
                batches.append(next(iterator))
            except StopIteration:
                break
    finally:
        del iterator
        # persistent workers started only for calibration would otherwise stay alive next to the training loader's
        cached = getattr(source, "_iterator", None)
        if not had_workers and cached is not None and hasattr(cached, "_shutdown_workers"):
            cached._shutdown_workers()
            source._iterator = None
    if not batches:
        raise RuntimeError("GPS: the training loader yielded no calibration batch.")
    return batches


def move_to_device(batch, device):
    """Move tensors in (nested) tuples / lists / dicts to *device*; other values are kept."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, tuple) and hasattr(batch, "_fields"):  # namedtuple
        return type(batch)(*(move_to_device(v, device) for v in batch))
    if isinstance(batch, (list, tuple)):
        return type(batch)(move_to_device(v, device) for v in batch)
    if hasattr(batch, "to") and callable(batch.to):
        return batch.to(device)
    return batch


def _accepts_target(model: torch.nn.Module) -> bool:
    module = getattr(model, "module", model)
    module = getattr(module, "_orig_mod", module)
    try:
        return "target" in inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False


def calculate_gradient(
    model: torch.nn.Module,
    batches,
    loss_fn,
    device=None,
    autocast_ctx=None,
):
    """Run forward + backward over *batches* ((inputs, targets) pairs) to populate .grad; no optimizer step.

    Inputs may be tensors or (nested) dicts / lists of tensors (e.g. MIL bags). Under DDP the
    backward pass all-reduces the gradients, so every process selects the same elements.
    """
    model.train()
    model.zero_grad(set_to_none=True)
    if device is None:
        device = next(model.parameters()).device
    pass_target = _accepts_target(model)

    for inputs, targets in batches:
        inputs = move_to_device(inputs, device)
        targets = move_to_device(targets, device)
        with (autocast_ctx() if autocast_ctx is not None else nullcontext()):
            outputs = model(inputs, target=targets) if pass_target else model(inputs)
            loss = loss_fn(outputs, targets)
        loss.backward()


def build_train_masks_percell_topk(
    model: torch.nn.Module,
    topk_per_row: int,
    always_freeze: Tuple[str, ...],
    always_trainable: Tuple[str, ...],
) -> Dict[str, torch.Tensor]:
    """
    Returns dict[name] = train_mask tensor on CPU (float32), same shape as param:
      1.0 => trainable
      0.0 => frozen

    "Per-cell topk" behavior:
      - For tensors with ndim >= 2: reshape to [rows, cols] where rows = dim0 and cols = prod(rest),
        then for each row keep top-k |grad| entries (train_mask=1).
      - For tensors with ndim == 1: keep none by default unless always_trainable matches
        (biases, layer-scale gammas).
      - Tensors without a gradient (frozen, or not used in the forward pass) are frozen.
    """
    masks: Dict[str, torch.Tensor] = {}
    k = max(0, int(topk_per_row))

    for name, p in model.named_parameters():
        # No grad produced (frozen or unused in the forward pass) => freeze
        if p.grad is None or any(s in name for s in always_freeze):
            train_mask = torch.zeros_like(p.detach(), device="cpu", dtype=torch.float32)
            masks[name] = train_mask
            continue

        # biases / layer-scale gammas stay fully trainable
        if any(s in name for s in always_trainable):
            train_mask = torch.ones_like(p.detach(), device="cpu", dtype=torch.float32)
            masks[name] = train_mask
            continue

        g = p.grad.detach().float().cpu()
        if g.numel() == 0:
            train_mask = torch.zeros_like(p.detach(), device="cpu", dtype=torch.float32)
            masks[name] = train_mask
            continue

        if g.ndim < 2:
            # 1D parameters: default freeze (unless name rules above made it trainable)
            train_mask = torch.zeros_like(g, dtype=torch.float32)
            masks[name] = train_mask
            continue

        rows = g.shape[0]
        cols = int(np.prod(g.shape[1:]))

        g2 = g.reshape(rows, cols).abs()

        if k <= 0:
            m2 = torch.zeros_like(g2, dtype=torch.float32)
        elif k >= cols:
            m2 = torch.ones_like(g2, dtype=torch.float32)
        else:
            # topk indices per row
            # torch.topk is fine here (small calib batch)
            _, idx = torch.topk(g2, k=k, dim=1, largest=True, sorted=False)
            m2 = torch.zeros_like(g2, dtype=torch.float32)
            m2.scatter_(1, idx, 1.0)

        train_mask = m2.reshape(g.shape)
        # ensure same shape as param (should be)
        if train_mask.shape != p.shape:
            # fallback: broadcast-safe freeze (shouldn't happen, but don't crash)
            _logger.warning(f"[GPS] Mask shape mismatch for {name}: {train_mask.shape} vs {tuple(p.shape)}. Freezing tensor.")
            train_mask = torch.zeros_like(p.detach(), device="cpu", dtype=torch.float32)

        masks[name] = train_mask

    # Optional: print stats
    _print_mask_stats(masks)
    return masks


def apply_gradient_masks_(
    model: torch.nn.Module,
    masks: Dict[str, torch.Tensor],
    store_handles_list: Optional[list] = None,
):
    """
    Applies per-element masks by registering backward hooks:
        grad <- grad * train_mask

    Also sets requires_grad=False for tensors that are fully frozen (mask sum == 0),
    so optimizers can ignore them. Returns {param: bool mask on its device} for the partially
    trainable tensors.
    """
    name_to_param = dict(model.named_parameters())
    device_masks = {}

    for name, train_mask_cpu in masks.items():
        p = name_to_param.get(name, None)
        if p is None:
            continue

        # if completely frozen, flip requires_grad off (saves optimizer work)
        if float(train_mask_cpu.sum().item()) == 0.0:
            p.requires_grad_(False)
            continue
        else:
            p.requires_grad_(True)

        if bool(train_mask_cpu.all()):
            continue  # fully trainable: no mask needed

        # Register hook for per-element freezing (bool mask on the param device)
        train_mask = train_mask_cpu.to(device=p.device).bool()
        device_masks[p] = train_mask

        def _hook(grad, m=train_mask):
            if grad is None:
                return None
            return grad * m.to(dtype=grad.dtype)

        h = p.register_hook(_hook)
        if store_handles_list is not None:
            store_handles_list.append(h)
    return device_masks


def _print_mask_stats(masks: Dict[str, torch.Tensor]):
    total = 0
    trainable = 0
    for n, m in masks.items():
        t = m.numel()
        tr = int(m.sum().item())
        total += t
        trainable += tr
    pct = (100.0 * trainable / total) if total else 0.0
    print("---------------------------------------------------------------")
    print(f"[GPS] Trainable elements / Total elements: {trainable} / {total} ({pct:.4f}%)")
    print("---------------------------------------------------------------")


def _prune_frozen_params_from_optimizer(optimizer: torch.optim.Optimizer) -> None:
    for group in optimizer.param_groups:
        group["params"] = [param for param in group["params"] if param.requires_grad]


def _decoupled_weight_decay(optimizer: torch.optim.Optimizer, group: dict) -> bool:
    """Whether *optimizer* applies weight decay as p -= lr * wd * p (AdamW style) rather than via the gradient."""
    if isinstance(optimizer, torch.optim.AdamW) or type(optimizer).__name__ in ("AdamW", "Muon", "Lion"):
        return True
    return any(bool(group.get(key, False)) for key in ("decoupled_weight_decay", "decoupled_decay", "decouple_decay"))


def install_masked_weight_decay(optimizer: torch.optim.Optimizer, masks: Dict[torch.nn.Parameter, torch.Tensor]) -> None:
    """Apply weight decay only to the selected elements of the masked tensors.

    For every param group holding a masked tensor, the optimizer's own decay is switched off during
    step() and applied here instead: elementwise with the mask for masked tensors, unchanged for
    the other tensors of the group. Decoupled decay (AdamW) shrinks the parameters before the step;
    coupled decay (SGD, Adam, RMSprop, ...) is added to the gradient, as the optimizer would do.
    """
    opt = getattr(optimizer, "optimizer", optimizer)  # Accelerate wraps the torch optimizer
    groups = [g for g in opt.param_groups if g.get("weight_decay", 0) and any(p in masks for p in g["params"])]
    if not groups:
        return

    def _pre_step(_optimizer, _args, _kwargs):
        with torch.no_grad():
            for group in groups:
                wd = group["weight_decay"]
                group["_gps_weight_decay"] = wd
                group["weight_decay"] = 0.0
                decoupled = _decoupled_weight_decay(opt, group)
                lr = group["lr"]
                for p in group["params"]:
                    if p.grad is None:  # torch optimizers skip these entirely, decay included
                        continue
                    m = masks.get(p)
                    decay = p if m is None else p * m.to(p.dtype)
                    if decoupled:
                        p.sub_(decay * (lr * wd))
                    else:
                        p.grad.add_(decay, alpha=wd)

    def _post_step(_optimizer, _args, _kwargs):
        for group in groups:
            group["weight_decay"] = group.pop("_gps_weight_decay")

    opt.register_step_pre_hook(_pre_step)
    opt.register_step_post_hook(_post_step)
