"""Helpers shared by the image and video encoders: input-channel adaptation and unused-parameter handling."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def adapt_input_conv_weight(weight: torch.Tensor, input_channels: int) -> torch.Tensor:
    """Adapt a pretrained first-layer weight (O, I, *kernel) to `input_channels` input channels.

    Same rule as timm's `adapt_input_conv`, for any kernel dimensionality: one channel gets the sum of
    the pretrained channels; otherwise the pretrained channels are repeated cyclically and scaled by
    I / input_channels. The response to an input that is equal in all channels is kept exactly for one
    channel and multiples of I, and on average over the pretrained channels otherwise.
    """
    pretrained_channels = weight.shape[1]
    if input_channels == pretrained_channels:
        return weight.clone()
    if input_channels == 1:
        return weight.sum(dim=1, keepdim=True)
    repeats = math.ceil(input_channels / pretrained_channels)
    weight = weight.repeat(1, repeats, *([1] * (weight.ndim - 2)))[:, :input_channels]
    return weight * (pretrained_channels / input_channels)


def adapted_conv(conv: nn.Module, input_channels: int) -> nn.Module:
    """Copy of `conv` (Conv1d/2d/3d) with `input_channels` inputs and the weight adapted by `adapt_input_conv_weight`."""
    if conv.groups != 1:
        raise ValueError(f"Cannot adapt the input channels of a grouped convolution ({conv}).")
    new_conv = type(conv)(
        in_channels=input_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        new_conv.weight.copy_(adapt_input_conv_weight(conv.weight, input_channels))
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


def replace_first_conv(
    module: nn.Module,
    input_channels: int,
    conv_types: tuple[type[nn.Module], ...] = (nn.Conv2d,),
    expected_in_channels: int = 3,
) -> bool:
    """Replace the first convolution of `module` (depth-first in registration order) by an adapted copy.

    Returns False if the first convolution does not take `expected_in_channels` inputs (then nothing is changed).
    """
    for name, child in module.named_children():
        if isinstance(child, conv_types):
            if child.in_channels != expected_in_channels:
                return False
            setattr(module, name, adapted_conv(child, input_channels))
            return True
        if replace_first_conv(child, input_channels, conv_types, expected_in_channels):
            return True
    return False


def adapt_hf_input_channels(model: nn.Module, input_channels: int) -> None:
    """Adapt the patch embedding of a Hugging Face vision model (ViT, DINOv2, ...) to `input_channels`."""
    config = model.config
    pretrained_channels = int(getattr(config, "num_channels", 3))
    if input_channels == pretrained_channels:
        return
    if not replace_first_conv(model, input_channels, (nn.Conv2d,), pretrained_channels):
        raise ValueError(
            f"Could not adapt {type(model).__name__} to {input_channels} input channels: "
            f"no {pretrained_channels}-channel input convolution found."
        )
    # the HF patch embeddings check the channel count of the input
    for submodule in model.modules():
        if type(submodule).__name__.endswith("Embeddings") and getattr(submodule, "num_channels", None) == pretrained_channels:
            submodule.num_channels = input_channels
    config.num_channels = input_channels


def ignore_state_dict_keys(module: nn.Module, names: list[str]) -> None:
    """Drop the state-dict entries `names` (relative to `module`, with their sub-keys) when loading into `module`.

    Keeps checkpoints that still contain removed or converted parameters loadable with strict=True.
    """
    names = list(names)

    def _hook(_module, state_dict, prefix, *_args):
        for key in list(state_dict):
            if not key.startswith(prefix):
                continue
            relative = key[len(prefix):]
            if any(relative == name or relative.startswith(f"{name}.") for name in names):
                state_dict.pop(key)

    module.register_load_state_dict_pre_hook(_hook)


def parameters_to_buffers(root: nn.Module, parameter_names: list[str]) -> None:
    """Turn the named parameters of `root` into non-persistent buffers of the same value.

    For parameters the forward pass never uses (e.g. a classifier pooler or an unused mask token):
    the modules stay in place, so code that accesses them keeps working, but they are no longer
    trainable parameters that DDP (find_unused_parameters=False) would wait for. Checkpoints that
    still contain them load with strict=True.
    """
    for name in parameter_names:
        owner_name, _, leaf = name.rpartition(".")
        owner = root.get_submodule(owner_name) if owner_name else root
        param = getattr(owner, leaf)
        delattr(owner, leaf)
        owner.register_buffer(leaf, param.detach().clone(), persistent=False)
    if parameter_names:
        ignore_state_dict_keys(root, list(parameter_names))


def parameter_to_buffer(module: nn.Module, name: str) -> None:
    """Turn the single parameter `module.<name>` into a non-persistent buffer (see `parameters_to_buffers`)."""
    param = getattr(module, name, None)
    if not isinstance(param, nn.Parameter):
        return
    delattr(module, name)
    module.register_buffer(name, param.detach().clone(), persistent=False)
    ignore_state_dict_keys(module, [name])


def hf_num_prefix_tokens(model: nn.Module) -> int:
    """Number of tokens before the patch tokens in `last_hidden_state` of a Hugging Face ViT-style model."""
    embeddings = getattr(model, "embeddings", None)
    if embeddings is None or getattr(embeddings, "cls_token", None) is None:
        return 0
    count = 1
    if getattr(embeddings, "distillation_token", None) is not None:
        count += 1
    register_tokens = getattr(embeddings, "register_tokens", None)
    if register_tokens is not None:
        count += int(register_tokens.shape[1])
    return count
