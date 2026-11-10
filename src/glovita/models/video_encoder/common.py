from __future__ import annotations

import inspect

import torch
import torch.nn as nn

from glovita.models.img_encoder.common import replace_first_conv


def filter_supported_kwargs(fn, kwargs: dict) -> dict:
    signature = inspect.signature(fn)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return kwargs
    accepted = set(signature.parameters)
    return {key: value for key, value in kwargs.items() if key in accepted}


def replace_first_conv3d(module: nn.Module, input_channels: int) -> bool:
    """Adapt the first Conv3d (3 RGB inputs) to `input_channels` with timm's adapt_input_conv rule."""
    return replace_first_conv(module, input_channels, (nn.Conv3d,), 3)


def infer_linear_dim(module: nn.Module) -> int | None:
    if isinstance(module, nn.Linear):
        return int(module.in_features)
    if isinstance(module, nn.Sequential):
        for child in reversed(list(module.children())):
            dim = infer_linear_dim(child)
            if dim is not None:
                return dim
    if isinstance(module, nn.ModuleList):
        for child in reversed(list(module)):
            dim = infer_linear_dim(child)
            if dim is not None:
                return dim
    for child in reversed(list(module.children())):
        dim = infer_linear_dim(child)
        if dim is not None:
            return dim
    return None


def _set_module_by_path(root: nn.Module, dotted_path: str, module: nn.Module) -> None:
    parts = dotted_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = module
    else:
        setattr(parent, last, module)


_OUTPUT_ACTIVATIONS = (nn.Softmax, nn.Sigmoid, nn.LogSoftmax)


def strip_last_linear(backbone: nn.Module) -> int:
    """Remove the final classification layer and return the dim of the features it received.

    The last Linear becomes an Identity; an output activation of the head that owns it (e.g. the
    Softmax of pytorchvideo's X3D/ResNet heads, applied in eval mode) is removed too, so the features
    are not turned into probabilities. Pooling and dropout of the head are kept. Without a Linear, a
    final 1x1x1 Conv3d classifier (torchvision S3D) is replaced instead.
    """
    named = list(backbone.named_modules())
    linears = [(name, module) for name, module in named if isinstance(module, nn.Linear)]
    if linears:
        path, last = linears[-1]
        dim = int(last.in_features)
    else:
        convs = [
            (name, module)
            for name, module in named
            if isinstance(module, nn.Conv3d) and tuple(module.kernel_size) == (1, 1, 1) and name.split(".")[0] in ("classifier", "head", "fc")
        ]
        if not convs:
            raise RuntimeError(
                f"Could not find a linear classifier head on {backbone.__class__.__name__}."
            )
        path, last = convs[-1]
        dim = int(last.in_channels)
    _set_module_by_path(backbone, path, nn.Identity())
    parent_path = path.rpartition(".")[0]
    parent = backbone.get_submodule(parent_path) if parent_path else backbone
    if isinstance(getattr(parent, "activation", None), _OUTPUT_ACTIVATIONS):
        parent.activation = None
    return dim


def default_intermediate_names(model: nn.Module) -> list[str]:
    if all(hasattr(model, name) for name in ("stem", "layer1", "layer2", "layer3", "layer4")):
        return ["stem", "layer1", "layer2", "layer3", "layer4"]
    return []


def stage_channels(model: nn.Module, module_names: list[str]) -> dict[str, int]:
    """Output channels of the named stages: those of the last normalisation or convolution layer inside each."""
    channels: dict[str, int] = {}
    module_map = dict(model.named_modules())
    missing = [name for name in module_names if name not in module_map]
    if missing:
        candidates = [name for name, _ in model.named_modules() if name and name.count(".") <= 1][:40]
        raise ValueError(
            f"Requested intermediate modules {missing} are not present on {model.__class__.__name__}; "
            f"set intermediate_names to module names such as {candidates}."
        )
    for name in module_names:
        found = None
        for module in module_map[name].modules():
            if isinstance(module, (nn.modules.batchnorm._NormBase, nn.GroupNorm, nn.LayerNorm)):
                found = getattr(module, "num_features", None) or getattr(module, "num_channels", None)
            elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                found = module.out_channels
        if found is not None:
            channels[name] = int(found)
    return channels


def capture_named_intermediates(
    model: nn.Module,
    module_names: list[str],
    forward_fn,
):
    outputs: dict[str, torch.Tensor] = {}
    module_map = dict(model.named_modules())
    missing = [name for name in module_names if name not in module_map]
    if missing:
        raise ValueError(
            f"Requested intermediate modules are not present on {model.__class__.__name__}: {missing}"
        )

    hooks = []
    for name in module_names:
        module = module_map[name]

        def _make_hook(module_name: str):
            def _hook(_module, _inputs, output):
                outputs[module_name] = output

            return _hook

        hooks.append(module.register_forward_hook(_make_hook(name)))

    try:
        final_output = forward_fn()
    finally:
        for hook in hooks:
            hook.remove()

    return final_output, outputs
