from __future__ import annotations

import inspect

import torch
import torch.nn as nn

from glovita.models.img_encoder.common import replace_first_conv


def _set_module_by_path(root: nn.Module, dotted_path: str, module: nn.Module) -> None:
    parent_path, _, leaf = dotted_path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, leaf, module)


def _strip_classifier(backbone: nn.Module) -> int:
    """Remove the final classification layer of a torchvision model and return the feature dim it received.

    Only the last Linear of the classifier is replaced, so its other parts (LayerNorm2d + Flatten of
    ConvNeXt, the pooling/norm/MLP of MaxViT, the hidden layers of MobileNetV3/VGG/AlexNet, dropout)
    still run with their pretrained weights. A convolutional classifier (SqueezeNet) is replaced from its
    last convolution on by global average pooling.
    """
    for attr in ("fc", "classifier", "head", "heads"):
        module = getattr(backbone, attr, None)
        if not isinstance(module, nn.Module):
            continue
        if isinstance(module, nn.Linear):
            setattr(backbone, attr, nn.Identity())
            return int(module.in_features)
        linears = [(name, child) for name, child in module.named_modules() if isinstance(child, nn.Linear)]
        if linears:
            name, last = linears[-1]
            _set_module_by_path(module, name, nn.Identity())
            return int(last.in_features)
        if isinstance(module, nn.Sequential):
            children = list(module)
            conv_positions = [i for i, child in enumerate(children) if isinstance(child, nn.Conv2d)]
            if conv_positions:
                position = conv_positions[-1]
                in_channels = int(children[position].in_channels)
                setattr(backbone, attr, nn.Sequential(*children[:position], nn.AdaptiveAvgPool2d(1), nn.Flatten(1)))
                return in_channels
    raise RuntimeError(
        f"Could not strip classifier from torchvision model {backbone.__class__.__name__}."
    )


def _model_init_parameters(build_fn) -> dict[str, inspect.Parameter] | None:
    """Parameters of the model class that `build_fn` instantiates (built on the meta device, so for free)."""
    try:
        with torch.device("meta"):
            probe = build_fn(weights=None)
    except Exception:
        probe = build_fn(weights=None)
    parameters = inspect.signature(type(probe).__init__).parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return None
    return dict(parameters)


class TorchvisionEncoder(nn.Module):
    def __init__(
        self,
        type: str,
        pretrained: bool,
        input_channels: int,
        dropout: float | None = None,
        stochastic_depth_prob: float | None = None,
        model_kwargs: dict | None = None,
    ):
        super().__init__()
        import torchvision.models as tvm

        build_fn = getattr(tvm, type)
        build_kwargs = dict(model_kwargs or {})
        if pretrained:
            weights_enum = tvm.get_model_weights(type)
            build_kwargs["weights"] = weights_enum.DEFAULT
        else:
            build_kwargs["weights"] = None

        options = {
            key: value
            for key, value in (("dropout", dropout), ("stochastic_depth_prob", stochastic_depth_prob))
            if value is not None
        }
        init_parameters = _model_init_parameters(build_fn)
        if options:
            unsupported = [] if init_parameters is None else [key for key in options if key not in init_parameters]
            if unsupported:
                hint = " Use the head's dropout (e.g. --model.head.dropout) for dropout before the classifier." if "dropout" in unsupported else ""
                raise ValueError(f"torchvision model {type!r} does not support {unsupported}.{hint}")
            build_kwargs.update(options)
        # auxiliary classifiers (GoogLeNet, Inception v3) are never used by glovita (the pretrained
        # builders already drop them; they insist on aux_logits=True themselves)
        if not pretrained and init_parameters is not None and "aux_logits" in init_parameters and "aux_logits" not in build_kwargs:
            build_kwargs["aux_logits"] = False

        self.model = build_fn(**build_kwargs)
        if input_channels != 3 and not replace_first_conv(self.model, input_channels, (nn.Conv2d,), 3):
            raise ValueError(
                f"torchvision model {type!r} does not support automatic input channel patching."
            )
        self.output_dim = _strip_classifier(self.model)
        self.features_are_tokens = False
        self.num_prefix_tokens = 0

    def forward_features(self, x):
        features = self.model(x)
        if isinstance(features, tuple):  # e.g. InceptionOutputs / GoogLeNetOutputs
            features = features[0]
        return features
