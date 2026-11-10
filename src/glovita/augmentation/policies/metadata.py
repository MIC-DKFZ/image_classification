from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


TransformBuilder = Callable[..., object]


@dataclass(frozen=True)
class TrainPolicySpec:
    build: TransformBuilder
    default_kwargs: dict = field(default_factory=dict)


# Encoder-derived preprocessing values are tagged with these thin subclasses so
# the registry can tell them apart from values the user set explicitly, even
# after both were merged into one kwargs dict. They behave exactly like the
# plain builtins and are converted back before reaching a policy builder.
class _EncoderDefaultInt(int):
    __slots__ = ()


class _EncoderDefaultFloat(float):
    __slots__ = ()


class _EncoderDefaultTuple(tuple):
    __slots__ = ()


_ENCODER_DEFAULT_TYPES = (_EncoderDefaultInt, _EncoderDefaultFloat, _EncoderDefaultTuple)


def mark_encoder_default(value):
    """Tag `value` as an encoder-derived default (lower priority than explicit settings)."""
    if value is None or isinstance(value, (bool, *_ENCODER_DEFAULT_TYPES)):
        return value
    if isinstance(value, int):
        return _EncoderDefaultInt(value)
    if isinstance(value, float):
        return _EncoderDefaultFloat(value)
    if isinstance(value, (tuple, list)):
        return _EncoderDefaultTuple(plain_value(v) for v in value)
    return value


def is_encoder_default(value) -> bool:
    return isinstance(value, _ENCODER_DEFAULT_TYPES)


def plain_value(value):
    """Strip the encoder-default tag (recursively for tuples/lists)."""
    if isinstance(value, _EncoderDefaultInt):
        return int(value)
    if isinstance(value, _EncoderDefaultFloat):
        return float(value)
    if isinstance(value, (tuple, list)):
        return tuple(plain_value(v) for v in value)
    return value
