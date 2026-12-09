"""Stain normalisation for RGB histology images."""

from typing import Any

from ._persistence import load_normalizer
from .base import StainNormalizerBase
from .macenko import MacenkoNormalizer
from .reinhard import ReinhardNormalizer
from .vahadane import VahadaneNormalizer

__all__ = [
    "MacenkoNormalizer",
    "ReinhardNormalizer",
    "StainNormalizerBase",
    "VahadaneNormalizer",
    "create_normalizer",
    "load_normalizer",
]

_METHODS = {
    "macenko": MacenkoNormalizer,
    "reinhard": ReinhardNormalizer,
    "vahadane": VahadaneNormalizer,
}


def create_normalizer(method: str, **options: Any) -> StainNormalizerBase:
    """Create a normaliser with the constructor options for the chosen method."""
    try:
        normalizer_class = _METHODS[method]
    except KeyError:
        raise ValueError(f"Unknown stain normalisation method: {method!r}") from None
    return normalizer_class(**options)
