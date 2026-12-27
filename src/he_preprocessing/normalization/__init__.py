"""Stain normalization for RGB histology images.

A normalizer changes the colors of a tile so that they look like a reference.
Create one with `create_normalizer` or a class of this package, give it a
reference with `fit` (or with precomputed values), then call `transform`.
"""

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
    """Create a stain normalizer for the chosen method.

    Args:
      method: `"macenko"`, `"reinhard"` or `"vahadane"` (lower case).
      **options: Keyword arguments of the class for that method.
        All accept `luminosity`. `MacenkoNormalizer` also accepts
        `dataset_maxC_reference` and `dataset_stain_matrix_reference`,
        `ReinhardNormalizer` accepts `dataset_means` and `dataset_stds`, and
        `VahadaneNormalizer` accepts `dataset_stain_matrix_reference`.
    Returns:
      A new normalizer object of the class for `method`.
    Raises:
      ValueError: When `method` is unknown.
      TypeError: When an option is not accepted by the chosen class.
      Exception: When `"macenko"` gets only one of its two reference options.
    """
    try:
        normalizer_class = _METHODS[method]
    except KeyError:
        raise ValueError(f"Unknown stain normalisation method: {method!r}") from None
    return normalizer_class(**options)
