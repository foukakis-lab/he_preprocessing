"""Stain normalisation: Macenko, Vahadane and Reinhard estimators.

All three estimators share the
:class:`~he_preprocessing.normalization.base.StainNormalizer` protocol
(``fit(target)`` / ``transform(image)``); use :func:`create_normalizer` to
build one by name, or import the concrete classes directly.

The pre-1.0 ``normalization.stain_norm.custom_macenko`` function -- a Macenko
variant using a hardcoded reference stain matrix taken from one specific
slide, instead of fitting to a chosen target image -- has been dropped.
:class:`~he_preprocessing.normalization.macenko.MacenkoNormalizer` fitted to a
representative target image is the direct replacement; see ``MIGRATION.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from he_preprocessing._enums import StainMethod
from he_preprocessing.normalization.base import StainNormalizer, load_reference_row
from he_preprocessing.normalization.macenko import MacenkoNormalizer
from he_preprocessing.normalization.reinhard import ReinhardNormalizer
from he_preprocessing.normalization.vahadane import VahadaneNormalizer

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable

__all__ = [
    "MacenkoNormalizer",
    "ReinhardNormalizer",
    "StainNormalizer",
    "VahadaneNormalizer",
    "create_normalizer",
    "load_reference_row",
]

_NORMALIZERS: dict[StainMethod, Callable[..., StainNormalizer]] = {
    StainMethod.MACENKO: MacenkoNormalizer,
    StainMethod.VAHADANE: VahadaneNormalizer,
    StainMethod.REINHARD: ReinhardNormalizer,
}


def create_normalizer(
    method: StainMethod | str, *, standardize_luminosity: bool = True
) -> StainNormalizer:
    """Construct a stain normaliser by algorithm name.

    Args:
        method: ``"macenko"``, ``"vahadane"`` or ``"reinhard"``.
        standardize_luminosity: Passed to the normaliser's constructor.

    Returns:
        An unfitted normaliser; call ``.fit(target)`` before ``.transform(...)``.

    Raises:
        ValueError: If ``method`` is not one of the three supported algorithms.

    Example:
        >>> import numpy as np
        >>> normalizer = create_normalizer("reinhard")
        >>> normalizer.fit(np.full((4, 4, 3), 180, np.uint8))
        >>> normalizer.transform(np.full((4, 4, 3), 150, np.uint8)).shape
        (4, 4, 3)
    """
    return _NORMALIZERS[StainMethod(method)](
        standardize_luminosity=standardize_luminosity
    )
