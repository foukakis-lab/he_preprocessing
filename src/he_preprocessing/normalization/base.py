"""Shared interface for stain normalisers."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from os import PathLike
from typing import Self

import numpy as np


class StainNormalizerBase(ABC):
    """Fit on an RGB reference or supply precomputed reference values."""

    def __init__(self, luminosity: bool = True) -> None:
        self.luminosity = luminosity

    @abstractmethod
    def fit(self, reference: np.ndarray) -> Self:
        """Fit to a reference RGB image and return this normaliser."""

    @abstractmethod
    def transform(self, tile: np.ndarray) -> np.ndarray:
        """Normalise an RGB tile using the fitted reference."""

    @property
    @abstractmethod
    def stain_vectors(
        self,
    ) -> np.ndarray | tuple[np.ndarray | Sequence[float] | None, ...] | None:
        """Return the method-specific reference values."""

    def save(self, path: str | PathLike[str]) -> None:
        """Save this fitted normaliser to a versioned .npz checkpoint."""
        from ._persistence import save_normalizer

        save_normalizer(self, path)

    @staticmethod
    def _require_fitted(fitted: bool) -> None:
        if not fitted:
            raise RuntimeError("call fit() first")
