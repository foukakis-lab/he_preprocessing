"""Shared interface for stain normalisers."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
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

    def __setstate__(self, state: dict[str, object]) -> None:
        # Fitted dill pickles written before S51 use the old option name.
        if "standardize_brightness" in state:
            state["luminosity"] = state.pop("standardize_brightness")
        vars(self).update(state)

    @staticmethod
    def _require_fitted(fitted: bool) -> None:
        if not fitted:
            raise RuntimeError("call fit() first")
