"""Shared interface of the stain normalizers."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from os import PathLike
from typing import Self

import numpy as np


class StainNormalizerBase(ABC):
    """Base class of the stain normalizers.

    A subclass takes its reference from an RGB image (`fit`) or from precomputed
    values, and applies it to tiles (`transform`).
    """

    def __init__(self, luminosity: bool = True) -> None:
        """Set the options shared by all stain normalizers.

        Args:
          luminosity: If True, the lightness of images is scaled with
            `standardize_brightness` of this package before they are used, so that
            the 95th percentile of the lightness becomes the maximum.
        """
        self.luminosity = luminosity

    @abstractmethod
    def fit(self, reference: np.ndarray) -> Self:
        """Take the reference values from an RGB image.

        Args:
          reference: RGB reference image, uint8, shape (height, width, 3).
        Returns:
          This normalizer.
        """

    @abstractmethod
    def transform(self, tile: np.ndarray) -> np.ndarray:
        """Normalize the colors of an RGB tile to the reference.

        Args:
          tile: RGB image, uint8, shape (height, width, 3).
        Returns:
          The normalized RGB image.
        """

    @property
    @abstractmethod
    def stain_vectors(
        self,
    ) -> np.ndarray | tuple[np.ndarray | Sequence[float] | None, ...] | None:
        """The reference values. Their form depends on the method."""

    def save(self, path: str | PathLike[str]) -> None:
        """Save this normalizer to an `.npz` checkpoint file.

        The file holds the method, `luminosity` and the reference values. It can be
        read with `load_normalizer`.

        Args:
          path: Target file. It must end in `.npz`. An existing file is replaced.
        Raises:
          ValueError: When the path does not end in `.npz`, a stored value has a
            wrong shape or type, or the type of normalizer is not supported.
          RuntimeError: When a reference value is still missing.
          FileNotFoundError: When the folder of `path` does not exist.
        """
        from ._persistence import save_normalizer

        save_normalizer(self, path)

    @staticmethod
    def _require_fitted(fitted: bool) -> None:
        if not fitted:
            raise RuntimeError("call fit() first")
