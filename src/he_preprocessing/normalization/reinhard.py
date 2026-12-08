"""Stain normalization using the color transfer method of E. Reinhard et al.

Color transfer between images. IEEE Computer Graphics and Applications,
vol. 21, no. 5, pp. 34–41, Sep. 2001.
"""

import logging
from collections.abc import Sequence
from typing import Self, cast

import cv2 as cv
import numpy as np
from numpy.lib.array_utils import byte_bounds

from . import utils as ut
from .base import StainNormalizerBase

logger = logging.getLogger(__name__)


def lab_split(I: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # noqa: E741
    """Convert a uint8 RGB image to three floating-point LAB channels."""
    lab = cv.cvtColor(I, cv.COLOR_RGB2LAB).astype(np.float32)
    I1, I2, I3 = cast(tuple[np.ndarray, np.ndarray, np.ndarray], cv.split(lab))
    I1 /= 2.55
    I2 -= 128.0
    I3 -= 128.0
    return I1, I2, I3


def _copy_shared_channels(*channels: np.ndarray) -> tuple[np.ndarray, ...]:
    """Recreate overlapping views in a scratch buffer."""
    if any(channel.dtype.hasobject for channel in channels):
        # OpenCV rejects object channels. Avoid creating raw-buffer object views.
        return tuple(channel.copy() for channel in channels)
    bounds = [byte_bounds(channel) for channel in channels]
    start = min(low for low, _ in bounds)
    stop = max(high for _, high in bounds)
    storage = np.empty(stop - start, dtype=np.uint8)
    views = []
    for channel in channels:
        view = np.ndarray(
            channel.shape,
            dtype=channel.dtype,
            buffer=storage,
            offset=channel.ctypes.data - start,
            strides=channel.strides,
        )
        np.copyto(view, channel)
        views.append(view)
    return tuple(views)


def merge_back(I1: np.ndarray, I2: np.ndarray, I3: np.ndarray) -> np.ndarray:
    """Rescale three LAB channels and convert them to uint8 RGB.

    Supported inputs are ordinary ``numpy.ndarray`` channels, including
    identical or overlapping views (sliced, reversed, transposed, broadcast).
    The result equals the legacy in-place ``*= 2.55``, ``+= 128`` pixels, except
    for channels whose rows overlap within themselves (e.g. a writeable
    ``sliding_window_view``), which use their logical values. Inputs are left
    unchanged. Masked arrays and separate ``np.memmap`` objects over shared
    bytes are not supported.
    """
    overlap_12 = np.may_share_memory(I1, I2)
    overlap_13 = np.may_share_memory(I1, I3)
    overlap_23 = np.may_share_memory(I2, I3)
    if not (overlap_12 or overlap_13 or overlap_23):
        I1, I2, I3 = I1.copy(), I2.copy(), I3.copy()
    elif sum((overlap_12, overlap_13, overlap_23)) > 1:
        I1, I2, I3 = _copy_shared_channels(I1, I2, I3)
    elif overlap_12:
        I1, I2 = _copy_shared_channels(I1, I2)
        I3 = I3.copy()
    elif overlap_13:
        I1, I3 = _copy_shared_channels(I1, I3)
        I2 = I2.copy()
    else:
        I2, I3 = _copy_shared_channels(I2, I3)
        I1 = I1.copy()
    I1 *= 2.55
    I2 += 128.0
    I3 += 128.0
    lab = np.clip(
        cv.merge(
            (
                np.ascontiguousarray(I1),
                np.ascontiguousarray(I2),
                np.ascontiguousarray(I3),
            )
        ),
        0,
        255,
    ).astype(np.uint8)
    return cv.cvtColor(lab, cv.COLOR_LAB2RGB)


def get_mean_std(
    I: np.ndarray,  # noqa: E741
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Return the mean and standard deviation of each LAB channel as arrays."""
    I1, I2, I3 = lab_split(I)
    m1, sd1 = cv.meanStdDev(I1)
    m2, sd2 = cv.meanStdDev(I2)
    m3, sd3 = cv.meanStdDev(I3)
    return (m1, m2, m3), (sd1, sd2, sd3)


class ReinhardNormalizer(StainNormalizerBase):
    """Normalize RGB images using fitted or supplied LAB statistics."""

    def __init__(
        self,
        luminosity: bool = True,
        dataset_means: np.ndarray | Sequence[float] | None = None,
        dataset_stds: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        super().__init__(luminosity=luminosity)
        self.target_means = dataset_means
        self.target_stds = dataset_stds

    def fit(self, reference: np.ndarray) -> Self:
        target = reference
        if self.luminosity:
            target, _ = ut.standardize_brightness(target)
        means, stds = get_mean_std(target)
        self.target_means = np.array(means).reshape(-1)
        self.target_stds = np.array(stds).reshape(-1)
        return self

    @property
    def stain_vectors(
        self,
    ) -> tuple[
        np.ndarray | Sequence[float] | None, np.ndarray | Sequence[float] | None
    ]:
        return self.target_means, self.target_stds

    def transform(
        self,
        tile: np.ndarray,
        slide_means: np.ndarray | Sequence[float] | None = None,
        slide_stds: np.ndarray | Sequence[float] | None = None,
    ) -> np.ndarray:
        self._require_fitted(
            self.target_means is not None and self.target_stds is not None
        )
        image = tile
        if self.luminosity:
            image, _ = ut.standardize_brightness(image)
        fallback = np.copy(image)
        try:
            I1, I2, I3 = lab_split(image)
            means: np.ndarray | Sequence[float | np.ndarray]
            stds: np.ndarray | Sequence[float | np.ndarray]
            if slide_means is not None and slide_stds is not None:
                means, stds = slide_means, slide_stds
            else:
                means, stds = get_mean_std(image)
            target_means = cast(np.ndarray | Sequence[float], self.target_means)
            target_stds = cast(np.ndarray | Sequence[float], self.target_stds)
            norm1 = (I1 - means[0]) * (target_stds[0] / stds[0]) + target_means[0]
            norm2 = (I2 - means[1]) * (target_stds[1] / stds[1]) + target_means[1]
            norm3 = (I3 - means[2]) * (target_stds[2] / stds[2]) + target_means[2]
            return merge_back(norm1, norm2, norm3)
        except Exception as e:
            logger.warning("Error: %s. Returning input image.", e)
            return fallback.astype(np.uint8)


# Preserve the class lookup used by fitted dill pickles until S52.
Normalizer = ReinhardNormalizer
