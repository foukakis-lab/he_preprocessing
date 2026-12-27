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
    """Convert an RGB image to its three LAB channels as float images.

    Args:
      I: RGB image, uint8, shape (height, width, 3).
    Returns:
      Three float32 arrays of shape (height, width): L (0 to 100), a and b
      (centered on 0, from -128 to 127).
    """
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
    """Convert three LAB channels back to one RGB image.

    The channels use the scales of `lab_split`. They are converted to 8-bit LAB
    values, clipped to 0..255 and truncated, then converted to RGB. The inputs
    are not changed, also when they share memory. Masked arrays, and separate
    `np.memmap` objects over the same bytes, are not supported.

    Args:
      I1: L channel, float array, 0 to 100.
      I2: a channel, float array of the same shape, centered on 0.
      I3: b channel, float array of the same shape, centered on 0.
    Returns:
      RGB image, uint8, shape (height, width, 3).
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
    """Compute the mean and standard deviation of each LAB channel of an image.

    All pixels are used, background included. The scales are those of `lab_split`:
    L from 0 to 100, a and b centered on 0.

    Args:
      I: RGB image, uint8, shape (height, width, 3).
    Returns:
      A tuple `(means, stds)`. Each is a tuple of three float64 arrays of shape
      (1, 1), for L, a and b.
    """
    I1, I2, I3 = lab_split(I)
    m1, sd1 = cv.meanStdDev(I1)
    m2, sd2 = cv.meanStdDev(I2)
    m3, sd3 = cv.meanStdDev(I3)
    return (m1, m2, m3), (sd1, sd2, sd3)


class ReinhardNormalizer(StainNormalizerBase):
    """Normalize RGB images by matching the mean and spread of their LAB channels.

    The reference is the mean and the standard deviation of L, a and b, on the
    scales of `lab_split` (L from 0 to 100, a and b centered on 0). Get them from
    an image with `fit`, or pass both here; then `transform` works without `fit`.
    """

    def __init__(
        self,
        luminosity: bool = True,
        dataset_means: np.ndarray | Sequence[float] | None = None,
        dataset_stds: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Set the options and any precomputed reference values.

        Args:
          luminosity: If True, the lightness of images is scaled with
            `standardize_brightness` of this package before they are used.
          dataset_means: Three reference means (L, a, b). A call of `fit` replaces
            them.
          dataset_stds: Three reference standard deviations (L, a, b). A call of
            `fit` replaces them.
        """
        super().__init__(luminosity=luminosity)
        self.target_means = dataset_means
        self.target_stds = dataset_stds

    def fit(self, reference: np.ndarray) -> Self:
        """Take the reference means and standard deviations from an RGB image.

        All pixels are used, background included, and there is no tissue check.

        Args:
          reference: RGB reference image, uint8, shape (height, width, 3). It is not
            changed.
        Returns:
          This normalizer.
        Raises:
          AssertionError: When `luminosity` is True and `reference` is not a uint8
            image.
        """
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
        """The tuple (means, standard deviations) of the reference, for L, a and b.

        These are color statistics, not stain vectors. Each one is None if it is
        not set.
        """
        return self.target_means, self.target_stds

    def transform(
        self,
        tile: np.ndarray,
        slide_means: np.ndarray | Sequence[float] | None = None,
        slide_stds: np.ndarray | Sequence[float] | None = None,
    ) -> np.ndarray:
        """Normalize the colors of an RGB tile to the reference statistics.

        Each LAB channel is shifted and scaled from the source statistics to the
        reference statistics. All pixels are used, background included, and there is
        no tissue check.

        If the statistics are computed from the tile and one of its LAB channels is
        constant after the brightness adjustment, the channel cannot be scaled. Then a
        warning is logged and `tile` itself is returned, the same object and not
        adjusted. This is the case for tiles of one color, such as plain white, and
        without `luminosity` also for tiles with only gray pixels. Nearly constant
        channels are still scaled, which can change the colors strongly; the brightness
        adjustment can make gray pixels nearly gray.

        If an error is raised during the normalization, a warning is logged and the
        input is returned, with adjusted brightness if `luminosity` is True.

        Args:
          tile: RGB image, uint8, shape (height, width, 3). It is not changed.
          slide_means: Three LAB means of the slide of the tile, on the scales of
            `get_mean_std`. They are applied to the tile after the brightness
            adjustment.
          slide_stds: Three LAB standard deviations of the slide. The two slide
            arguments are used only if both are given; otherwise both statistics are
            computed from the tile. They must not be 0: the result is then normally
            wrong, without an error.
        Returns:
          RGB image, uint8, with the shape of `tile`.
        Raises:
          RuntimeError: When the reference means or standard deviations are not set.
          AssertionError: When `luminosity` is True and `tile` is not a uint8 image.
        """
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
                # Rounding can make the deviation of a constant channel nonzero.
                if any(channel.min() == channel.max() for channel in (I1, I2, I3)):
                    logger.warning("Reinhard transform skipped: constant LAB channel")
                    return tile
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
