"""Mask coverage statistics: what fraction of an image a mask covers.

Ports ``mask_percent``/``tissue_percent_otsu``/``bw_histogram``/``otsu_threshold``
from ``filter.filter`` and ``utils.image``. Where the pre-1.0 code had two
independently maintained Otsu-threshold implementations (a hand-rolled
histogram walk in ``filter.otsu_threshold``, and ``skimage.filters.threshold_otsu``
used elsewhere), this module keeps only the scikit-image implementation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import BoolMask, GrayImage

__all__ = ["grayscale_histogram", "mask_percent", "tissue_percent"]


def mask_percent(mask: np.ndarray) -> float:
    """Percentage of an array that is zero ("masked out").

    Args:
        mask: An array of any numeric or boolean dtype. An RGB array is
            treated as masked at a pixel only where *all three* channels are
            zero (matching the pre-1.0 behaviour of summing channels first).

    Returns:
        The percentage, in ``[0.0, 100.0]``, of positions equal to zero.

    Example:
        >>> import numpy as np
        >>> mask_percent(np.array([0, 0, 1, 1]))
        50.0
    """
    if mask.ndim == 3 and mask.shape[2] == 3:  # noqa: PLR2004
        channel_sum = mask[:, :, 0].astype(np.int64) + mask[:, :, 1] + mask[:, :, 2]
        return (
            100.0
            - float(np.count_nonzero(channel_sum)) / float(channel_sum.size) * 100.0
        )
    return 100.0 - float(np.count_nonzero(mask)) / float(mask.size) * 100.0


def grayscale_histogram(image: GrayImage, max_value: float | None = None) -> np.ndarray:
    """256-bin histogram of an image's grayscale intensities.

    Args:
        image: A grayscale or RGB image. RGB input is first converted with
            :func:`he_preprocessing.color.convert.rgb_to_gray`.
        max_value: The intensity that bin 255 represents. ``None`` infers it:
            ``255`` if the image's maximum exceeds ``1``, else ``1``.

    Returns:
        A length-256 ``float64`` histogram.
    """
    if image.ndim == 3:  # noqa: PLR2004
        from he_preprocessing.color.convert import rgb_to_gray

        image = rgb_to_gray(image)
    if max_value is None:
        max_value = 255.0 if np.amax(image) > 1 else 1.0
    histogram, _ = np.histogram(image, bins=256, range=(0, max_value))
    return histogram.astype(np.float64)


def tissue_percent(mask: BoolMask) -> float:
    """Fraction of a boolean tissue mask that is ``True``.

    A thin, explicitly named wrapper over :func:`numpy.ndarray.mean` for a
    boolean mask, kept as the single place tissue coverage is computed so
    every caller (tile acceptance, QC reporting) agrees on the definition.

    Args:
        mask: A boolean tissue mask, as returned by
            :mod:`he_preprocessing.tissue.detect`.

    Returns:
        The tissue fraction, in ``[0.0, 1.0]``.
    """
    return float(mask.mean())
