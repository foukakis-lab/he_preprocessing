"""Reinhard stain normalisation by LAB-space mean/standard-deviation matching.

Reference:
    E. Reinhard et al., "Color transfer between images", IEEE Computer
    Graphics and Applications 21(5), 2001. https://doi.org/10.1109/38.946629

Ports ``stainNorm_Reinhard.py``. This is the simplest of the three estimators
-- it does not decompose stains at all, just matches per-channel LAB
statistics -- so it has no ``spams`` dependency and no rank-deficiency failure
mode; its only edge case is a division by a zero source standard deviation
(a perfectly flat-colour tile), handled explicitly below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing.normalization.od import standardize_brightness
from he_preprocessing.validation import require_rgb_uint8

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import RGBImage

__all__ = ["ReinhardNormalizer", "lab_mean_std"]


def lab_mean_std(image: RGBImage) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation of an image in CIE-LAB.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        A ``(means, stds)`` pair, each a length-3 ``float64`` array over
        ``(L, a, b)``, with ``L`` rescaled to ``[0, 100]``.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
    """
    import cv2 as cv

    require_rgb_uint8(image)
    lab = cv.cvtColor(image, cv.COLOR_RGB2LAB).astype(np.float64)
    lab[:, :, 0] /= 2.55  # OpenCV's 8-bit LAB packs L into [0, 255]; unpack to [0, 100]
    means = lab.reshape(-1, 3).mean(axis=0)
    stds = lab.reshape(-1, 3).std(axis=0)
    return means, stds


class ReinhardNormalizer:
    """Stain normaliser matching per-channel LAB mean and standard deviation.

    Implements :class:`he_preprocessing.normalization.base.StainNormalizer`.

    Attributes:
        standardize_luminosity: Whether :meth:`fit` and :meth:`transform`
            first standardise brightness.
        target_means: The fitted length-3 reference LAB means.
        target_stds: The fitted length-3 reference LAB standard deviations.
    """

    def __init__(
        self,
        *,
        standardize_luminosity: bool = True,
        target_means: np.ndarray | None = None,
        target_stds: np.ndarray | None = None,
    ) -> None:
        """Construct a normaliser, optionally with pre-computed reference statistics.

        Args:
            standardize_luminosity: See the attribute of the same name.
            target_means: Pre-computed reference LAB means, paired with ``target_stds``.
            target_stds: Pre-computed reference LAB standard deviations.
        """
        self.standardize_luminosity = standardize_luminosity
        self.target_means = target_means
        self.target_stds = target_stds

    def fit(self, target: RGBImage) -> None:
        """Estimate reference LAB statistics from a target image.

        Args:
            target: An ``(H, W, 3)`` ``uint8`` RGB image with representative staining.

        Raises:
            ImageFormatError: If ``target`` is not ``(H, W, 3)`` ``uint8``.
        """
        require_rgb_uint8(target)
        if self.standardize_luminosity:
            target, _ = standardize_brightness(target)
        self.target_means, self.target_stds = lab_mean_std(target)

    def transform(
        self,
        image: RGBImage,
        *,
        source_means: np.ndarray | None = None,
        source_stds: np.ndarray | None = None,
    ) -> RGBImage:
        """Re-render an image to match the fitted reference LAB statistics.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image to normalise.
            source_means: Pre-computed LAB means for ``image`` itself (e.g. a
                slide-level reference), used instead of computing them from
                ``image``.
            source_stds: Pre-computed LAB standard deviations for ``image``.

        Returns:
            An ``(H, W, 3)`` ``uint8`` normalised RGB image.

        Raises:
            ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
            RuntimeError: If :meth:`fit` has not been called.
        """
        import cv2 as cv

        require_rgb_uint8(image)
        if self.target_means is None or self.target_stds is None:
            msg = "ReinhardNormalizer.transform() called before fit()"
            raise RuntimeError(msg)

        if self.standardize_luminosity:
            image, _ = standardize_brightness(image)

        if source_means is None or source_stds is None:
            source_means, source_stds = lab_mean_std(image)

        # A zero source std (a flat-colour tile) makes the ratio undefined;
        # such a channel carries no variation to rescale, so pass it through
        # by using a scale of 1 rather than dividing by zero.
        safe_source_stds = np.where(source_stds == 0, 1.0, source_stds)
        scale = self.target_stds / safe_source_stds

        lab = cv.cvtColor(image, cv.COLOR_RGB2LAB).astype(np.float64)
        lab[:, :, 0] /= 2.55
        for channel in range(3):
            lab[:, :, channel] = (lab[:, :, channel] - source_means[channel]) * scale[
                channel
            ] + self.target_means[channel]
        lab[:, :, 0] *= 2.55
        # OpenCV's 8-bit LAB packs a*/b* into [0, 255] (not the textbook
        # [-128, 127]); only L was rescaled to [0, 100] above by lab_mean_std,
        # so every channel is clipped to the same [0, 255] it natively occupies.
        lab = np.clip(np.rint(lab), 0, 255).astype(np.uint8)
        # cv2 ships no type stubs, so mypy cannot see that cvtColor preserves
        # the uint8 dtype of `lab` (just clipped above) through this call.
        return cv.cvtColor(lab, cv.COLOR_LAB2RGB)  # type: ignore[return-value]
