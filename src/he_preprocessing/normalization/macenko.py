"""Macenko stain normalisation.

Reference:
    M. Macenko et al., "A method for normalizing histology slides for
    quantitative analysis", ISBI 2009. https://doi.org/10.1109/ISBI.2009.5193250

Ports ``stainNorm_Macenko.py``. The stain-vector estimation
(:func:`estimate_stain_matrix`) is unchanged; :class:`MacenkoNormalizer` no
longer silently swallows estimation failures (see its docstring).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing._logging import get_logger
from he_preprocessing.exceptions import StainEstimationError
from he_preprocessing.normalization.od import (
    normalize_rows,
    od_to_rgb,
    rgb_to_od,
    standardize_brightness,
    unmix_concentrations,
)
from he_preprocessing.validation import require_rgb_uint8

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import RGBImage, StainMatrix

_LOG = get_logger(__name__)

__all__ = ["MacenkoNormalizer", "estimate_stain_matrix"]


def estimate_stain_matrix(
    image: RGBImage, beta: float = 0.15, alpha: float = 1.0
) -> StainMatrix:
    """Estimate the haematoxylin/eosin stain matrix by SVD of the OD point cloud.

    Projects optical densities onto the plane of their two largest
    eigenvectors, takes the ``alpha`` and ``100 - alpha`` percentile angular
    extremes as the two stain directions, and orders them haematoxylin-first
    by convention (whichever has the larger red-channel OD component).

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        beta: Minimum optical density for a pixel to be included in the fit;
            excludes near-transparent (background) pixels.
        alpha: Percentile (and its complement) used to pick the extreme stain
            directions. Higher values are more robust to outlier pixels but
            use less of the data.

    Returns:
        A ``(2, 3)`` row-normalised stain matrix; row 0 haematoxylin, row 1 eosin.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
        StainEstimationError: If fewer than 2 pixels pass the ``beta`` threshold,
            which makes the eigendecomposition of the OD covariance ill-posed.
    """
    require_rgb_uint8(image)
    optical_density = rgb_to_od(image).reshape(-1, 3)
    tissue = optical_density[(optical_density > beta).any(axis=1)]
    if tissue.shape[0] < 2:  # noqa: PLR2004
        msg = (
            f"Only {tissue.shape[0]} pixel(s) have optical density above beta="
            f"{beta}; cannot estimate a stain matrix. The image likely has "
            "little to no tissue."
        )
        raise StainEstimationError(msg)

    _, eigenvectors = np.linalg.eigh(np.cov(tissue, rowvar=False))
    principal = eigenvectors[:, [2, 1]]  # two largest-eigenvalue components
    if principal[0, 0] < 0:
        principal[:, 0] *= -1
    if principal[0, 1] < 0:
        principal[:, 1] *= -1

    projected = tissue @ principal
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    min_angle = np.percentile(angles, alpha)
    max_angle = np.percentile(angles, 100 - alpha)

    extreme_1 = principal @ np.array([np.cos(min_angle), np.sin(min_angle)])
    extreme_2 = principal @ np.array([np.cos(max_angle), np.sin(max_angle)])
    stains = (
        np.array([extreme_1, extreme_2])
        if extreme_1[0] > extreme_2[0]
        else np.array([extreme_2, extreme_1])
    )
    return normalize_rows(stains)


class MacenkoNormalizer:
    """Stain normaliser using Macenko et al.'s SVD stain-vector estimate.

    Implements :class:`he_preprocessing.normalization.base.StainNormalizer`.

    Attributes:
        standardize_luminosity: Whether :meth:`fit` and :meth:`transform`
            first standardise brightness with
            :func:`~he_preprocessing.normalization.od.standardize_brightness`.
        stain_matrix: The fitted ``(2, 3)`` reference stain matrix, set by
            :meth:`fit` (or passed in directly).
        max_concentration: The fitted ``(1, 2)`` 99th-percentile reference
            concentration, set by :meth:`fit`.
    """

    def __init__(
        self,
        *,
        standardize_luminosity: bool = True,
        stain_matrix: StainMatrix | None = None,
        max_concentration: np.ndarray | None = None,
    ) -> None:
        """Construct a normaliser, optionally with a pre-computed reference.

        Args:
            standardize_luminosity: See the attribute of the same name.
            stain_matrix: A pre-computed ``(2, 3)`` reference stain matrix
                (e.g. loaded from a dataset-level reference table via
                :func:`he_preprocessing.normalization.base.load_reference_row`).
                If given, :meth:`fit` will not re-estimate it.
            max_concentration: A pre-computed ``(1, 2)`` reference
                concentration, paired with ``stain_matrix``.
        """
        self.standardize_luminosity = standardize_luminosity
        self.stain_matrix = stain_matrix
        self.max_concentration = max_concentration

    def fit(self, target: RGBImage) -> None:
        """Estimate the reference stain matrix and concentration from a target image.

        If ``stain_matrix`` was already provided at construction, only the
        reference concentration is (re-)estimated from ``target``.

        Args:
            target: An ``(H, W, 3)`` ``uint8`` RGB image with representative staining.

        Raises:
            ImageFormatError: If ``target`` is not ``(H, W, 3)`` ``uint8``.
            StainEstimationError: If stain estimation fails on ``target``.
        """
        require_rgb_uint8(target)
        if self.standardize_luminosity:
            target, _ = standardize_brightness(target)
        if self.stain_matrix is None:
            self.stain_matrix = estimate_stain_matrix(target)
        concentrations = unmix_concentrations(target, self.stain_matrix)
        self.max_concentration = np.percentile(concentrations, 99, axis=0).reshape(1, 2)

    def transform(
        self, image: RGBImage, *, stain_matrix_source: StainMatrix | None = None
    ) -> RGBImage:
        """Re-render an image in the fitted reference stain profile.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image to normalise.
            stain_matrix_source: A pre-computed stain matrix for ``image``
                itself (e.g. a slide-level reference), used instead of
                re-estimating it from ``image``.

        Returns:
            An ``(H, W, 3)`` ``uint8`` normalised RGB image.

        Raises:
            ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
            RuntimeError: If :meth:`fit` has not been called (and no reference
                was provided at construction).
            StainEstimationError: If stain estimation fails on ``image``
                (and ``stain_matrix_source`` was not given).
        """
        require_rgb_uint8(image)
        if self.stain_matrix is None or self.max_concentration is None:
            msg = "MacenkoNormalizer.transform() called before fit()"
            raise RuntimeError(msg)

        if self.standardize_luminosity:
            image, _ = standardize_brightness(image)

        source_matrix = (
            stain_matrix_source
            if stain_matrix_source is not None
            else estimate_stain_matrix(image)
        )
        source_concentrations = unmix_concentrations(image, source_matrix)
        source_max = np.percentile(source_concentrations, 99, axis=0).reshape(1, 2)
        # Avoid amplifying near-background pixels when a channel's 99th
        # percentile concentration is (numerically) zero.
        safe_source_max = np.where(source_max == 0, 1.0, source_max)
        rescaled = source_concentrations * (self.max_concentration / safe_source_max)

        optical_density = (rescaled @ self.stain_matrix).reshape(image.shape)
        return od_to_rgb(optical_density)
