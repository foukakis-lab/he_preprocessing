"""Stain normalization based on the method of M. Macenko et al.

A method for normalizing histology slides for quantitative analysis.
2009 IEEE International Symposium on Biomedical Imaging, pp. 1107–1110.
"""

import logging
from typing import Self, cast

import numpy as np

from . import utils as ut
from .base import StainNormalizerBase

logger = logging.getLogger(__name__)


def get_stain_matrix(
    I: np.ndarray,  # noqa: E741
    beta: float = 0.15,
    alpha: float = 1,
) -> np.ndarray:
    """Estimate the two stain vectors of an RGB image with the Macenko method.

    The image is used as given: its brightness is not adjusted here. The result
    is a 2×3 matrix in optical density, one stain per row and one column per
    color channel (R, G, B). Each row has length 1. The row with the larger red
    value is first; for H&E images this is normally hematoxylin, then eosin.

    The values can be negative. For an image with only one color, the
    two rows are equal, apart from rounding, and do not describe real stains.

    Args:
      I: RGB image, uint8, shape (height, width, 3).
      beta: Optical density threshold. A pixel is used only if at least one of
        its channels is above it. Optical density is `-ln(intensity / 255)`,
        with intensity 0 read as 1.
      alpha: Percentile, from 0 to 100, of the pixel angles in the plane of the
        two main directions. The stain vectors are taken at the percentiles
        `alpha` and `100 - alpha`.
    Returns:
      Stain matrix, float array of shape (2, 3).
    Raises:
      ValueError: When less than 1% of the pixels are tissue (see
        `has_enough_tissue`), or fewer than two pixels are above `beta`.
    """
    if not ut.has_enough_tissue(I):
        raise ValueError("Macenko stain estimation requires at least 1% tissue")
    return _estimate_stain_matrix(I, beta=beta, alpha=alpha)


def _estimate_stain_matrix(
    image: np.ndarray, beta: float = 0.15, alpha: float = 1
) -> np.ndarray:
    OD = ut.RGB_to_OD(image).reshape((-1, 3))
    OD = OD[(OD > beta).any(axis=1), :]

    if len(OD) < 2:
        raise ValueError("Macenko stain estimation needs at least two OD samples")

    # Eigenvectors of cov in OD space (orthogonal as cov symmetric)
    _, V = np.linalg.eigh(np.cov(OD, rowvar=False))

    # The two principal eigenvectors
    V = V[:, [2, 1]]

    # Make sure vectors are pointing the right way
    if V[0, 0] < 0:
        V[:, 0] *= -1
    if V[0, 1] < 0:
        V[:, 1] *= -1

    # Project on this basis.
    That = np.dot(OD, V)

    # Angular coordinates in the principal plane
    phi = np.arctan2(That[:, 1], That[:, 0])
    minPhi = np.percentile(phi, alpha)
    maxPhi = np.percentile(phi, 100 - alpha)
    v1 = np.dot(V, np.array([np.cos(minPhi), np.sin(minPhi)]))
    v2 = np.dot(V, np.array([np.cos(maxPhi), np.sin(maxPhi)]))
    if v1[0] > v2[0]:
        HE = np.array([v1, v2])
    else:
        HE = np.array([v2, v1])
    return ut.normalize_rows(HE)


class MacenkoNormalizer(StainNormalizerBase):
    """Normalize RGB images with Macenko stain vectors.

    The reference has two parts: a 2×3 stain matrix (one stain per row,
    hematoxylin first) and the strength of each stain, taken as the 99th
    percentile of its concentrations. Get both from an image with `fit`, or pass
    both here; then `transform` works without `fit`.
    """

    def __init__(
        self,
        luminosity: bool = True,
        dataset_maxC_reference: np.ndarray | None = None,
        dataset_stain_matrix_reference: np.ndarray | None = None,
    ) -> None:
        """Set the options and any precomputed reference values.

        Args:
          luminosity: If True, the lightness of images is scaled with
            `standardize_brightness` of this package before they are used.
          dataset_maxC_reference: Precomputed 99th percentile concentration of the
            two stains, shape (1, 2). If given, `transform` always uses it, also
            after `fit`.
          dataset_stain_matrix_reference: Precomputed 2×3 stain matrix in optical
            density, rows in the same order as `dataset_maxC_reference`. `fit` keeps
            it and does not estimate a new one, also after saving and loading.
        Raises:
          Exception: When only one of the two reference arguments is given.
        """
        super().__init__(luminosity=luminosity)
        self.stain_matrix_target = dataset_stain_matrix_reference
        self.target_concentrations: np.ndarray | None = None
        self.dataset_maxC_reference = dataset_maxC_reference

        if (dataset_maxC_reference is None) != (dataset_stain_matrix_reference is None):
            raise Exception(
                "If dataset_maxC_reference is None, then slide_stain_matrix_reference "
                "and dataset_stain_matrix_reference should be None, vice versa and etc."
            )

    def fit(self, reference: np.ndarray) -> Self:
        """Take the reference from an RGB image.

        The stain matrix is estimated from `reference` on every call, and replaces the
        one from an earlier `fit`. Only a matrix given to the constructor is kept.
        The stain concentrations of all pixels of `reference` are computed and stored
        in `target_concentrations` on every call.

        Tissue is checked after the brightness adjustment, so with `luminosity` a
        dark image of one color can fail.

        Args:
          reference: RGB reference image, uint8, shape (height, width, 3). It is not
            changed.
        Returns:
          This normalizer.
        Raises:
          ValueError: When less than 1% of the reference is tissue, the stain matrix
            cannot be estimated, or the matrix given to the constructor does not
            have shape (2, 3).
          AssertionError: When `luminosity` is True and `reference` is not a uint8
            image.
        """
        target = reference
        if self.luminosity:
            target, _ = ut.standardize_brightness(target)
        if not ut.has_enough_tissue(target):
            raise ValueError("Macenko fit requires at least 1% tissue in the reference")
        stain_matrix = self.stain_matrix_target
        if stain_matrix is None or self.dataset_maxC_reference is None:
            stain_matrix = _estimate_stain_matrix(target)
        self.target_concentrations = ut.get_concentrations(target, stain_matrix)
        self.stain_matrix_target = stain_matrix
        return self

    @property
    def stain_vectors(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The tuple (stain strengths, stain matrix) of the reference.

        After `fit`, the strengths are the 99th percentiles of the concentrations of
        the fit image, shape (1, 2), even if `dataset_maxC_reference` was given (and
        `transform` then uses that one). Before `fit` they are
        `dataset_maxC_reference`. The matrix has shape (2, 3). Parts that are not
        set are None.
        """
        saturation = self.dataset_maxC_reference
        if self.target_concentrations is not None:
            saturation = self.get_99_percentile_saturation_vector()
        return saturation, self.stain_matrix_target

    def get_99_percentile_saturation_vector(self) -> np.ndarray:
        """Return the 99th percentile concentration of each stain in the fit image.

        It needs the concentrations stored by `fit`, which `load_normalizer` also
        restores. Without them, also when only constructor values are set, it fails
        with a NumPy error.

        Returns:
          Float array of shape (1, 2), in the row order of the stain matrix.
        """
        concentrations = cast(np.ndarray, self.target_concentrations)
        return np.percentile(concentrations, 99, axis=0).reshape((1, 2))

    def get_he_vector(self) -> np.ndarray | None:
        """Return the stain matrix of the reference.

        Returns:
          The 2×3 stain matrix in optical density (not a copy), or None if it is not
          set yet.
        """
        return self.stain_matrix_target

    def target_stains(self) -> np.ndarray:
        """Return the RGB color of each reference stain.

        The color is the one of a concentration of 1. The stain matrix must be set.

        Returns:
          Array of shape (2, 3), uint8: one RGB color per stain.
        """
        return ut.OD_to_RGB(cast(np.ndarray, self.stain_matrix_target))

    def transform(
        self,
        tile: np.ndarray,
        slide_stain_matrix_reference: np.ndarray | None = None,
    ) -> np.ndarray:
        """Normalize the colors of an RGB tile to the reference.

        The stain concentrations of the tile are scaled so that their 99th
        percentiles match the reference, and are then colored with the reference
        stain matrix.

        `tile` itself is returned, the same object and not adjusted, with a logged
        warning, in two cases: less than 1% of the tile is tissue (checked after the
        brightness adjustment), or the 99th percentile concentration of a stain is 0
        in the tile, as in tiles of one color, so that it cannot be scaled. If
        a later step raises an error (for example a wrong matrix shape), a warning is
        logged and the input is returned, with adjusted brightness if `luminosity` is
        True.

        Values are not clipped to 0..255 before the cast to uint8. A reference matrix
        with negative values can give values above 255, which normally wrap around to
        other colors.

        Args:
          tile: RGB image, uint8, shape (height, width, 3). It is not changed.
          slide_stain_matrix_reference: 2×3 stain matrix of the slide of the tile,
            rows in the order of the reference matrix. If None, it is estimated from
            the tile.
        Returns:
          RGB image, uint8, with the shape of `tile`.
        Raises:
          RuntimeError: When there is no reference: neither `fit` was called nor
            both reference arguments were given to the constructor.
          AssertionError: When `luminosity` is True and `tile` is not a uint8 image.
        """
        self._require_fitted(
            self.dataset_maxC_reference is not None
            or self.target_concentrations is not None
        )
        image = tile
        if self.luminosity:
            image, _ = ut.standardize_brightness(image)
        if not ut.has_enough_tissue(image):
            logger.warning("Macenko transform skipped: less than 1% tissue")
            return tile
        fallback = np.copy(image)
        try:
            if slide_stain_matrix_reference is not None:
                stain_matrix_source = slide_stain_matrix_reference
            else:
                stain_matrix_source = _estimate_stain_matrix(image)
            source_concentrations = ut.get_concentrations(image, stain_matrix_source)
            maxC_source = np.percentile(source_concentrations, 99, axis=0).reshape(
                (1, 2)
            )
            if np.any(maxC_source == 0):
                logger.warning(
                    "Macenko transform skipped: 99th percentile of a stain is 0"
                )
                return tile
            if self.dataset_maxC_reference is not None:
                maxC_target = self.dataset_maxC_reference
            else:
                concentrations = cast(np.ndarray, self.target_concentrations)
                maxC_target = np.percentile(concentrations, 99, axis=0).reshape((1, 2))
            source_concentrations *= maxC_target / maxC_source
            stain_matrix_target = cast(np.ndarray, self.stain_matrix_target)
            return (
                255
                * np.exp(
                    -1
                    * np.dot(source_concentrations, stain_matrix_target).reshape(
                        image.shape
                    )
                )
            ).astype(np.uint8)
        except Exception as e:
            logger.warning("Error: %s. Returning input image.", e)
            return fallback.astype(np.uint8)

    def hematoxylin(self, I: np.ndarray) -> np.ndarray:  # noqa: E741
        """Return an image of the hematoxylin stain of an RGB tile.

        The stain matrix is estimated from the tile itself; the reference of the
        normalizer is not used and `fit` is not needed. Each value is
        `exp(-concentration)` of the first stain: 1 means no hematoxylin, and lower
        values mean more. For a tile with only one tissue color, the result is not
        meaningful.

        Args:
          I: RGB image, uint8, shape (height, width, 3). It is not changed.
        Returns:
          Float64 array of shape (height, width) with values from 0 to 1. It is all
          ones if less than 1% of the tile is tissue.
        Raises:
          ValueError: When the stain matrix cannot be estimated.
          AssertionError: When `luminosity` is True and `I` is not a uint8 image.
        """
        image = I
        if self.luminosity:
            image, _ = ut.standardize_brightness(image)
        h, w, _ = image.shape
        if not ut.has_enough_tissue(image):
            logger.warning("Macenko hematoxylin skipped: less than 1% tissue")
            return np.ones((h, w))
        stain_matrix_source = _estimate_stain_matrix(image)
        source_concentrations = ut.get_concentrations(image, stain_matrix_source)
        H = source_concentrations[:, 0].reshape(h, w)
        H = np.exp(-1 * H)
        return H
