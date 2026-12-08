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
    """Estimate a 2×3 stain matrix from the optical densities of an RGB image."""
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
    """Normalize RGB images using a fitted or supplied Macenko stain matrix."""

    def __init__(
        self,
        luminosity: bool = True,
        dataset_maxC_reference: np.ndarray | None = None,
        dataset_stain_matrix_reference: np.ndarray | None = None,
    ) -> None:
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
        target = reference
        if self.luminosity:
            target, _ = ut.standardize_brightness(target)
        if not ut.has_enough_tissue(target):
            raise ValueError("Macenko fit requires at least 1% tissue in the reference")
        stain_matrix = self.stain_matrix_target
        if stain_matrix is None:
            stain_matrix = _estimate_stain_matrix(target)
        self.target_concentrations = ut.get_concentrations(target, stain_matrix)
        self.stain_matrix_target = stain_matrix
        return self

    @property
    def stain_vectors(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return the reference saturation and stain matrix.

        After a fit, report saturation measured on the fit image. Transform
        still uses dataset saturation when supplied to the constructor.
        """
        saturation = self.dataset_maxC_reference
        if self.target_concentrations is not None:
            saturation = self.get_99_percentile_saturation_vector()
        return saturation, self.stain_matrix_target

    def get_99_percentile_saturation_vector(self) -> np.ndarray:
        concentrations = cast(np.ndarray, self.target_concentrations)
        return np.percentile(concentrations, 99, axis=0).reshape((1, 2))

    def get_he_vector(self) -> np.ndarray | None:
        return self.stain_matrix_target

    def target_stains(self) -> np.ndarray:
        return ut.OD_to_RGB(cast(np.ndarray, self.stain_matrix_target))

    def transform(
        self,
        tile: np.ndarray,
        slide_stain_matrix_reference: np.ndarray | None = None,
    ) -> np.ndarray:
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
            if self.dataset_maxC_reference is not None:
                maxC_target = self.dataset_maxC_reference
            else:
                concentrations = cast(np.ndarray, self.target_concentrations)
                maxC_target = np.percentile(concentrations, 99, axis=0).reshape((1, 2))
            source_concentrations *= maxC_target / maxC_source
            return (
                255
                * np.exp(
                    -1
                    * np.dot(source_concentrations, self.stain_matrix_target).reshape(
                        image.shape
                    )
                )
            ).astype(np.uint8)
        except Exception as e:
            logger.warning("Error: %s. Returning input image.", e)
            return fallback.astype(np.uint8)

    def hematoxylin(self, I: np.ndarray) -> np.ndarray:  # noqa: E741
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


# Preserve the class lookup used by fitted dill pickles until S52.
Normalizer = MacenkoNormalizer
