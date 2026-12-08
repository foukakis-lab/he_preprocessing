"""Stain normalization based on the method of A. Vahadane et al.

Structure-Preserving Color Normalization and Sparse Stain Separation for
Histological Images. IEEE Transactions on Medical Imaging 35(8), 1962–1971, 2016.
"""

import logging
from typing import Self, cast

import numpy as np

from . import utils as ut
from .base import StainNormalizerBase

logger = logging.getLogger(__name__)


def get_stain_matrix(
    I: np.ndarray,  # noqa: E741
    threshold: float = 0.8,
    lamda: float = 0.1,
    numThreads: int = 1,
) -> np.ndarray:
    """Learn two stain vectors from non-white pixels, with hematoxylin first."""
    mask = ut.notwhite_mask(I, thresh=threshold).reshape((-1,))
    if not mask.any():
        raise ValueError("Vahadane needs at least one non-white pixel")

    try:
        from spams import trainDL  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("spams is not installed; it is replaced in step S55") from e

    OD = ut.RGB_to_OD(I).reshape((-1, 3))
    OD = OD[mask]
    dictionary = trainDL(
        OD.T,
        K=2,
        lambda1=lamda,
        mode=2,
        modeD=0,
        posAlpha=True,
        posD=True,
        verbose=False,
        numThreads=numThreads,
    ).T
    if dictionary[0, 0] < dictionary[1, 0]:
        dictionary = dictionary[[1, 0], :]
    dictionary = ut.normalize_rows(dictionary)
    return dictionary


class VahadaneNormalizer(StainNormalizerBase):
    """Normalize RGB images using a fitted or supplied Vahadane stain matrix."""

    def __init__(
        self,
        luminosity: bool = True,
        dataset_stain_matrix_reference: np.ndarray | None = None,
    ) -> None:
        super().__init__(luminosity=luminosity)
        self.stain_matrix_target = dataset_stain_matrix_reference

    def fit(self, reference: np.ndarray) -> Self:
        target = reference
        if self.luminosity:
            target, _ = ut.standardize_brightness(target)
        if not ut.has_enough_tissue(target):
            raise ValueError("Vahadane fit requires at least 1% tissue")
        self.stain_matrix_target = get_stain_matrix(target)
        return self

    @property
    def stain_vectors(self) -> np.ndarray | None:
        return self.stain_matrix_target

    def target_stains(self) -> np.ndarray:
        return ut.OD_to_RGB(cast(np.ndarray, self.stain_matrix_target))

    def transform(
        self,
        tile: np.ndarray,
        slide_stain_matrix_reference: np.ndarray | None = None,
    ) -> np.ndarray:
        self._require_fitted(self.stain_matrix_target is not None)
        image = tile
        if self.luminosity:
            image, _ = ut.standardize_brightness(image)
        if not ut.has_enough_tissue(image):
            logger.warning("Vahadane transform skipped: less than 1% tissue")
            return tile
        if slide_stain_matrix_reference is not None:
            stain_matrix_source = slide_stain_matrix_reference
        else:
            stain_matrix_source = get_stain_matrix(image)
        source_concentrations = ut.get_concentrations(image, stain_matrix_source)
        return (
            255
            * np.exp(
                -1
                * np.dot(source_concentrations, self.stain_matrix_target).reshape(
                    image.shape
                )
            )
        ).astype(np.uint8)

    def hematoxylin(self, I: np.ndarray) -> np.ndarray:  # noqa: E741
        image = I
        if self.luminosity:
            image, _ = ut.standardize_brightness(image)
        fallback = np.copy(image)
        try:
            h, w, _ = image.shape
            if not ut.has_enough_tissue(image):
                logger.warning("Vahadane hematoxylin skipped: less than 1% tissue")
                return np.ones((h, w))
            stain_matrix_source = get_stain_matrix(image)
            source_concentrations = ut.get_concentrations(image, stain_matrix_source)
            H = source_concentrations[:, 0].reshape(h, w)
            return np.exp(-1 * H)
        except Exception as e:
            logger.warning("Error: %s. Returning input image.", e)
            return fallback.astype(np.uint8)


# Preserve the class lookup used by fitted dill pickles until S52.
Normalizer = VahadaneNormalizer
