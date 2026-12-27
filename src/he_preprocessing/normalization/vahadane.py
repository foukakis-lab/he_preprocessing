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


SEED = 0
MAX_TRAIN_PIXELS = 100_000
MAX_ITERATIONS = 200
TOLERANCE = 1e-6


def _sparse_codes(X: np.ndarray, atoms: np.ndarray, lamda: float) -> np.ndarray:
    """Non-negative L1 codes of X (N, 3) on two atoms (2, 3), in closed form.

    Minimises 0.5 * |x - a @ atoms|^2 + lamda * sum(a) with a >= 0. The optimum
    is zero, one atom alone, or both atoms; the candidate with the lowest
    objective is kept.
    """
    gram = atoms @ atoms.T
    shifted = X @ atoms.T - lamda
    diagonal = np.diag(gram)
    safe = np.where(diagonal > 0, diagonal, 1.0)
    single = np.where(diagonal > 0, np.maximum(shifted, 0) / safe, 0.0)
    gain = single * shifted  # twice the objective decrease of one atom alone
    best = np.argmax(gain, axis=1)
    rows = np.arange(len(X))
    codes = np.zeros_like(shifted)
    codes[rows, best] = single[rows, best]
    det = gram[0, 0] * gram[1, 1] - gram[0, 1] ** 2
    if det > 1e-12 * gram[0, 0] * gram[1, 1]:
        inverse = np.array([[gram[1, 1], -gram[0, 1]], [-gram[0, 1], gram[0, 0]]])
        both = shifted @ inverse / det  # symmetric inverse: no transpose needed
        feasible = np.all(both > 0, axis=1)
        codes[feasible] = both[feasible]
    return codes


def _objective(
    X: np.ndarray, atoms: np.ndarray, codes: np.ndarray, lamda: float
) -> float:
    residual = X - codes @ atoms
    fit = 0.5 * np.mean(np.sum(residual**2, axis=1))
    return float(fit + lamda * np.mean(np.sum(codes, axis=1)))


def _learn_dictionary(X: np.ndarray, lamda: float) -> np.ndarray:
    """Two non-negative atoms (2, 3) with L2 norm <= 1 that sparsely code X.

    Deterministic: the start is two pixels drawn with a fixed seed, then sparse
    coding and projected block-coordinate atom updates alternate over the whole
    (sub)sample until the objective changes by less than TOLERANCE (relative)
    or MAX_ITERATIONS is reached. At most MAX_TRAIN_PIXELS pixels, drawn with
    the same seed, are used.
    """
    rng = np.random.default_rng(SEED)
    if len(X) > MAX_TRAIN_PIXELS:
        X = X[np.sort(rng.choice(len(X), MAX_TRAIN_PIXELS, replace=False))]
    start = X[rng.choice(len(X), 2, replace=len(X) < 2)]
    norms = np.maximum(np.linalg.norm(start, axis=1, keepdims=True), 1e-12)
    atoms = start / norms

    previous = np.inf
    for _ in range(MAX_ITERATIONS):
        codes = _sparse_codes(X, atoms, lamda)
        objective = _objective(X, atoms, codes, lamda)
        if previous - objective <= TOLERANCE * max(objective, 1e-12):
            break
        previous = objective
        gram = codes.T @ codes
        cross = codes.T @ X  # (2, 3)
        for j in range(2):
            if gram[j, j] <= 1e-12:
                continue  # unused atom: keep it
            update = (cross[j] - gram[j] @ atoms + gram[j, j] * atoms[j]) / gram[j, j]
            update = np.maximum(update, 0)
            atoms[j] = update / max(np.linalg.norm(update), 1.0)
    return atoms


def get_stain_matrix(
    I: np.ndarray,  # noqa: E741
    threshold: float = 0.8,
    lamda: float = 0.1,
    numThreads: int = 1,
) -> np.ndarray:
    """Learn the two stain vectors of an RGB image with sparse dictionary learning.

    The optical densities of the tissue pixels are described as non-negative
    sparse mixes of two vectors. The result is the same on every run (fixed
    random seed). At most 100,000 pixels are used.

    Unlike the Macenko `get_stain_matrix`, tissue is selected by lightness, not
    by optical density, one tissue pixel is enough, and the values are never
    negative. The image brightness is not adjusted here. For an image with only
    one color, the two rows are equal, apart from rounding.

    Args:
      I: RGB image, uint8, shape (height, width, 3).
      threshold: A pixel is tissue if its LAB lightness, scaled to 0..1, is below
        this value.
      lamda: Weight of the sparsity (L1) penalty, in optical density units. Larger
        values give pixels less mixing of the two stains.
      numThreads: Ignored.
    Returns:
      Float array of shape (2, 3) in optical density, one stain per row (R, G, B
      columns), each of length 1. The vector with the larger red value is first
      (compared before the final scaling to length 1); for H&E images this is
      normally hematoxylin.
    Raises:
      ValueError: When the image has no tissue pixel.
    """
    mask = ut.notwhite_mask(I, thresh=threshold).reshape((-1,))
    if not mask.any():
        raise ValueError("Vahadane needs at least one non-white pixel")

    OD = ut.RGB_to_OD(I).reshape((-1, 3))
    OD = OD[mask]
    dictionary = _learn_dictionary(OD, lamda)
    if dictionary[0, 0] < dictionary[1, 0]:
        dictionary = dictionary[[1, 0], :]
    dictionary = ut.normalize_rows(dictionary)
    return dictionary


class VahadaneNormalizer(StainNormalizerBase):
    """Normalize RGB images with Vahadane stain vectors.

    The reference is a 2×3 stain matrix (one stain per row, hematoxylin first).
    The stain concentrations of a tile are kept as they are and only colored with
    the reference vectors.
    """

    def __init__(
        self,
        luminosity: bool = True,
        dataset_stain_matrix_reference: np.ndarray | None = None,
    ) -> None:
        """Set the options and any precomputed reference values.

        Args:
          luminosity: If True, the lightness of images is scaled with
            `standardize_brightness` of this package before they are used.
          dataset_stain_matrix_reference: Precomputed 2×3 stain matrix in optical
            density. With it, `transform` works without `fit`. A call of `fit`
            replaces it.
        """
        super().__init__(luminosity=luminosity)
        self.stain_matrix_target = dataset_stain_matrix_reference

    def fit(self, reference: np.ndarray) -> Self:
        """Learn the reference stain matrix from an RGB image.

        It replaces any stain matrix set before. Tissue is checked after the
        brightness adjustment, so with `luminosity` a dark image of one color can fail.

        Args:
          reference: RGB reference image, uint8, shape (height, width, 3). It is not
            changed.
        Returns:
          This normalizer.
        Raises:
          ValueError: When less than 1% of the reference is tissue.
          AssertionError: When `luminosity` is True and `reference` is not a uint8
            image.
        """
        target = reference
        if self.luminosity:
            target, _ = ut.standardize_brightness(target)
        if not ut.has_enough_tissue(target):
            raise ValueError("Vahadane fit requires at least 1% tissue")
        self.stain_matrix_target = get_stain_matrix(target)
        return self

    @property
    def stain_vectors(self) -> np.ndarray | None:
        """The 2×3 reference stain matrix, or None if it is not set."""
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
        """Normalize the colors of an RGB tile to the reference stain vectors.

        If less than 1% of the tile is tissue (checked after the brightness
        adjustment), `tile` itself is returned, the same object and not adjusted.
        Values are not clipped before the cast to uint8. Other errors are not caught.

        Args:
          tile: RGB image, uint8, shape (height, width, 3). It is not changed.
          slide_stain_matrix_reference: 2×3 stain matrix of the slide of the tile,
            rows in the order of the reference matrix. If None, it is learned from
            the tile.
        Returns:
          RGB image, uint8, with the shape of `tile`.
        Raises:
          RuntimeError: When there is no reference stain matrix.
          ValueError: When `slide_stain_matrix_reference` does not have shape (2, 3).
          AssertionError: When `luminosity` is True and `tile` is not a uint8 image.
        """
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

    def hematoxylin(self, I: np.ndarray) -> np.ndarray:  # noqa: E741
        """Return an image of the hematoxylin stain of an RGB tile.

        The stain matrix is learned from the tile itself; the reference of the
        normalizer is not used and `fit` is not needed. Each value is
        `exp(-concentration)` of the first stain: 1 means no hematoxylin, and lower
        values mean more. For a tile with only one tissue color, the result is not
        meaningful.

        If an error occurs after the brightness adjustment, a warning is logged and
        the input image is returned as uint8 (adjusted if `luminosity` is True). This
        result has three channels, not one.

        Args:
          I: RGB image, uint8, shape (height, width, 3). It is not changed.
        Returns:
          Float64 array of shape (height, width) with values from 0 to 1. It is all
          ones if less than 1% of the tile is tissue. After an error it is the uint8
          RGB image described above.
        Raises:
          AssertionError: When `luminosity` is True and `I` is not a uint8 image.
        """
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
