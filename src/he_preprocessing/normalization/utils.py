"""Image and matrix helpers for stain normalization."""

import cv2 as cv
import numpy as np

from he_preprocessing.imageops import is_uint8_image


def standardize_brightness(
    I: np.ndarray,  # noqa: E741
    percentile: float | np.floating | None = None,
) -> tuple[np.ndarray, float | np.floating]:
    """Scale the lightness of an RGB image so that bright areas get full lightness.

    The image is converted to 8-bit LAB, the lightness channel (0 to 255) is
    multiplied by `255 / p`, clipped to 255 and truncated, and the image is
    converted back to RGB. The two color conversions can change pixel values a
    little. If more than about 95% of the pixels are black, the default `p` is 0 and
    the result is not meaningful.

    Args:
      I: RGB image, uint8, shape (height, width, 3). It is not changed.
      percentile: Despite its name, not a percentile rank: the lightness value
        `p`, on the 0 to 255 scale, that becomes the maximum (255). If None,
        `p` is the 95th percentile of the lightness of `I`.
    Returns:
      A tuple of the new RGB image (uint8, same shape) and the value `p` used.
    Raises:
      AssertionError: When `I` is not a three-dimensional uint8 image.
    """
    assert is_uint8_image(I), "Image should be RGB uint8."

    I_LAB = cv.cvtColor(I, cv.COLOR_RGB2LAB)
    L_float = I_LAB[:, :, 0].astype(float)

    if percentile is None:
        p = np.percentile(L_float, 95)
    else:
        p = percentile

    I_LAB[:, :, 0] = np.clip(255 * L_float / p, 0, 255).astype(np.uint8)
    return cv.cvtColor(I_LAB, cv.COLOR_LAB2RGB), p


def remove_zeros(I: np.ndarray) -> np.ndarray:  # noqa: E741
    """Return a copy of an array with all zeros replaced by ones.

    Args:
      I: Array of any shape.
    Returns:
      New array with the shape and dtype of `I`.
    """
    result = I.copy()
    result[result == 0] = 1
    return result


def RGB_to_OD(I: np.ndarray) -> np.ndarray:  # noqa: E741
    """Convert RGB intensities to optical density.

    Optical density is `-ln(intensity / 255)`: 0 for white, larger for darker
    values. Zero intensities are treated as 1.

    Args:
      I: RGB values from 0 to 255, any shape.
    Returns:
      Float array with the shape of `I`.
    """
    nonzero_rgb = remove_zeros(I)
    return -1 * np.log(nonzero_rgb / 255)


def OD_to_RGB(OD: np.ndarray) -> np.ndarray:
    """Convert optical density to RGB intensities.

    The value `255 * exp(-OD)` is truncated to uint8. It is not clipped, so a
    negative optical density (a value above 255) does not give a valid result.

    Args:
      OD: Optical density, any shape.
    Returns:
      Uint8 array with the shape of `OD`.
    """
    return (255 * np.exp(-1 * OD)).astype(np.uint8)


def normalize_rows(A: np.ndarray) -> np.ndarray:
    """Scale each row of a matrix to length 1 (L2 norm).

    Args:
      A: Two-dimensional array.
    Returns:
      Float array with the shape of `A`. A row of zeros becomes NaN.
    """
    return A / np.linalg.norm(A, axis=1)[:, None]


def notwhite_mask(I: np.ndarray, thresh: float = 0.8) -> np.ndarray:  # noqa: E741
    """Return a mask of the pixels that are not white, which is taken as tissue.

    Args:
      I: RGB image, uint8, shape (height, width, 3).
      thresh: A pixel is tissue if its 8-bit LAB lightness divided by 255 is
        below this value (0 to 1).
    Returns:
      Boolean array of shape (height, width), True for tissue and False for
      background. Black and other dark pixels are also True.
    """
    I_LAB = cv.cvtColor(I, cv.COLOR_RGB2LAB)
    L = I_LAB[:, :, 0] / 255.0
    return L < thresh


def has_enough_tissue(img: np.ndarray, min_fraction: float = 0.01) -> bool:
    """Check whether an RGB image has a minimum fraction of tissue pixels.

    Tissue pixels are those of `notwhite_mask` with a threshold of 0.8.

    Args:
      img: RGB image, uint8, shape (height, width, 3).
      min_fraction: Smallest accepted fraction of tissue pixels, from 0 to 1.
    Returns:
      True if the tissue fraction is at least `min_fraction`.
    """
    return bool(notwhite_mask(img, thresh=0.8).mean() >= min_fraction)


def sign(x: float) -> int | None:
    """Return the sign of a number.

    Args:
      x: A scalar.
    Returns:
      1 if `x` is positive, -1 if negative, 0 if zero, and None if it is NaN.
    """
    if x > 0:
        return +1
    elif x < 0:
        return -1
    elif x == 0:
        return 0
    return None


def get_concentrations(
    I: np.ndarray,  # noqa: E741
    stain_matrix: np.ndarray,
    lamda: float = 0.01,
    numThreads: int = 1,
) -> np.ndarray:
    """Compute the concentrations of two stains in every pixel of an RGB image.

    For each pixel, the non-negative concentrations that minimize half the squared
    error in optical density plus `lamda` times their sum are found.

    Args:
      I: RGB values from 0 to 255, normally a uint8 image of shape
        (height, width, 3).
      stain_matrix: Two stain vectors in optical density, shape (2, 3), one per
        row.
      lamda: Weight of the sparsity (L1) penalty, in optical density units.
      numThreads: Ignored.
    Returns:
      Float64 array of shape (number of pixels, 2), pixels in row-major order,
      columns in the row order of `stain_matrix`. All values are at least 0.
    Raises:
      ValueError: When `stain_matrix` does not have shape (2, 3).
    """
    stains = np.asarray(stain_matrix, dtype=np.float64)
    if stains.shape != (2, 3):
        raise ValueError("stain_matrix must have shape (2, 3)")

    optical_density = RGB_to_OD(I).reshape(-1, 3)
    shifted = optical_density @ stains.T - lamda
    squared_norms = np.sum(stains * stains, axis=1)

    # A single active stain reduces the objective by shifted * concentration / 2.
    # This includes the all-zero solution when neither one-stain fit improves it.
    single = np.divide(
        np.maximum(shifted, 0),
        squared_norms,
        out=np.zeros_like(shifted),
        where=squared_norms > 0,
    )
    improvement = shifted * single
    best = np.argmax(improvement, axis=1)
    first, second = stains
    if np.array_equal(first, second):
        # SPAMS selects the second stain for this non-unique minimizer.
        tied = (improvement[:, 1] > 0) & (improvement[:, 0] == improvement[:, 1])
        best[tied] = 1
    result = np.zeros_like(shifted)
    row = np.arange(len(result))
    result[row, best] = single[row, best]

    # The dual basis gives the two-active stationary point. The squared cross
    # product is the Gram determinant without subtracting nearly equal norms.
    # If the basis is singular, a minimizer is already on an axis.
    cross = np.cross(first, second)
    determinant = cross @ cross
    if determinant > 0:
        dual = np.stack((np.cross(second, cross), np.cross(cross, first)))
        dual /= determinant
        both = optical_density @ dual.T - lamda * (dual @ dual.sum(axis=0))
        feasible = np.all(both >= 0, axis=1)
        result[feasible] = both[feasible]

    return result
