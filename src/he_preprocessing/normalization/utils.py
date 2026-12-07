"""Image and matrix helpers for stain normalization."""

import cv2 as cv
import numpy as np

from he_preprocessing.imageops import is_uint8_image


def standardize_brightness(
    I: np.ndarray,  # noqa: E741
    percentile: float | np.floating | None = None,
) -> tuple[np.ndarray, float | np.floating]:
    """Scale LAB lightness and return the RGB image and lightness used.

    The default scale uses the 95th percentile of the 8-bit LAB lightness.
    A supplied percentile is used directly as the lightness divisor.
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
    """Return a copy with zeros replaced by ones."""
    result = I.copy()
    result[result == 0] = 1
    return result


def RGB_to_OD(I: np.ndarray) -> np.ndarray:  # noqa: E741
    """Convert RGB to optical density, treating zero intensities as one."""
    nonzero_rgb = remove_zeros(I)
    return -1 * np.log(nonzero_rgb / 255)


def OD_to_RGB(OD: np.ndarray) -> np.ndarray:
    """Convert optical density to RGB and cast the result to uint8."""
    return (255 * np.exp(-1 * OD)).astype(np.uint8)


def normalize_rows(A: np.ndarray) -> np.ndarray:
    """Divide each row by its L2 norm, yielding NaNs for zero rows."""
    return A / np.linalg.norm(A, axis=1)[:, None]


def notwhite_mask(I: np.ndarray, thresh: float = 0.8) -> np.ndarray:  # noqa: E741
    """Mask pixels whose LAB lightness divided by 255 is below thresh."""
    I_LAB = cv.cvtColor(I, cv.COLOR_RGB2LAB)
    L = I_LAB[:, :, 0] / 255.0
    return L < thresh


def has_enough_tissue(img: np.ndarray, min_fraction: float = 0.01) -> bool:
    """Check the tissue fraction of an RGB tile after any brightness adjustment."""
    return bool(notwhite_mask(img, thresh=0.8).mean() >= min_fraction)


def sign(x: float) -> int | None:
    """Return 1, -1, or 0 for a positive, negative, or zero scalar, or None for NaN."""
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
    """Return two nonnegative stain concentrations per pixel.

    Minimize half the squared error in optical density plus lamda times the
    sum of concentrations. The numThreads argument is retained for compatibility.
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
