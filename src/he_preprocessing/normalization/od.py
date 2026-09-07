r"""Optical-density space: conversions, brightness standardisation, and unmixing.

Beer-Lambert relates transmitted intensity :math:`I` to stain concentration
through optical density :math:`OD = -\log(I / I_0)`. All three stain
normalisers work in this space, so the shared primitives live here.

This module replaces the pre-1.0 ``normalization.stain_utils`` and removes its
dependency on `spams <https://thoth.inrialpes.fr/people/mairal/spams/>`_, an
unmaintained C++ extension that no longer builds on current Python. The
non-negative lasso that ``spams.lasso(..., mode=2, pos=True)`` provided is
computed here exactly and in closed form -- see :func:`unmix_concentrations`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from he_preprocessing._logging import get_logger
from he_preprocessing.constants import DEFAULT_LIGHT_INTENSITY
from he_preprocessing.exceptions import StainEstimationError
from he_preprocessing.validation import require_rgb_uint8

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import (
        BoolMask,
        ConcentrationMatrix,
        FloatImage,
        RGBImage,
        StainMatrix,
    )

_LOG = get_logger(__name__)

__all__ = [
    "ConcentrationSolver",
    "normalize_rows",
    "not_white_mask",
    "od_to_rgb",
    "rgb_to_od",
    "standardize_brightness",
    "unmix_concentrations",
]

ConcentrationSolver = Literal["lstsq", "nnls"]
"""How to solve for per-pixel stain concentrations. See :func:`unmix_concentrations`."""

_MIN_INTENSITY = 1.0
"""Floor applied before the logarithm, so a pixel value of 0 cannot produce ``inf``."""


def rgb_to_od(
    image: RGBImage, light_intensity: float = DEFAULT_LIGHT_INTENSITY
) -> FloatImage:
    r"""Convert an RGB image to optical density.

    Computes :math:`OD = -\ln(\max(I, 1) / I_0)` with the *natural*
    logarithm, matching :func:`od_to_rgb`.

    Note:
        The pre-1.0 ``stain_utils.RGB_to_OD`` called a ``remove_zeros`` helper
        that assigned ``I[I == 0] = 1`` **in place**, silently mutating the
        caller's array. This function never modifies its input.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        light_intensity: Transmitted-light intensity :math:`I_0`. Must be positive.

    Returns:
        An ``(H, W, 3)`` ``float64`` array of non-negative optical densities.

    Raises:
        ValueError: If ``light_intensity`` is not positive.
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.

    Example:
        >>> import numpy as np
        >>> od = rgb_to_od(np.full((1, 1, 3), 240, np.uint8), light_intensity=240.0)
        >>> bool(np.allclose(od, 0.0))
        True
    """
    if light_intensity <= 0:
        msg = f"light_intensity must be positive, got {light_intensity}"
        raise ValueError(msg)
    require_rgb_uint8(image)
    intensity = np.maximum(image.astype(np.float64), _MIN_INTENSITY)
    return -np.log(intensity / light_intensity)


def od_to_rgb(
    optical_density: FloatImage, light_intensity: float = DEFAULT_LIGHT_INTENSITY
) -> RGBImage:
    """Convert optical density back to an RGB image.

    Inverts :func:`rgb_to_od` exactly: :math:`I = I_0 e^{-OD}`, rounded and
    clipped to ``[0, 255]``.

    Note:
        The pre-1.0 code was inconsistent here. ``stain_utils.OD_to_RGB`` used
        ``(255 * exp(-OD)).astype(uint8)`` -- a bare ``astype`` that *wraps
        around* modulo 256 rather than clipping, so an OD slightly below zero
        produced a near-black pixel instead of white. Separately,
        ``stain_norm.custom_macenko`` computed the forward transform with
        ``-log(...)`` (natural log) but inverted it with ``10 ** (-OD)``,
        mixing log bases. Both are corrected.

    Args:
        optical_density: A ``float64`` array of optical densities, any shape.
        light_intensity: Transmitted-light intensity :math:`I_0`, matching the
            value used for the forward conversion.

    Returns:
        A ``uint8`` array of the same shape, clipped to ``[0, 255]``.

    Raises:
        ValueError: If ``light_intensity`` is not positive.

    Example:
        >>> import numpy as np
        >>> rgb = np.array([[[10, 128, 240]]], np.uint8)
        >>> bool((od_to_rgb(rgb_to_od(rgb)) == rgb).all())
        True
    """
    if light_intensity <= 0:
        msg = f"light_intensity must be positive, got {light_intensity}"
        raise ValueError(msg)
    intensity = light_intensity * np.exp(-np.asarray(optical_density, dtype=np.float64))
    return np.clip(np.rint(intensity), 0, 255).astype(np.uint8)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale each row of ``matrix`` to unit L2 norm.

    Note:
        The pre-1.0 ``normalize_rows`` divided by the norm unconditionally, so
        an all-zero row -- which stain estimation on a blank tile really does
        produce -- yielded ``nan`` that then propagated silently through the
        whole normalisation. Zero rows are now left as zero.

    Args:
        matrix: A 2-D array; rows are normalised independently.

    Returns:
        A ``float64`` array of the same shape with unit-norm rows.

    Example:
        >>> import numpy as np
        >>> normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
        array([[0.6, 0.8],
               [0. , 0. ]])
    """
    array = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    # np.divide's `out=`/`where=` overload resolves to Any in numpy's stubs.
    return np.divide(  # type: ignore[no-any-return]
        array, norms, out=np.zeros_like(array), where=norms > 0
    )


def standardize_brightness(
    image: RGBImage, percentile: float | None = None
) -> tuple[RGBImage, float]:
    """Rescale luminosity so a high percentile of the L channel maps to white.

    Operates on the L channel of CIE-LAB. This is the "luminosity
    standardisation" step that all three normalisers apply before estimating
    stain vectors, so that overall slide brightness does not bias the estimate.

    Note:
        The pre-1.0 version divided by the measured percentile with no guard,
        so an all-black tile (percentile ``0``) produced ``inf``/``nan`` and
        then an undefined ``uint8`` cast. Such an image is now returned
        unchanged, with a warning.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        percentile: The L-channel value to map to 255. If ``None``, the 95th
            percentile of this image is used -- pass an explicit value to apply
            a slide-level or dataset-level reference consistently across tiles.

    Returns:
        A ``(standardised_image, percentile_used)`` pair. The percentile is
        returned so it can be reused for other tiles of the same slide.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
        ValueError: If an explicit ``percentile`` is not positive.

    Example:
        >>> import numpy as np
        >>> out, p = standardize_brightness(np.full((4, 4, 3), 100, np.uint8))
        >>> out.dtype, out.shape
        (dtype('uint8'), (4, 4, 3))
    """
    import cv2 as cv

    require_rgb_uint8(image)
    if percentile is not None and percentile <= 0:
        msg = f"percentile must be positive, got {percentile}"
        raise ValueError(msg)

    lab = cv.cvtColor(image, cv.COLOR_RGB2LAB)
    luminosity = lab[:, :, 0].astype(np.float64)
    reference = (
        float(np.percentile(luminosity, 95)) if percentile is None else percentile
    )

    if reference <= 0:
        _LOG.warning(
            "Cannot standardise brightness: the L-channel reference is %.3f "
            "(the image is uniformly black). Returning the image unchanged.",
            reference,
        )
        return image, reference

    lab[:, :, 0] = np.clip(np.rint(255.0 * luminosity / reference), 0, 255).astype(
        np.uint8
    )
    # cv2 ships no type stubs, so mypy cannot see that cvtColor preserves the
    # uint8 dtype of `lab` through this call; verified at runtime by the
    # doctest above.
    return cv.cvtColor(lab, cv.COLOR_LAB2RGB), reference  # type: ignore[return-value]


def not_white_mask(image: RGBImage, threshold: float = 0.8) -> BoolMask:
    """Mask the pixels that are *not* white, by LAB luminosity.

    Used to restrict stain-vector estimation to pixels that actually carry
    stain, rather than glass background.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        threshold: Luminosity cut-off in ``[0, 1]``. Pixels with
            ``L / 255 < threshold`` are kept.

    Returns:
        An ``(H, W)`` boolean mask; ``True`` marks stained (non-white) pixels.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
        ValueError: If ``threshold`` is outside ``[0, 1]``.
    """
    import cv2 as cv

    require_rgb_uint8(image)
    if not 0.0 <= threshold <= 1.0:
        msg = f"threshold must be in [0, 1], got {threshold}"
        raise ValueError(msg)
    lab = cv.cvtColor(image, cv.COLOR_RGB2LAB)
    return (lab[:, :, 0] / 255.0) < threshold


def unmix_concentrations(
    image: RGBImage,
    stain_matrix: StainMatrix,
    *,
    solver: ConcentrationSolver = "lstsq",
    regularizer: float = 0.01,
    light_intensity: float = DEFAULT_LIGHT_INTENSITY,
) -> ConcentrationMatrix:
    r"""Solve for per-pixel haematoxylin and eosin concentrations.

    Given optical densities :math:`OD` and a stain matrix :math:`D`, recover
    :math:`A` such that :math:`OD \approx A D`.

    Two solvers are available:

    ``"lstsq"``
        Unconstrained least squares (:func:`numpy.linalg.lstsq`). Fast, fully
        vectorised, and the choice made by current toolkits such as *tiatoolbox*
        and *torchstain*. Concentrations may be very slightly negative in
        near-background pixels.

    ``"nnls"``
        The non-negative lasso
        :math:`\min_a \tfrac12 \lVert OD - Da \rVert_2^2 + \lambda
        \lVert a \rVert_1` subject to :math:`a \ge 0`, which is exactly the
        problem the pre-1.0 code solved via ``spams.lasso(mode=2, pos=True)``.
        Because there are only two stains, the solution is obtained in closed
        form by enumerating the four possible active sets -- exact, vectorised
        over all pixels, and with no C++ dependency. Use this to reproduce
        pre-1.0 numerics.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        stain_matrix: A ``(2, 3)`` stain matrix; row 0 haematoxylin, row 1 eosin.
        solver: Which solver to use, as described above.
        regularizer: The L1 weight :math:`\lambda`. Used only by ``"nnls"``;
            the pre-1.0 default was ``0.01``.
        light_intensity: Transmitted-light intensity :math:`I_0`.

    Returns:
        An ``(H * W, 2)`` ``float64`` array of concentrations, row-major over
        the image, column 0 haematoxylin and column 1 eosin.

    Raises:
        ValueError: If ``stain_matrix`` is not ``(2, 3)``, ``regularizer`` is
            negative, or ``solver`` is unknown.
        StainEstimationError: If ``stain_matrix`` is rank-deficient, which makes
            the unmixing ill-posed.

    Example:
        >>> import numpy as np
        >>> D = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
        >>> a = unmix_concentrations(np.full((2, 2, 3), 200, np.uint8), D)
        >>> a.shape
        (4, 2)
    """
    stains = np.asarray(stain_matrix, dtype=np.float64)
    if stains.shape != (2, 3):
        msg = f"stain_matrix must have shape (2, 3), got {stains.shape}"
        raise ValueError(msg)
    if regularizer < 0:
        msg = f"regularizer must be non-negative, got {regularizer}"
        raise ValueError(msg)

    optical_density = rgb_to_od(image, light_intensity=light_intensity).reshape(-1, 3)

    if solver == "lstsq":
        concentrations, *_ = np.linalg.lstsq(stains.T, optical_density.T, rcond=None)
        return np.ascontiguousarray(concentrations.T)
    if solver == "nnls":
        return _nonnegative_lasso_two_atoms(optical_density, stains, regularizer)
    # `solver` is typed as a two-value Literal for IDE/mypy callers, but this
    # is a public function a caller not using a type checker can still call
    # with an arbitrary string -- a real runtime guard, not dead code.
    msg = f"solver must be 'lstsq' or 'nnls', got {solver!r}"  # type: ignore[unreachable]
    raise ValueError(msg)


def _nonnegative_lasso_two_atoms(
    optical_density: FloatImage, stains: StainMatrix, regularizer: float
) -> ConcentrationMatrix:
    r"""Exactly solve the two-atom non-negative lasso for every pixel at once.

    For each pixel the problem is

    .. math::
        \min_{a \ge 0} \tfrac12 \lVert x - D^\top a \rVert_2^2
        + \lambda \mathbf{1}^\top a

    with :math:`a \in \mathbb{R}^2`. Writing :math:`G = D D^\top` and
    :math:`c = D x - \lambda`, the KKT conditions are
    :math:`Ga - c \ge 0`, :math:`a \ge 0`, :math:`a_j (Ga - c)_j = 0`. With two
    variables there are only four candidate active sets, so each candidate is
    evaluated in closed form and the feasible one selected. Since :math:`G` is
    positive definite whenever :math:`D` has full row rank, the objective is
    strictly convex and the feasible candidate is the unique global optimum.

    Args:
        optical_density: An ``(N, 3)`` array of per-pixel optical densities.
        stains: A ``(2, 3)`` stain matrix.
        regularizer: The L1 weight :math:`\lambda`.

    Returns:
        An ``(N, 2)`` array of non-negative concentrations.

    Raises:
        StainEstimationError: If ``stains`` is rank-deficient.
    """
    gram = stains @ stains.T
    determinant = float(gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0])
    if determinant <= np.finfo(np.float64).eps * max(1.0, float(np.abs(gram).max())):
        msg = (
            "The stain matrix is rank-deficient (Gram determinant "
            f"{determinant:.3e}), so concentrations are not identifiable. This "
            "usually means stain estimation ran on a tile with too little tissue."
        )
        raise StainEstimationError(msg)

    correlation = optical_density @ stains.T - regularizer  # (N, 2)
    c0, c1 = correlation[:, 0], correlation[:, 1]
    g00, g01, g11 = gram[0, 0], gram[0, 1], gram[1, 1]

    # Candidate 1: both stains active -- a = G^-1 c.
    both_0 = (g11 * c0 - g01 * c1) / determinant
    both_1 = (g00 * c1 - g01 * c0) / determinant
    # Candidate 2: haematoxylin only.
    only_0 = c0 / g00
    # Candidate 3: eosin only.
    only_1 = c1 / g11

    result = np.zeros_like(correlation)

    # Selection is ordered so that earlier, higher-dimensional active sets win
    # any boundary tie; the objective is strictly convex, so ties are degenerate.
    use_only_1 = (only_1 > 0) & (g01 * only_1 - c0 >= 0)
    result[use_only_1, 1] = only_1[use_only_1]

    use_only_0 = (only_0 > 0) & (g01 * only_0 - c1 >= 0)
    result[use_only_0, 0] = only_0[use_only_0]

    use_both = (both_0 > 0) & (both_1 > 0)
    result[use_both, 0] = both_0[use_both]
    result[use_both, 1] = both_1[use_both]

    # Any pixel matching no candidate has c <= 0 and its optimum is a = 0,
    # which `result` already holds.
    return result
