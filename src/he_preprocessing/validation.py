"""Runtime validation of image shape, dtype and value-range contracts.

The original code used bare ``assert`` statements with messages like
``"Image should be RGB uint8."``, which vanish under ``python -O`` and give the
caller no useful context. These validators always run and raise
:class:`~he_preprocessing.exceptions.ImageFormatError` with the offending
shape and dtype in the message.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing.exceptions import ImageFormatError

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import BoolMask, RGBImage, UInt8Image

__all__ = [
    "as_bool_mask",
    "as_rgb_uint8",
    "is_gray",
    "is_rgb",
    "is_uint8_image",
    "require_gray",
    "require_mask_matches",
    "require_rgb_uint8",
    "require_same_shape",
]


_RGB_NDIM = 3
_RGB_CHANNELS = 3


def is_rgb(image: np.ndarray) -> bool:
    """Return whether ``image`` has the shape of an RGB image (``(H, W, 3)``)."""
    return image.ndim == _RGB_NDIM and image.shape[2] == _RGB_CHANNELS


def is_gray(image: np.ndarray) -> bool:
    """Return whether ``image`` has the shape of a single-channel image (``(H, W)``)."""
    return image.ndim == 2  # noqa: PLR2004


def is_uint8_image(image: np.ndarray) -> bool:
    """Return whether ``image`` is a ``uint8`` image of 2 or 3 dimensions.

    Note:
        ``uint8`` already constrains values to ``[0, 255]``, so unlike the
        original implementation there is no need to inspect the data.
    """
    return image.dtype == np.uint8 and image.ndim in (2, 3)


def require_rgb_uint8(image: object, name: str = "image") -> RGBImage:
    """Validate that ``image`` is an ``(H, W, 3)`` ``uint8`` RGB array.

    Takes ``object`` rather than ``numpy.ndarray``: this function's job is to
    validate input whose type is not actually guaranteed, e.g. from a caller
    not using a type checker.

    Args:
        image: Value to validate.
        name: Parameter name, used in the error message.

    Returns:
        The same array, unmodified and un-copied.

    Raises:
        ImageFormatError: If ``image`` is not an ndarray, or its shape or
            dtype does not match.
    """
    if not isinstance(image, np.ndarray):
        msg = f"{name} must be a numpy.ndarray, got {type(image).__name__}"
        raise ImageFormatError(msg)
    if not is_rgb(image) or image.dtype != np.uint8:
        msg = (
            f"{name} must be an (H, W, 3) uint8 RGB array, "
            f"got shape {image.shape} dtype {image.dtype}"
        )
        raise ImageFormatError(msg)
    return image


def require_gray(image: object, name: str = "image") -> np.ndarray:
    """Validate that ``image`` is a 2-D single-channel array.

    Takes ``object`` rather than ``numpy.ndarray``; see :func:`require_rgb_uint8`.

    Args:
        image: Value to validate.
        name: Parameter name, used in the error message.

    Returns:
        The same array, unmodified and un-copied.

    Raises:
        ImageFormatError: If ``image`` is not an ndarray, or is not 2-D.
    """
    if not isinstance(image, np.ndarray):
        msg = f"{name} must be a numpy.ndarray, got {type(image).__name__}"
        raise ImageFormatError(msg)
    if not is_gray(image):
        msg = f"{name} must be a 2-D (H, W) array, got shape {image.shape}"
        raise ImageFormatError(msg)
    return image


def require_same_shape(
    first: np.ndarray, second: np.ndarray, names: tuple[str, str] = ("a", "b")
) -> None:
    """Validate that two arrays share their first two (spatial) dimensions.

    Args:
        first: First array.
        second: Second array.
        names: Parameter names, used in the error message.

    Raises:
        ImageFormatError: If the spatial dimensions differ.
    """
    if first.shape[:2] != second.shape[:2]:
        msg = (
            f"{names[0]} and {names[1]} must have the same (H, W); "
            f"got {first.shape[:2]} and {second.shape[:2]}"
        )
        raise ImageFormatError(msg)


def require_mask_matches(image: np.ndarray, mask: np.ndarray) -> BoolMask:
    """Validate that ``mask`` is a boolean mask matching ``image`` spatially.

    Args:
        image: The image the mask applies to.
        mask: The candidate mask.

    Returns:
        The mask, converted to ``bool`` if it was not already.

    Raises:
        ImageFormatError: If the mask is not 2-D or does not match ``image``.
    """
    require_gray(mask, "mask")
    require_same_shape(image, mask, ("image", "mask"))
    return as_bool_mask(mask)


def as_bool_mask(mask: np.ndarray) -> BoolMask:
    """Coerce a mask to ``bool`` using the dtype-appropriate rule.

    ``uint8`` masks are treated as ``0``/``255`` images and thresholded at
    ``> 0``; floating-point masks are thresholded at ``> 0.5``; boolean masks
    pass through. The original code cast ``uint8`` masks with a bare
    ``.astype(bool)``, which is equivalent here but silently accepted
    float masks with values in ``[0, 1]`` and turned every nonzero pixel on.

    Args:
        mask: Mask of any numeric or boolean dtype.

    Returns:
        A boolean array of the same shape.
    """
    if mask.dtype == np.bool_:
        return mask
    if np.issubdtype(mask.dtype, np.floating):
        return mask > 0.5  # noqa: PLR2004
    return mask > 0


def as_rgb_uint8(image: np.ndarray, name: str = "image") -> RGBImage:
    """Coerce an RGB image to ``uint8``, scaling ``[0, 1]`` floats to ``[0, 255]``.

    Args:
        image: An ``(H, W, 3)`` array of any numeric dtype.
        name: Parameter name, used in the error message.

    Returns:
        An ``(H, W, 3)`` ``uint8`` array.

    Raises:
        ImageFormatError: If the array is not ``(H, W, 3)``.
    """
    if not is_rgb(image):
        msg = f"{name} must be an (H, W, 3) RGB array, got shape {image.shape}"
        raise ImageFormatError(msg)
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(image, initial=0.0)) <= 1.0 else 1.0
        return np.clip(np.rint(image * scale), 0, 255).astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)  # type: ignore[no-any-return]


def _ensure_uint8_range(image: np.ndarray) -> UInt8Image:
    """Clip and round any numeric array into ``uint8`` without wraparound.

    ``ndarray.astype(np.uint8)`` wraps around modulo 256, so a value of ``-1``
    becomes ``255`` and ``300`` becomes ``44``. Several functions in the
    original code relied on plain ``astype``; this helper is the safe form.

    Args:
        image: Array of any numeric dtype.

    Returns:
        A ``uint8`` array of the same shape with values clipped to ``[0, 255]``.
    """
    if image.dtype == np.uint8:
        return image
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)
