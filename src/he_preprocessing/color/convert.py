"""Colour-space conversions between RGB, grayscale, HED, HSV and HSD.

Ports ``he_preprocessing.utils.image``'s conversion functions. Two behavioural
changes from the original apply everywhere in this module:

1. No function mutates its input array. The original ``rgb2od`` wrote into its
   caller's array via ``np_img[mask] = 1``; every conversion here first copies
   or works through :func:`he_preprocessing.normalization.od.rgb_to_od`, which
   is allocation-safe.
2. ``uint8`` results are produced with
   :func:`he_preprocessing.validation._ensure_uint8_range`, which clips before
   casting, rather than a bare ``.astype(np.uint8)``, which wraps around
   modulo 256.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing.validation import (
    _ensure_uint8_range,
    require_rgb_uint8,
)

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import FloatImage, GrayImage, RGBImage

__all__ = [
    "hed_to_rgb",
    "hsd_to_rgb",
    "hsv_to_rgb",
    "invert",
    "rgb_to_gray",
    "rgb_to_hed",
    "rgb_to_hsd",
    "rgb_to_hsv",
    "rgb_to_hue_degrees",
]


def rgb_to_gray(image: RGBImage) -> GrayImage:
    """Convert an RGB image to grayscale using Rec. 601 luma weights.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        An ``(H, W)`` ``uint8`` grayscale image.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
    """
    import skimage.color as sk_color

    require_rgb_uint8(image)
    gray = sk_color.rgb2gray(image) * 255.0
    return _ensure_uint8_range(gray)


def rgb_to_hed(image: RGBImage) -> FloatImage:
    """Unmix an RGB image into Haematoxylin-Eosin-DAB stain channels.

    Uses the fixed stain matrix of Ruifrok & Johnston (2001) via
    :func:`skimage.color.rgb2hed`. Unlike the Macenko/Vahadane estimators in
    :mod:`he_preprocessing.normalization`, this matrix is not fit to the image,
    so it is fast but less accurate for slides with unusual staining.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        An ``(H, W, 3)`` ``float64`` array of optical densities per stain
        channel (H, E, DAB); values are not bounded to ``[0, 1]``.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
    """
    import skimage.color as sk_color

    require_rgb_uint8(image)
    return sk_color.rgb2hed(image)  # type: ignore[no-any-return]


def hed_to_rgb(hed: FloatImage) -> RGBImage:
    """Invert :func:`rgb_to_hed`, recovering an approximate RGB image.

    Args:
        hed: An ``(H, W, 3)`` ``float64`` HED array, as returned by :func:`rgb_to_hed`.

    Returns:
        An ``(H, W, 3)`` ``uint8`` RGB image, clipped to ``[0, 255]``.
    """
    import skimage.color as sk_color

    rgb = sk_color.hed2rgb(hed) * 255.0
    return _ensure_uint8_range(rgb)


def rgb_to_hsv(image: RGBImage) -> FloatImage:
    """Convert an RGB image to HSV.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        An ``(H, W, 3)`` ``float64`` array with each channel in ``[0, 1]``.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
    """
    import skimage.color as sk_color

    require_rgb_uint8(image)
    return sk_color.rgb2hsv(image)  # type: ignore[no-any-return]


def hsv_to_rgb(hsv: FloatImage) -> RGBImage:
    """Convert an HSV image (channels in ``[0, 1]``) back to ``uint8`` RGB.

    Args:
        hsv: An ``(H, W, 3)`` ``float64`` array with each channel in ``[0, 1]``.

    Returns:
        An ``(H, W, 3)`` ``uint8`` RGB image.
    """
    import skimage.color as sk_color

    return _ensure_uint8_range(sk_color.hsv2rgb(hsv) * 255.0)


def rgb_to_hue_degrees(image: RGBImage) -> np.ndarray:
    """Return the HSV hue of every pixel, in degrees.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        An ``(H, W)`` ``int64`` array with values in ``[0, 360)``.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.

    Example:
        >>> import numpy as np
        >>> rgb_to_hue_degrees(np.full((1, 1, 3), [255, 0, 0], np.uint8))
        array([[0]])
    """
    hue = rgb_to_hsv(image)[:, :, 0] * 360.0
    return hue.astype(np.int64)


def rgb_to_hsd(image: RGBImage) -> FloatImage:
    """Convert an RGB image to Hue-Saturation-Density space.

    Reference:
        van der Laak et al., "Hue-Saturation-Density (HSD) model for stain
        recognition in digital images from transmitted light microscopy",
        Cytometry, 2000.

    Note:
        The pre-1.0 ``rgb2hsd`` indexed its input as 4-D (``X[:, :, :, k]``)
        while its docstring and every caller treat images as 3-D, so it raised
        ``IndexError`` on every real call -- it was marked ``# TODO: Fix bug``
        and never actually worked. This is a from-scratch 3-D implementation
        of the HSD model as published.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        An ``(H, W, 3)`` ``float64`` array of ``(D, cx, cy)`` per pixel: ``D``
        is mean optical density, ``(cx, cy)`` is chromaticity.

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
    """
    from he_preprocessing.normalization.od import rgb_to_od

    optical_density = rgb_to_od(image, light_intensity=255.0)
    mean_density = np.mean(optical_density, axis=2)
    safe_density = np.where(mean_density == 0.0, np.finfo(np.float64).eps, mean_density)

    chroma_x = optical_density[:, :, 0] / safe_density - 1.0
    chroma_y = (optical_density[:, :, 1] - optical_density[:, :, 2]) / (
        np.sqrt(3.0) * safe_density
    )
    return np.stack([mean_density, chroma_x, chroma_y], axis=-1)


def hsd_to_rgb(hsd: FloatImage) -> RGBImage:
    """Invert :func:`rgb_to_hsd`.

    Args:
        hsd: An ``(H, W, 3)`` ``float64`` array of ``(D, cx, cy)``, as returned
            by :func:`rgb_to_hsd`.

    Returns:
        An ``(H, W, 3)`` ``uint8`` RGB image.
    """
    density, chroma_x, chroma_y = hsd[..., 0], hsd[..., 1], hsd[..., 2]
    od_r = density * (chroma_x + 1.0)
    od_g = 0.5 * density * (2.0 - chroma_x + np.sqrt(3.0) * chroma_y)
    od_b = 0.5 * density * (2.0 - chroma_x - np.sqrt(3.0) * chroma_y)
    optical_density = np.stack([od_r, od_g, od_b], axis=-1)
    return _ensure_uint8_range(255.0 * np.exp(-optical_density))


def invert(image: np.ndarray) -> np.ndarray:
    """Invert an image (black becomes white and vice versa).

    Args:
        image: A ``uint8`` or floating-point image in ``[0, 1]``, any shape.

    Returns:
        A ``uint8`` array of the same shape.
    """
    if image.dtype == np.uint8:
        return (255 - image.astype(np.int16)).astype(np.uint8)
    return _ensure_uint8_range(255.0 - image * 255.0)


def contrast_stretch(
    image: np.ndarray, low: float = 40, high: float = 60
) -> np.ndarray:
    """Stretch contrast by rescaling a percentile range to the full intensity range.

    Args:
        image: A grayscale or RGB image, ``uint8`` or floating-point.
        low: Lower percentile-equivalent bound, as an intensity in ``[0, 255]``.
        high: Upper percentile-equivalent bound, as an intensity in ``[0, 255]``.

    Returns:
        The contrast-stretched image, same dtype and shape as ``image``.

    Raises:
        ValueError: If ``low`` is not less than ``high``.
    """
    import skimage.exposure as sk_exposure

    if low >= high:
        msg = f"low ({low}) must be less than high ({high})"
        raise ValueError(msg)
    low_p, high_p = np.percentile(image, (low * 100 / 255, high * 100 / 255))
    return sk_exposure.rescale_intensity(image, in_range=(low_p, high_p))  # type: ignore[no-any-return]
