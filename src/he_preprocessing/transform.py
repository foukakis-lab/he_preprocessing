"""Array-shape transforms: padding, resizing, masking, tiling and mosaics.

Ports the general-purpose array helpers from ``utils.image`` that are not
colour-space conversions: ``pad_image``, ``resize_pil``/``resize_np``,
``mask_rgb``/``mask_gray``, ``tile_image``, ``create_mosaic``,
``overlay_mask`` and ``replace_pixels``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing.validation import as_bool_mask, require_same_shape

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image as PILImage

    from he_preprocessing._typing import BoolMask

__all__ = [
    "apply_mask",
    "create_mosaic",
    "overlay_mask",
    "pad_to_size",
    "replace_color",
    "resize",
    "tile_image",
]


def pad_to_size(image: np.ndarray, size: int, value: int = 230) -> np.ndarray:
    """Pad a square-or-smaller image to ``(size, size, ...)`` with a constant border.

    Args:
        image: A 2-D or 3-D array with ``image.shape[0], image.shape[1] <= size``.
        size: Target side length, in pixels.
        value: Constant fill value for the added border.

    Returns:
        An array of shape ``(size, size)`` or ``(size, size, C)``, same dtype
        as ``image``.

    Raises:
        ValueError: If either spatial dimension of ``image`` exceeds ``size``.
    """
    height, width = image.shape[0], image.shape[1]
    pad_h, pad_w = size - height, size - width
    if pad_h < 0 or pad_w < 0:
        msg = f"image {(height, width)} is larger than target size {size}"
        raise ValueError(msg)
    if pad_h == 0 and pad_w == 0:
        return image

    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    pad_width = (
        ((top, bottom), (left, right), (0, 0))
        if image.ndim == 3  # noqa: PLR2004
        else ((top, bottom), (left, right))
    )
    return np.pad(image, pad_width, mode="constant", constant_values=value)


def resize(
    image: np.ndarray | PILImage.Image, size: tuple[int, int]
) -> np.ndarray | PILImage.Image:
    """Resize an image (bilinear interpolation).

    Note:
        The pre-1.0 ``resize_img`` tested ``type(img) is PIL.Image`` -- always
        false, since ``PIL.Image`` is the *module*, not the class -- so it
        always fell through to the NumPy path and raised ``TypeError`` on a
        real PIL image. This dispatches on the actual value type.

    Args:
        image: A NumPy array (``(H, W)`` or ``(H, W, C)``) or a PIL image.
        size: Target ``(width, height)``, in that order (PIL convention).

    Returns:
        A resized array (if ``image`` was an array) or PIL image.
    """
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.resize(size, Image.Resampling.BILINEAR)
    pil_image = Image.fromarray(image)
    return np.array(pil_image.resize(size, Image.Resampling.BILINEAR))


def apply_mask(
    image: np.ndarray, mask: np.ndarray, background: int | tuple[int, ...] | None = None
) -> np.ndarray:
    """Apply a boolean mask to a grayscale or RGB image.

    Args:
        image: A ``(H, W)`` or ``(H, W, C)`` array.
        mask: A ``(H, W)`` mask of any dtype; coerced to boolean with
            :func:`he_preprocessing.validation.as_bool_mask`.
        background: Fill value for masked-out (``False``) pixels. A scalar is
            broadcast to every channel. ``None`` zeroes masked-out pixels
            instead (multiplicative masking, matching the pre-1.0 default).

    Returns:
        A copy of ``image`` with ``mask == False`` pixels replaced.

    Raises:
        ImageFormatError: If ``mask`` is not a matching 2-D array.
    """
    mask = as_bool_mask(mask)
    require_same_shape(image, mask, ("image", "mask"))

    if background is None:
        if image.ndim == 3:  # noqa: PLR2004
            return image * mask[:, :, np.newaxis]
        return image * mask

    result = image.copy()
    if image.ndim == 2:  # noqa: PLR2004
        result[~mask] = (
            background if isinstance(background, int | float) else background[0]
        )
        return result
    channel_values = (
        [background] * image.shape[-1]
        if isinstance(background, int | float)
        else background
    )
    result[~mask] = channel_values
    return result


def tile_image(
    image: np.ndarray,
    tile_size: int = 512,
    offset: int = 512,
    mask: np.ndarray | None = None,
) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray]]:
    """Split an image into a grid of (possibly overlapping) tiles.

    Tiles at the right/bottom edge are cropped rather than padded, so they may
    be smaller than ``tile_size``.

    Args:
        image: A ``(H, W, C)`` array.
        tile_size: Tile side length, in pixels.
        offset: Stride between tile origins, in pixels. Equal to ``tile_size``
            for non-overlapping tiles; smaller values overlap.
        mask: An optional array of the same spatial shape, tiled identically.

    Returns:
        A list of tiles, or a ``(tiles, mask_tiles)`` pair if ``mask`` is given.
    """
    height, width = image.shape[0], image.shape[1]
    tiles: list[np.ndarray] = []
    mask_tiles: list[np.ndarray] = []
    for row in range(math.ceil(height / offset)):
        for col in range(math.ceil(width / offset)):
            y0, y1 = row * offset, min(row * offset + tile_size, height)
            x0, x1 = col * offset, min(col * offset + tile_size, width)
            tiles.append(image[y0:y1, x0:x1])
            if mask is not None:
                mask_tiles.append(mask[y0:y1, x0:x1])
    return (tiles, mask_tiles) if mask is not None else tiles


def create_mosaic(images: np.ndarray, n_columns: int = 10) -> np.ndarray:
    """Tile a batch of equal-sized images into one grid mosaic.

    Args:
        images: An ``(N, H, W, C)`` array.
        n_columns: Number of columns in the output grid. Must evenly divide ``N``.

    Returns:
        An ``(H * ceil(N / n_columns), W * n_columns, C)`` array.

    Raises:
        ValueError: If ``n_columns`` does not evenly divide ``N``.
    """
    n_images, height, width, channels = images.shape
    if n_images % n_columns != 0:
        msg = f"n_columns ({n_columns}) must evenly divide the batch size ({n_images})"
        raise ValueError(msg)
    n_rows = n_images // n_columns
    return (
        images.reshape(n_rows, n_columns, height, width, channels)
        .swapaxes(1, 2)
        .reshape(height * n_rows, width * n_columns, channels)
    )


def overlay_mask(
    image: np.ndarray, mask: BoolMask | np.ndarray, alpha: float = 0.3
) -> np.ndarray:
    """Alpha-blend a mask on top of an image, for visual QC.

    Args:
        image: A ``(H, W, C)`` array, ``uint8`` or floating-point in ``[0, 1]``.
        mask: A ``(H, W)`` or ``(H, W, C)`` mask; boolean or ``uint8``.
        alpha: Blend weight for the mask, in ``[0.0, 1.0]``; ``0`` shows only
            ``image``, ``1`` shows only the mask.

    Returns:
        An ``(H, W, C)`` ``uint8`` blended image.

    Raises:
        ValueError: If ``alpha`` is outside ``[0.0, 1.0]``.
    """
    import cv2 as cv

    if not 0.0 <= alpha <= 1.0:
        msg = f"alpha must be in [0.0, 1.0], got {alpha}"
        raise ValueError(msg)

    mask_array = np.asarray(mask)
    if mask_array.dtype == np.bool_:
        mask_array = mask_array.astype(np.uint8) * 255
    if image.dtype != np.uint8:
        scale = 255.0 if float(image.max()) <= 1.0 else 1.0
        image = np.clip(np.rint(image * scale), 0, 255).astype(np.uint8)
    if mask_array.ndim != image.ndim:
        mask_array = np.dstack([mask_array] * image.shape[-1])
    return cv.addWeighted(image, 1 - alpha, mask_array, alpha, 0)


def replace_color(
    image: np.ndarray, old_color: tuple[int, ...], new_color: tuple[int, ...]
) -> np.ndarray:
    """Replace every pixel matching ``old_color`` exactly with ``new_color``.

    Args:
        image: A ``(H, W, C)`` array.
        old_color: A length-``C`` colour to match exactly.
        new_color: The replacement colour, also length ``C``.

    Returns:
        A copy of ``image`` with matching pixels replaced.

    Raises:
        ValueError: If ``old_color`` and ``new_color`` have different lengths.
    """
    if len(old_color) != len(new_color):
        msg = "old_color and new_color must have the same length"
        raise ValueError(msg)
    result = image.copy()
    matches = np.all(result == np.asarray(old_color), axis=-1)
    result[matches] = new_color
    return result
