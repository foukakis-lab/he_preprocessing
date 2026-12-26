"""Resizing, padding, tiling, mosaics, pixel replacement and image type checks."""

import math
from typing import Any

import numpy as np
from PIL import Image


def resize_img(
    img: Image.Image | np.ndarray, shape: tuple[int, int]
) -> Image.Image | np.ndarray:
    """Resize a PIL image or a NumPy array with bilinear interpolation.

    Boolean and palette images are resized with nearest-neighbor interpolation
    instead.

    Args:
      img: PIL image, or array of a type that `resize_np` supports.
      shape: Target size as (width, height), in pixels.
    Returns:
      The resized image, of the same kind as the input (PIL image or array).
    """
    if isinstance(img, Image.Image):
        return resize_pil(img, shape)
    return resize_np(img, shape)


def resize_pil(img: Image.Image, shape: tuple[int, int]) -> Image.Image:
    """Resize a PIL image with bilinear interpolation.

    Boolean and palette images (modes "1" and "P") are resized with nearest-neighbor
    interpolation instead.

    Args:
      img: PIL image.
      shape: Target size as (width, height), in pixels.
    Returns:
      A new, resized PIL image.
    """
    return img.resize(shape, Image.Resampling.BILINEAR)


def resize_np(img_np: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize an image array with bilinear interpolation.

    The array is converted to a PIL image and back, so only types that PIL supports
    work, for example uint8 (H, W), (H, W, 3) and (H, W, 4). (H, W, 1) arrays and
    float color images raise a TypeError. Boolean arrays are resized with
    nearest-neighbor interpolation instead.

    Args:
      img_np: Image array.
      shape: Target size as (width, height), in pixels.
    Returns:
      The resized array, of size (height, width) plus the channels of the input. The
      dtype is kept for uint8, uint16, int32, float32 and boolean arrays. float64
      input gives float32, and int16 or uint32 input gives int32.
    """
    pil_img = Image.fromarray(img_np)
    img = pil_img.resize(shape, Image.Resampling.BILINEAR)
    return np.array(img)


def resize_max_size(img: np.ndarray, max_size: int) -> np.ndarray:
    """Resize an image array to a given length of its longer side.

    The aspect ratio is kept and smaller images are enlarged. Both sides are
    truncated to whole pixels, so the longer side can be 1 pixel shorter than
    `max_size`.

    Args:
      img: Image array of a type that `resize_np` supports.
      max_size: Target length of the longer side, in pixels.
    Returns:
      The resized array.
    """
    scale = max_size / max(img.shape[:2])
    width = int(img.shape[1] * scale)
    height = int(img.shape[0] * scale)
    dim = (width, height)
    return resize_np(img, dim)


def replace_pixels(
    np_img: np.ndarray, old_color: list[int], new_color: list[int]
) -> np.ndarray:
    """Replace all pixels of one color with another color.

    A pixel is compared along the last axis of the array, so use this for images with
    a channel axis. A pixel is replaced only if all its channels match.

    Args:
      np_img: Image array of shape (H, W, C), with C equal to the length of
        `old_color`. It is not modified and may be read-only.
      old_color: Color to replace, with 2 or 3 values.
      new_color: New color, with as many values as `old_color`.
    Returns:
      A copy of the image with the pixels replaced.
    Raises:
      AssertionError: If the two colors do not have the same length of 2 or 3.
    """
    assert len(old_color) == len(new_color) and len(old_color) in [2, 3]
    out = np_img.copy()
    indices = np.where(np.all(out == old_color, axis=-1))
    out[indices] = new_color
    return out


def pad_image(np_img: np.ndarray, size: int, value: int = 230) -> np.ndarray:
    """Pad an image with a constant value to a square of the given size.

    The image is centered. If the padding is odd, the extra row or column is added at
    the bottom or right. An image that already has the target size is returned as it
    is (the same object, with the same shape).

    Args:
      np_img: Array of shape (H, W), (H, W, 1) or (H, W, 3).
      size: Height and width of the result, in pixels.
      value: Value of the added pixels, the same for every channel.
    Returns:
      Array of shape (size, size, 3) for 3-channel input. When padding is added,
      (H, W) and (H, W, 1) input gives (size, size, 1). The dtype is kept.
    Raises:
      ValueError: If the image is larger than `size` in either dimension.
    """
    width = np_img.shape[0]
    height = np_img.shape[1]
    padding_x = size - width
    padding_y = size - height
    if padding_x < 0 or padding_y < 0:
        raise ValueError(
            f"Image of shape {np_img.shape[:2]} is larger than size {size}"
        )

    if padding_y == 0 and padding_x == 0:
        return np_img

    padding_x1 = np.floor(padding_x / 2).astype(int)
    padding_x2 = np.ceil(padding_x / 2).astype(int)

    padding_y1 = np.floor(padding_y / 2).astype(int)
    padding_y2 = np.ceil(padding_y / 2).astype(int)

    if len(np_img.shape) == 3 and np_img.shape[-1] == 3:
        padded_img = np.pad(
            np_img,
            ((padding_x1, padding_x2), (padding_y1, padding_y2), (0, 0)),
            "constant",
            constant_values=value,
        )
    else:
        if len(np_img.shape) == 3 and np_img.shape[-1] == 1:
            np_img = np.squeeze(np_img, axis=-1)
        padded_img = np.pad(
            np_img,
            ((padding_x1, padding_x2), (padding_y1, padding_y2)),
            "constant",
            constant_values=value,
        )
        padded_img = np.expand_dims(padded_img, axis=-1)

    return padded_img


def is_image(I: Any) -> bool:  # noqa: E741
    """Check if an object is a 3-dimensional NumPy array.

    The number of channels and the dtype are not checked. A 2-dimensional gray image
    gives False.

    Args:
      I: Any object.
    Returns:
      True if `I` is a NumPy array with 3 dimensions.
    """
    if not isinstance(I, np.ndarray):
        return False
    if not I.ndim == 3:
        return False
    return True


def is_uint8_image(I: Any) -> bool:  # noqa: E741
    """Check if an object is a 3-dimensional uint8 NumPy array.

    Args:
      I: Any object.
    Returns:
      True if `is_image` is True for `I` and its dtype is uint8.
    """
    if not is_image(I):
        return False
    if I.dtype != np.uint8:
        return False
    return True


def tile_image(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    tile_size: int = 512,
    offset: int = 512,
) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray]]:
    """Cut an image, and optionally its mask, into square tiles.

    Tiles start every `offset` pixels, row by row from the top left. Tiles at the
    right and bottom edges are smaller than `tile_size` when the image ends there.
    No tile is padded or dropped. With `offset` smaller than `tile_size` the tiles
    overlap. The tiles are views of the input arrays, not copies.

    Args:
      image: Array of shape (H, W) or (H, W, C).
      mask: Array with the same height and width as `image`, cut in the same way.
      tile_size: Height and width of a tile, in pixels.
      offset: Distance between the start of two tiles, in pixels, in both directions.
    Returns:
      A list of image tiles. If `mask` is given, a tuple of two lists: the image
      tiles and the mask tiles.
    """
    img_shape = image.shape
    tile_hw = (tile_size, tile_size)
    step = (offset, offset)
    cropped_images = []
    cropped_masks = []

    for i in range(int(math.ceil(img_shape[0] / (step[1] * 1.0)))):
        for j in range(int(math.ceil(img_shape[1] / (step[0] * 1.0)))):
            cropped_images.append(
                image[
                    step[1] * i : min(step[1] * i + tile_hw[1], img_shape[0]),
                    step[0] * j : min(step[0] * j + tile_hw[0], img_shape[1]),
                ]
            )

            if mask is not None:
                cropped_masks.append(
                    mask[
                        step[1] * i : min(step[1] * i + tile_hw[1], img_shape[0]),
                        step[0] * j : min(step[0] * j + tile_hw[0], img_shape[1]),
                    ]
                )

    if mask is not None:
        return cropped_images, cropped_masks
    else:
        return cropped_images


def create_mosaic(array: np.ndarray, ncols: int = 10) -> np.ndarray:
    """Arrange a batch of images in a grid, row by row.

    Args:
      array: Array of shape (N, height, width, channels).
      ncols: Number of images in each row. `N` must be a multiple of it.
    Returns:
      Array of shape (height * N / ncols, width * ncols, channels) with the same
      dtype.
    Raises:
      ValueError: If the number of images is not a multiple of `ncols`.
    """
    nindex, height, width, channels = array.shape
    nrows = nindex // ncols
    if nindex != nrows * ncols:
        raise ValueError(f"{nindex} images are not divisible into {ncols} columns")
    # want result.shape = (height*nrows, width*ncols, channels)
    result = (
        array.reshape(nrows, ncols, height, width, channels)
        .swapaxes(1, 2)
        .reshape(height * nrows, width * ncols, channels)
    )

    return result


def build_stack(tup: tuple[np.ndarray, ...]) -> np.ndarray:
    """Stack a tuple of images of the same shape into one array.

    Args:
      tup: Images, all of shape (H, W) or all of shape (H, W, C). Must not be empty.
    Returns:
      float64 array of shape (N, H, W) or (N, H, W, C). The values are not rescaled.
    """
    N = len(tup)
    if len(tup[0].shape) == 3:
        h, w, c = tup[0].shape
        stack = np.zeros((N, h, w, c))
    if len(tup[0].shape) == 2:
        h, w = tup[0].shape
        stack = np.zeros((N, h, w))
    for i in range(N):
        stack[i] = tup[i]
    return stack
