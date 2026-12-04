"""Image geometry helpers: resizing, padding, tiling, mosaics and type checks."""

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image


def resize_img(
    img: Image.Image | np.ndarray, shape: tuple[int, int]
) -> Image.Image | np.ndarray:
    """
    Resize an image according to its type.
    A PIL image returns a PIL image; an ndarray returns an ndarray.
    Args:
        img: PIL Image object or NumPy array
        shape: target shape (width, height)
    Returns:
        resized image of the same kind as the input
    """
    if isinstance(img, Image.Image):
        return resize_pil(img, shape)
    return resize_np(img, shape)


def resize_pil(img: Image.Image, shape: tuple[int, int]) -> Image.Image:
    """
    Resize a PIL image to shape.
    Args:
        img: PIL Image object
        shape: target shape
    Returns:
        resized PIL image object
    """
    return img.resize(shape, Image.Resampling.BILINEAR)


def resize_np(img_np: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """
    Resize a NumPy array to shape
    Args:
        img_np: NumPy array
        shape: target shape
    Returns:
        resized image array
    """
    pil_img = Image.fromarray(img_np)
    img = pil_img.resize(shape, Image.Resampling.BILINEAR)
    return np.array(img)


def resize_max_size(img: np.ndarray, max_size: int) -> np.ndarray:
    scale = max_size / max(img.shape[:2])
    width = int(img.shape[1] * scale)
    height = int(img.shape[0] * scale)
    dim = (width, height)
    return resize_np(img, dim)


def replace_pixels(
    np_img: np.ndarray, old_color: list[int], new_color: list[int]
) -> np.ndarray:
    """
    Replace old_color pixels with new color.
    Works on a copy; np_img is not changed (it may be read-only).
    Args:
        np_img: Image as NumPy array.
        old_color: old color list with 2 or 3 elements
        new_color: new color list with 2 or 3 elements
    Returns:
        Copy of the image with the replaced pixels.
    """
    assert len(old_color) == len(new_color) and len(old_color) in [2, 3]
    out = np_img.copy()
    indices = np.where(np.all(out == old_color, axis=-1))
    out[indices] = new_color
    return out


def pad_image(np_img: np.ndarray, size: int, value: int = 230) -> np.ndarray:
    """
    Pad image to (size,size,-1)
    Args:
      np_img: Image as NumPy array.
      size: Size to pad image to.
      value: constant value to pad with.
    """
    width = np_img.shape[0]
    height = np_img.shape[1]
    padding_x = size - width
    assert padding_x >= 0
    padding_y = size - height
    assert padding_y >= 0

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
    """
    Is I an image.
    """
    if not isinstance(I, np.ndarray):
        return False
    if not I.ndim == 3:
        return False
    return True


def is_uint8_image(I: Any) -> bool:  # noqa: E741
    """
    Is I a uint8 image.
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
    """
    Create tiles from np_array
    Args:
        image: the image array with shape (height, width, channels)
        mask: the mask array with shape (height, width, channels)
    Returns:
        cropped_images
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
    """
    Create mosaic image from array of images
    Args:
        array: the image array with shape (num_of_images, height, width, channels)
        ncols: number of columns for the mosaic
    Returns:
        mosaic image
    """
    nindex, height, width, channels = array.shape
    nrows = nindex // ncols
    assert nindex == nrows * ncols
    # want result.shape = (height*nrows, width*ncols, channels)
    result = (
        array.reshape(nrows, ncols, height, width, channels)
        .swapaxes(1, 2)
        .reshape(height * nrows, width * ncols, channels)
    )

    return result


def build_stack(tup: tuple[np.ndarray, ...]) -> np.ndarray:
    """
    Build a stack of images from a tuple of images
    :param tup:
    :return:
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


def draw_tiles(
    image: np.ndarray,
    tile_size: int = 128,
    tissue_threshold: float = 0.5,
    thickness: int = 3,
    color: tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    """
    Function to draw tiles in an image
    Draws into ``image`` in place and returns it (S26 changes this).
    Args:
        image: Image numpy array
        tile_size: Size of a tile
        tissue_threshold: Threshold under which a tile is discarded as it
            doesn't contain enough tissue
        thickness: thickness of the tile contour
    Return:
        Image with tile contours
    """
    # Function-local import: tissue imports this module (pad_image).
    from he_preprocessing.tissue import keep_tile

    size = image.shape[:2]
    _img = image.copy()

    # get current x, y
    x = size[0]
    y = size[1]

    left = 0
    for _m in range(math.ceil(x / tile_size)):
        upper = 0
        for _n in range(math.ceil(y / tile_size)):
            right = left + tile_size
            lower = upper + tile_size

            left_chk = min(max(left, 0), x)
            upper_chk = min(max(upper, 0), y)
            right_chk = min(right, x)
            lower_chk = min(lower, y)

            subImg = _img[left_chk:right_chk, upper_chk:lower_chk, :]

            if subImg.shape[0] <= 0 or subImg.shape[1] <= 0:
                continue

            if keep_tile(np.array(subImg), tile_size, tissue_threshold, pad=False):
                image = cv2.rectangle(
                    image,
                    (upper_chk, left_chk),
                    (lower_chk, right_chk),
                    color,
                    thickness,
                )

            upper += tile_size
        left += tile_size

    return image
