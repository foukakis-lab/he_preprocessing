"""Basic mask operations."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def mask_rgb(
    rgb: np.ndarray,
    mask: np.ndarray,
    background: int | float | list | tuple | None = None,
) -> np.ndarray:
    """
    Apply a mask to a 3-channel RGB image and return the result.

    Pixels (or channels) where `mask` is nonzero are kept. The others become black,
    or the `background` color.

    Args:
      rgb: RGB image of shape (H, W, 3). It is not modified.
      mask: Mask of shape (H, W) or (H, W, 3); nonzero or True means keep. A mask
        of shape (H, W, 1) works only without a `background`.
      background: Value for the filtered out pixels: one number for all channels,
        or a list or tuple with one value per channel. None, 0 and an empty list
        give black. With a 3-channel mask, each channel's value is applied where
        that channel of the mask is False.
    Returns:
      New array of shape (H, W, 3) with the mask applied. It has the dtype of `rgb`.
    Raises:
      IndexError: If a non-empty `background` list or tuple has fewer than 3 values,
        or if `mask` has shape (H, W, 1) and `background` is a nonzero number or a
        non-empty list or tuple.
    """
    if mask.dtype != np.bool_:
        mask = mask != 0

    if len(mask.shape) < 3 or mask.shape[-1] == 1:
        if background:
            if type(background) not in [list, tuple]:
                background = [background for _ in range(rgb.shape[-1])]
            assert isinstance(background, (list, tuple))
            result = rgb.copy()
            for i in range(rgb.shape[-1]):
                result[~mask, i] = background[i]
        else:
            result = rgb * np.dstack([mask, mask, mask])
    else:
        if background:
            if type(background) not in [list, tuple]:
                background = [background, background, background]
            assert isinstance(background, (list, tuple))
            result = rgb.copy()
            for i in range(rgb.shape[-1]):
                result[~mask[..., i], i] = background[i]
        else:
            result = rgb * mask
    return result


def mask_gray(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Multiply a 1-channel grayscale image by a mask.

    Args:
      gray: Grayscale image of shape (H, W).
      mask: Mask of the same shape, boolean or with values 1 (keep) and 0. Other
        values are not treated as True: they multiply the pixel values, so a 255/0
        mask does not give the original gray levels.
    Returns:
      New array `gray * mask` of shape (H, W), with 0 where the mask is False. The
      dtype follows NumPy multiplication rules.
    """
    result = gray * mask
    return result


def uint8_to_bool(np_img: np.ndarray) -> np.ndarray:
    """
    Convert a mask with values 255 and 0 to a boolean mask.

    Args:
      np_img: Mask array of any shape, normally uint8 with values 255 and 0. Every
        nonzero value becomes True, so boolean and 1/0 masks work too.
    Returns:
      Boolean array of the same shape.
    """
    result = (np_img / 255).astype(bool)
    return result


def mask_percent(np_img: np.ndarray) -> float:
    """
    Return the percentage (0-100) of zero values in an array.

    For a mask, this is the share that is filtered out (False or 0). For an array of
    shape (H, W, 3), it counts the pixels whose three channels sum to zero; integer
    channels are summed without overflow. For any other shape it counts single
    values.

    Args:
      np_img: Mask or image array.
    Returns:
      Percentage of zeros as a float from 0 to 100.
    """
    if (len(np_img.shape) == 3) and (np_img.shape[2] == 3):
        if np.issubdtype(np_img.dtype, np.integer):
            np_img = np_img.astype(np.int64)
        np_sum = np_img[:, :, 0] + np_img[:, :, 1] + np_img[:, :, 2]
        mask_percentage = float(100 - np.count_nonzero(np_sum) / np_sum.size * 100)
    else:
        mask_percentage = float(100 - np.count_nonzero(np_img) / np_img.size * 100)
    return mask_percentage
