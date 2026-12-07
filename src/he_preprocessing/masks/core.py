"""Basic mask operations."""

import logging
import time

import numpy as np

logger = logging.getLogger(__name__)


def mask_rgb(
    rgb: np.ndarray,
    mask: np.ndarray,
    background: int | float | list | tuple | None = None,
) -> np.ndarray:
    """
    Apply a mask to a 3-channel RGB image and output the result.

    Args:
        rgb: RGB image as a NumPy array. It is not modified.
        mask: An image mask whose nonzero values select pixels or channels.
        background: background color to apply; if none, then it applies the
            mask's default. With a 3-channel mask, each channel's background
            value is applied where that channel of the mask is False.
    Returns:
        New NumPy array representing an RGB image with mask applied.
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
    Apply a binary (T/F, 1/0) mask to a 1-channel grayscale image and output the result.

    Args:
        gray: Grayscale image as a NumPy array.
        mask: An image mask to determine which pixels in the original image
            should be displayed.
    Returns:
        NumPy array representing an RGB image with mask applied.
    """
    result = gray * mask
    return result


def uint8_to_bool(np_img: np.ndarray) -> np.ndarray:
    """
    Convert NumPy array of uint8 (255,0) values to bool (True,False) values
    Args:
      np_img: Binary image as NumPy rray of uint8 (255,0) values.
    Returns:
      NumPy array of bool (True,False) values.
    """
    result = (np_img / 255).astype(bool)
    return result


def mask_percent(np_img: np.ndarray, debug: bool = False) -> float:
    """
    Determine the percentage of a NumPy array that is masked (how many of the
    values are 0 values). Integer channels are summed without overflow.

    Args:
      np_img: Image as a NumPy array.
      debug: Show debug info if True.
    Returns:
      The percentage of the NumPy array that is masked.
    """
    if debug:
        start = time.perf_counter()
    if (len(np_img.shape) == 3) and (np_img.shape[2] == 3):
        if np.issubdtype(np_img.dtype, np.integer):
            np_img = np_img.astype(np.int64)
        np_sum = np_img[:, :, 0] + np_img[:, :, 1] + np_img[:, :, 2]
        mask_percentage = float(100 - np.count_nonzero(np_sum) / np_sum.size * 100)
    else:
        mask_percentage = float(100 - np.count_nonzero(np_img) / np_img.size * 100)
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug("Mask Percentage: %s (%.3f s)", mask_percentage, elapsed)
    return mask_percentage
