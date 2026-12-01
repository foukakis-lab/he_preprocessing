"""Colour-based mask filters."""

import logging
import math
import time

import numpy as np

from he_preprocessing.masks.core import mask_percent

logger = logging.getLogger(__name__)


def filter_green_channel(
    np_img: np.ndarray,
    green_thresh: int = 200,
    avoid_overmask: bool = True,
    overmask_thresh: float = 90,
    output_type: str = "bool",
    debug: bool = False,
) -> np.ndarray:
    """
    Create a mask to filter out pixels with a green channel value greater than a
    particular threshold, since hematoxylin and eosin are purplish and pinkish,
    which do not have much green to them.
    Args:
      np_img: RGB image as a NumPy array.
      green_thresh: Green channel threshold value (0 to 255). If value is greater
        than green_thresh, mask out pixel.
      avoid_overmask: If True, avoid masking above the overmask_thresh percentage.
      overmask_thresh: If avoid_overmask is True, avoid masking above this
        threshold percentage value.
      output_type: Type of array to return (bool, float, or uint8). The overmask
        retry returns a bool mask, and output_type is applied once at the end.
      debug: Show debug info if True.
    Returns:
      NumPy array representing a mask where pixels above a particular green channel
      threshold have been masked out.
    """
    if debug:
        start = time.perf_counter()

    g = np_img[:, :, 1]
    gr_ch_mask = (g < green_thresh) & (g > 0)
    mask_percentage = mask_percent(gr_ch_mask)
    if (
        (mask_percentage >= overmask_thresh)
        and (green_thresh < 255)
        and (avoid_overmask is True)
    ):
        new_green_thresh = math.ceil((255 - green_thresh) / 2 + green_thresh)
        if debug:
            logger.debug(
                "Mask percentage %3.2f%% >= overmask threshold %3.2f%% for Remove "
                "Green Channel green_thresh=%d, so try %d",
                mask_percentage,
                overmask_thresh,
                green_thresh,
                new_green_thresh,
            )
        gr_ch_mask = filter_green_channel(
            np_img, new_green_thresh, avoid_overmask, overmask_thresh, "bool"
        )
    np_img = gr_ch_mask

    if output_type == "bool":
        pass
    elif output_type == "float":
        np_img = np_img.astype(float)
    else:
        np_img = np_img.astype("uint8") * 255

    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Green Channel: shape=%s dtype=%s (%.3f s)",
            np_img.shape,
            np_img.dtype,
            elapsed,
        )
    return np_img


def filter_red(
    rgb: np.ndarray,
    red_lower_thresh: int,
    green_upper_thresh: int,
    blue_upper_thresh: int,
    output_type: str = "bool",
    debug: bool = False,
) -> np.ndarray:
    """
    Create a mask to filter out reddish colors, where the mask is based on a pixel
    being above a red channel threshold value, below a green channel threshold
    value, and below a blue channel threshold value.
    Args:
      rgb: RGB image as a NumPy array.
      red_lower_thresh: Red channel lower threshold value.
      green_upper_thresh: Green channel upper threshold value.
      blue_upper_thresh: Blue channel upper threshold value.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array representing the mask.
    """
    if debug:
        start = time.perf_counter()
    r = rgb[:, :, 0] > red_lower_thresh
    g = rgb[:, :, 1] < green_upper_thresh
    b = rgb[:, :, 2] < blue_upper_thresh
    result = ~(r & g & b)
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Red: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result


def filter_green(
    rgb: np.ndarray,
    red_upper_thresh: int,
    green_lower_thresh: int,
    blue_lower_thresh: int,
    output_type: str = "bool",
    debug: bool = False,
) -> np.ndarray:
    """
    Create a mask to filter out greenish colors, where the mask is based on a pixel
    being below a red channel threshold value, above a green channel threshold
    value, and above a blue channel threshold value.
    Note that for the green ink, the green and blue channels tend to track together,
    so we use a blue channel lower threshold value rather than a blue channel upper
    threshold value.
    Args:
      rgb: RGB image as a NumPy array.
      red_upper_thresh: Red channel upper threshold value.
      green_lower_thresh: Green channel lower threshold value.
      blue_lower_thresh: Blue channel lower threshold value.
      output_type: Type of array to return (bool, float, or uint8).
      debug: If True, display NumPy array info and filter time.
    Returns:
      NumPy array representing the mask.
    """
    if debug:
        start = time.perf_counter()
    r = rgb[:, :, 0] < red_upper_thresh
    g = rgb[:, :, 1] > green_lower_thresh
    b = rgb[:, :, 2] > blue_lower_thresh
    result = ~(r & g & b)
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Green: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result


def filter_blue(
    rgb: np.ndarray,
    red_upper_thresh: int,
    green_upper_thresh: int,
    blue_lower_thresh: int,
    output_type: str = "bool",
    debug: bool = False,
) -> np.ndarray:
    """
    Create a mask to filter out blueish colors, where the mask is based on a pixel
    being below a red channel threshold value, below a green channel threshold
    value, and above a blue channel threshold value.
    Args:
      rgb: RGB image as a NumPy array.
      red_upper_thresh: Red channel upper threshold value.
      green_upper_thresh: Green channel upper threshold value.
      blue_lower_thresh: Blue channel lower threshold value.
      output_type: Type of array to return (bool, float, or uint8).
      debug: If True, display NumPy array info and filter time.
    Returns:
      NumPy array representing the mask.
    """
    if debug:
        start = time.perf_counter()
    r = rgb[:, :, 0] < red_upper_thresh
    g = rgb[:, :, 1] < green_upper_thresh
    b = rgb[:, :, 2] > blue_lower_thresh
    result = ~(r & g & b)
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Blue: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result


def filter_grays(
    rgb: np.ndarray,
    tolerance: int = 15,
    output_type: str = "bool",
    debug: bool = False,
) -> np.ndarray:
    """
    Create a mask to filter out pixels where the red, green, and blue channel values
    are similar.
    Args:
      rgb: RGB image as a NumPy array.
      tolerance: Tolerance value to determine how similar the values must be in
        order to be filtered out
      output_type: Type of array to eturn (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array representing a mask where pixels with similar red, green, and blue
      values have been masked out.
    """
    if debug:
        start = time.perf_counter()
    (h, w, c) = rgb.shape

    rgb = rgb.astype(np.int64)
    rg_diff = abs(rgb[:, :, 0] - rgb[:, :, 1]) <= tolerance
    rb_diff = abs(rgb[:, :, 0] - rgb[:, :, 2]) <= tolerance
    gb_diff = abs(rgb[:, :, 1] - rgb[:, :, 2]) <= tolerance
    result = ~(rg_diff & rb_diff & gb_diff)

    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Grays: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result
