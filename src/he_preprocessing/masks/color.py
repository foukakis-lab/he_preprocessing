"""Color-based mask filters."""

import logging
import math

import numpy as np

from he_preprocessing.masks.core import mask_percent

logger = logging.getLogger(__name__)


def filter_green_channel(
    np_img: np.ndarray,
    green_thresh: int = 200,
    avoid_overmask: bool = True,
    overmask_thresh: float = 90,
    output_type: str = "bool",
) -> np.ndarray:
    """
    Create a mask that filters out pixels with a high green channel value.

    Hematoxylin and eosin are purple and pink, with little green, while the bright
    background has a high green value. A pixel is kept (True) if its green value g
    satisfies 0 < g < `green_thresh`. So pixels with g >= `green_thresh`, and pixels
    with g equal to 0, are filtered out (False).

    Overmasking: if `avoid_overmask` is True, the percentage of filtered out pixels
    is at least `overmask_thresh`, and `green_thresh` is below 255, the threshold is
    raised halfway to 255 (rounded up) and the filter runs again. This repeats until
    the percentage is low enough or the threshold reaches 255. The limit is thus not
    guaranteed: pixels with g equal to 255 or 0 are always filtered out. An image of
    plain light background can end up fully kept.

    Args:
      np_img: RGB image of shape (H, W, 3) with values 0 to 255.
      green_thresh: Green values at or above this are filtered out (0 to 255).
      avoid_overmask: Whether to raise the threshold when too much is filtered out.
      overmask_thresh: Percentage (0-100) of filtered out pixels that triggers the
        retry.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is kept.
    """

    g = np_img[:, :, 1]
    gr_ch_mask = (g < green_thresh) & (g > 0)
    mask_percentage = mask_percent(gr_ch_mask)
    if (
        (mask_percentage >= overmask_thresh)
        and (green_thresh < 255)
        and (avoid_overmask is True)
    ):
        new_green_thresh = math.ceil((255 - green_thresh) / 2 + green_thresh)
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

    return np_img


def filter_red(
    rgb: np.ndarray,
    red_lower_thresh: int,
    green_upper_thresh: int,
    blue_upper_thresh: int,
    output_type: str = "bool",
) -> np.ndarray:
    """
    Create a mask that filters out reddish pixels.

    A pixel is filtered out (False) if red > `red_lower_thresh`,
    green < `green_upper_thresh` and blue < `blue_upper_thresh` all hold.
    All other pixels are kept (True).

    Args:
      rgb: RGB image of shape (H, W, 3) with values 0 to 255.
      red_lower_thresh: Red values above this count as reddish.
      green_upper_thresh: Green values below this count as reddish.
      blue_upper_thresh: Blue values below this count as reddish.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is kept.
    """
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
    return result


def filter_green(
    rgb: np.ndarray,
    red_upper_thresh: int,
    green_lower_thresh: int,
    blue_lower_thresh: int,
    output_type: str = "bool",
) -> np.ndarray:
    """
    Create a mask that filters out greenish pixels.

    A pixel is filtered out (False) if red < `red_upper_thresh`,
    green > `green_lower_thresh` and blue > `blue_lower_thresh` all hold.
    All other pixels are kept (True).

    Args:
      rgb: RGB image of shape (H, W, 3) with values 0 to 255.
      red_upper_thresh: Red values below this count as greenish.
      green_lower_thresh: Green values above this count as greenish.
      blue_lower_thresh: Blue values above this count as greenish. It is a lower
        limit because in green ink the green and blue channels change together.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is kept.
    """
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
    return result


def filter_blue(
    rgb: np.ndarray,
    red_upper_thresh: int,
    green_upper_thresh: int,
    blue_lower_thresh: int,
    output_type: str = "bool",
) -> np.ndarray:
    """
    Create a mask that filters out bluish pixels.

    A pixel is filtered out (False) if red < `red_upper_thresh`,
    green < `green_upper_thresh` and blue > `blue_lower_thresh` all hold.
    All other pixels are kept (True).

    Args:
      rgb: RGB image of shape (H, W, 3) with values 0 to 255.
      red_upper_thresh: Red values below this count as bluish.
      green_upper_thresh: Green values below this count as bluish.
      blue_lower_thresh: Blue values above this count as bluish.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is kept.
    """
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
    return result


def filter_grays(
    rgb: np.ndarray,
    tolerance: int = 15,
    output_type: str = "bool",
) -> np.ndarray:
    """
    Create a mask that filters out gray pixels, including black and white.

    A pixel is filtered out (False) if the absolute differences red-green, red-blue
    and green-blue are all at most `tolerance`. All other pixels are kept (True).

    Args:
      rgb: RGB image of shape (H, W, 3) with values 0 to 255.
      tolerance: Largest channel difference that still counts as gray.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is kept.
    """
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
    return result
