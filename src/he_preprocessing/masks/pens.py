"""Pen-mark mask filters (red, green and blue pens)."""

import logging

import numpy as np

from he_preprocessing.masks.color import filter_blue, filter_green, filter_red

logger = logging.getLogger(__name__)


def filter_red_pen(rgb: np.ndarray, output_type: str = "bool") -> np.ndarray:
    """
    Create a mask that filters out red pen marks.

    It combines `filter_red` for several fixed threshold sets. A pixel is filtered
    out (False) if at least one set matches it, and kept (True) otherwise.

    Args:
      rgb: RGB image of shape (H, W, 3) with values 0 to 255.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is not pen.
    """
    result = (
        filter_red(
            rgb,
            red_lower_thresh=150,
            green_upper_thresh=80,
            blue_upper_thresh=90,
        )
        & filter_red(
            rgb,
            red_lower_thresh=110,
            green_upper_thresh=20,
            blue_upper_thresh=30,
        )
        & filter_red(
            rgb,
            red_lower_thresh=185,
            green_upper_thresh=65,
            blue_upper_thresh=105,
        )
        & filter_red(
            rgb,
            red_lower_thresh=195,
            green_upper_thresh=85,
            blue_upper_thresh=125,
        )
        & filter_red(
            rgb,
            red_lower_thresh=220,
            green_upper_thresh=115,
            blue_upper_thresh=145,
        )
        & filter_red(
            rgb,
            red_lower_thresh=125,
            green_upper_thresh=40,
            blue_upper_thresh=70,
        )
        & filter_red(
            rgb,
            red_lower_thresh=200,
            green_upper_thresh=120,
            blue_upper_thresh=150,
        )
        & filter_red(
            rgb,
            red_lower_thresh=100,
            green_upper_thresh=50,
            blue_upper_thresh=65,
        )
        & filter_red(
            rgb,
            red_lower_thresh=85,
            green_upper_thresh=25,
            blue_upper_thresh=45,
        )
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    return result


def filter_green_pen(rgb: np.ndarray, output_type: str = "bool") -> np.ndarray:
    """
    Create a mask that filters out green pen marks.

    It combines `filter_green` for several fixed threshold sets. A pixel is filtered
    out (False) if at least one set matches it, and kept (True) otherwise.

    Args:
      rgb: RGB image of shape (H, W, 3) with values 0 to 255.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is not pen.
    """
    result = (
        filter_green(
            rgb,
            red_upper_thresh=150,
            green_lower_thresh=160,
            blue_lower_thresh=140,
        )
        & filter_green(
            rgb,
            red_upper_thresh=70,
            green_lower_thresh=110,
            blue_lower_thresh=110,
        )
        & filter_green(
            rgb,
            red_upper_thresh=45,
            green_lower_thresh=115,
            blue_lower_thresh=100,
        )
        & filter_green(
            rgb,
            red_upper_thresh=30,
            green_lower_thresh=75,
            blue_lower_thresh=60,
        )
        & filter_green(
            rgb,
            red_upper_thresh=195,
            green_lower_thresh=220,
            blue_lower_thresh=210,
        )
        & filter_green(
            rgb,
            red_upper_thresh=225,
            green_lower_thresh=230,
            blue_lower_thresh=225,
        )
        & filter_green(
            rgb,
            red_upper_thresh=170,
            green_lower_thresh=210,
            blue_lower_thresh=200,
        )
        & filter_green(
            rgb,
            red_upper_thresh=20,
            green_lower_thresh=30,
            blue_lower_thresh=20,
        )
        & filter_green(
            rgb,
            red_upper_thresh=50,
            green_lower_thresh=60,
            blue_lower_thresh=40,
        )
        & filter_green(
            rgb,
            red_upper_thresh=30,
            green_lower_thresh=50,
            blue_lower_thresh=35,
        )
        & filter_green(
            rgb,
            red_upper_thresh=65,
            green_lower_thresh=70,
            blue_lower_thresh=60,
        )
        & filter_green(
            rgb,
            red_upper_thresh=100,
            green_lower_thresh=110,
            blue_lower_thresh=105,
        )
        & filter_green(
            rgb,
            red_upper_thresh=165,
            green_lower_thresh=180,
            blue_lower_thresh=180,
        )
        & filter_green(
            rgb,
            red_upper_thresh=140,
            green_lower_thresh=140,
            blue_lower_thresh=150,
        )
        & filter_green(
            rgb,
            red_upper_thresh=185,
            green_lower_thresh=195,
            blue_lower_thresh=195,
        )
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    return result


def filter_blue_pen(rgb: np.ndarray, output_type: str = "bool") -> np.ndarray:
    """
    Create a mask that filters out blue pen marks.

    It combines `filter_blue` for several fixed threshold sets. A pixel is filtered
    out (False) if at least one set matches it, and kept (True) otherwise.

    Args:
      rgb: RGB image of shape (H, W, 3) with values 0 to 255.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the pixel is not pen.
    """
    result = (
        filter_blue(
            rgb,
            red_upper_thresh=60,
            green_upper_thresh=120,
            blue_lower_thresh=190,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=120,
            green_upper_thresh=170,
            blue_lower_thresh=200,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=175,
            green_upper_thresh=210,
            blue_lower_thresh=230,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=145,
            green_upper_thresh=180,
            blue_lower_thresh=210,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=37,
            green_upper_thresh=95,
            blue_lower_thresh=160,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=30,
            green_upper_thresh=65,
            blue_lower_thresh=130,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=130,
            green_upper_thresh=155,
            blue_lower_thresh=180,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=40,
            green_upper_thresh=35,
            blue_lower_thresh=85,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=30,
            green_upper_thresh=20,
            blue_lower_thresh=65,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=90,
            green_upper_thresh=90,
            blue_lower_thresh=140,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=60,
            green_upper_thresh=60,
            blue_lower_thresh=120,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=110,
            green_upper_thresh=110,
            blue_lower_thresh=175,
        )
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    return result
