"""Pen-mark mask filters (red, green and blue pens)."""

import logging
import time

import numpy as np

from he_preprocessing.masks.color import filter_blue, filter_green, filter_red

logger = logging.getLogger(__name__)


def filter_red_pen(
    rgb: np.ndarray, output_type: str = "bool", debug: bool = False
) -> np.ndarray:
    """
    Create a mask to filter out red pen marks from a slide.
    Args:
      rgb: RGB image as a NumPy array.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array representing the mask.
    """
    if debug:
        start = time.perf_counter()
    result = (
        filter_red(
            rgb,
            red_lower_thresh=150,
            green_upper_thresh=80,
            blue_upper_thresh=90,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=110,
            green_upper_thresh=20,
            blue_upper_thresh=30,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=185,
            green_upper_thresh=65,
            blue_upper_thresh=105,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=195,
            green_upper_thresh=85,
            blue_upper_thresh=125,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=220,
            green_upper_thresh=115,
            blue_upper_thresh=145,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=125,
            green_upper_thresh=40,
            blue_upper_thresh=70,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=200,
            green_upper_thresh=120,
            blue_upper_thresh=150,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=100,
            green_upper_thresh=50,
            blue_upper_thresh=65,
            debug=debug,
        )
        & filter_red(
            rgb,
            red_lower_thresh=85,
            green_upper_thresh=25,
            blue_upper_thresh=45,
            debug=debug,
        )
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Red Pen: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result


def filter_green_pen(
    rgb: np.ndarray, output_type: str = "bool", debug: bool = False
) -> np.ndarray:
    """
    Create a mask to filter out green pen marks from a slide.
    Args:
      rgb: RGB image as a NumPy array.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array representing the mask.
    """
    if debug:
        start = time.perf_counter()
    result = (
        filter_green(
            rgb,
            red_upper_thresh=150,
            green_lower_thresh=160,
            blue_lower_thresh=140,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=70,
            green_lower_thresh=110,
            blue_lower_thresh=110,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=45,
            green_lower_thresh=115,
            blue_lower_thresh=100,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=30,
            green_lower_thresh=75,
            blue_lower_thresh=60,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=195,
            green_lower_thresh=220,
            blue_lower_thresh=210,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=225,
            green_lower_thresh=230,
            blue_lower_thresh=225,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=170,
            green_lower_thresh=210,
            blue_lower_thresh=200,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=10,
            green_lower_thresh=10,
            blue_lower_thresh=0,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=20,
            green_lower_thresh=30,
            blue_lower_thresh=20,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=50,
            green_lower_thresh=60,
            blue_lower_thresh=40,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=30,
            green_lower_thresh=50,
            blue_lower_thresh=35,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=65,
            green_lower_thresh=70,
            blue_lower_thresh=60,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=100,
            green_lower_thresh=110,
            blue_lower_thresh=105,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=165,
            green_lower_thresh=180,
            blue_lower_thresh=180,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=140,
            green_lower_thresh=140,
            blue_lower_thresh=150,
            debug=debug,
        )
        & filter_green(
            rgb,
            red_upper_thresh=185,
            green_lower_thresh=195,
            blue_lower_thresh=195,
            debug=debug,
        )
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Green Pen: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result


def filter_blue_pen(
    rgb: np.ndarray, output_type: str = "bool", debug: bool = False
) -> np.ndarray:
    """
    Create a mask to filter out blue pen marks from a slide.
    Args:
      rgb: RGB image as a NumPy array.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array representing the mask.
    """
    if debug:
        start = time.perf_counter()
    result = (
        filter_blue(
            rgb,
            red_upper_thresh=60,
            green_upper_thresh=120,
            blue_lower_thresh=190,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=120,
            green_upper_thresh=170,
            blue_lower_thresh=200,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=175,
            green_upper_thresh=210,
            blue_lower_thresh=230,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=145,
            green_upper_thresh=180,
            blue_lower_thresh=210,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=37,
            green_upper_thresh=95,
            blue_lower_thresh=160,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=30,
            green_upper_thresh=65,
            blue_lower_thresh=130,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=130,
            green_upper_thresh=155,
            blue_lower_thresh=180,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=40,
            green_upper_thresh=35,
            blue_lower_thresh=85,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=30,
            green_upper_thresh=20,
            blue_lower_thresh=65,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=90,
            green_upper_thresh=90,
            blue_lower_thresh=140,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=60,
            green_upper_thresh=60,
            blue_lower_thresh=120,
            debug=debug,
        )
        & filter_blue(
            rgb,
            red_upper_thresh=110,
            green_upper_thresh=110,
            blue_lower_thresh=175,
            debug=debug,
        )
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Filter Blue Pen: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result
