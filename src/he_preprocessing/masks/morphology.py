"""Threshold, morphology and segmentation mask filters."""

import logging
import math
import time

import cv2 as cv
import numpy as np
import skimage.color as sk_color
import skimage.feature as sk_feature
import skimage.filters as sk_filters
import skimage.morphology as sk_morphology
import skimage.segmentation as sk_segmentation

from he_preprocessing.color import filter_rgb_to_grayscale
from he_preprocessing.masks.core import mask_percent

logger = logging.getLogger(__name__)


def filter_kmeans_segmentation(
    np_img: np.ndarray,
    compactness: float = 10,
    n_segments: int = 800,
    debug: bool = False,
) -> np.ndarray:
    """
    Use K-means segmentation (color/space proximity) to segment RGB image where
    each segment is colored based on the average color for that segment.
    Args:
      np_img: Binary image as a NumPy array.
      compactness: Color proximity versus space proximity factor.
      n_segments: The number of segments.
      debug: Show debug info if True.
    Returns:
      NumPy array (uint8) representing 3-channel RGB image where each segment has
      been colored based on the average color for that segment.
    """
    if debug:
        start = time.perf_counter()
    labels = sk_segmentation.slic(
        np_img, compactness=compactness, n_segments=n_segments
    )
    result = sk_color.label2rgb(labels, np_img, kind="avg")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "K-Means Segmentation: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result


def filter_threshold(
    np_img: np.ndarray,
    threshold: float,
    output_type: str = "bool",
    debug: bool = False,
) -> np.ndarray:
    """
    Return mask where a pixel has a value if it exceeds the threshold value.
    Args:
      np_img: Binary image as a NumPy array.
      threshold: The threshold value to exceed.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array representing a mask where a pixel has a value (T, 1.0, or 255)
      if the corresponding input array pixel exceeds the threshold value.
    """
    if debug:
        start = time.perf_counter()
    result = np_img > threshold
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Threshold: shape=%s dtype=%s (%.3f s)",
            result.shape,
            result.dtype,
            elapsed,
        )
    return result


def filter_remove_small_objects(
    np_img: np.ndarray,
    min_size: float = 3000,
    avoid_overmask: bool = True,
    overmask_thresh: float = 95,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Filter image to remove small objects (connected components) less than a
    particular minimum size. If avoid_overmask is True, this function can
    recursively call itself with progressively smaller minimum size objects to
    remove to reduce the amount of masking that this filter performs.
    Args:
      np_img: Image as a NumPy array of type bool.
      min_size: Minimum size of small object to remove.
      avoid_overmask: If True, avoid masking above the overmask_thresh percentage.
      overmask_thresh: If avoid_overmask is True, avoid masking above this
        threshold percentage value.
      output_type: Type of array to return (bool, float, or uint8). The
        overmask retry returns a bool mask, so output_type is applied once.
      debug: Show debug info if True.
    Returns:
      NumPy array (bool, float, or uint8).
    """
    if debug:
        start = time.perf_counter()

    rem_sm = np_img.astype(bool)  # make sure mask is boolean
    # old skimage rule: objects smaller than min_size are removed; ceil because
    # the overmask retry halves min_size (e.g. 187.5)
    rem_sm = sk_morphology.remove_small_objects(
        rem_sm, max_size=math.ceil(min_size) - 1
    )
    mask_percentage = mask_percent(rem_sm)
    if (
        (mask_percentage >= overmask_thresh)
        and (min_size >= 1)
        and (avoid_overmask is True)
    ):
        new_min_size = min_size / 2
        logger.debug(
            "Mask percentage %3.2f%% >= overmask threshold %3.2f%% for Remove "
            "Small Objs size %d, so try %d",
            mask_percentage,
            overmask_thresh,
            min_size,
            new_min_size,
        )
        rem_sm = filter_remove_small_objects(
            np_img, new_min_size, avoid_overmask, overmask_thresh, "bool"
        )
    np_img = rem_sm

    if output_type == "bool":
        pass
    elif output_type == "float":
        np_img = np_img.astype(float)
    else:
        np_img = np_img.astype("uint8") * 255

    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Remove Small Objs: shape=%s dtype=%s (%.3f s)",
            np_img.shape,
            np_img.dtype,
            elapsed,
        )
    return np_img


def filter_remove_small_holes(
    np_img: np.ndarray,
    min_size: int = 3000,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Filter image to remove small holes less than a particular size.
    Args:
      np_img: Image as a NumPy array of type bool.
      min_size: Remove small holes below this size.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array (bool, float, or uint8).
    """
    if debug:
        start = time.perf_counter()

    # old skimage rule: holes smaller than min_size are filled (size min_size kept)
    rem_sm = sk_morphology.remove_small_holes(np_img, max_size=math.ceil(min_size) - 1)

    if output_type == "bool":
        pass
    elif output_type == "float":
        rem_sm = rem_sm.astype(float)
    else:
        rem_sm = rem_sm.astype("uint8") * 255

    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Remove Small Holes: shape=%s dtype=%s (%.3f s)",
            rem_sm.shape,
            rem_sm.dtype,
            elapsed,
        )
    return rem_sm


def filter_hysteresis_threshold(
    np_img: np.ndarray,
    low: float = 50,
    high: float = 100,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Apply two-level (hysteresis) threshold to an image as a NumPy array,
    returning a binary image.

    Args:
      np_img: Image as a NumPy array.
      low: Low threshold.
      high: High threshold.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array (bool, float, or uint8) where True, 1.0, and 255 represent a
      pixel above hysteresis threshold.
    """
    if debug:
        start = time.perf_counter()
    hyst = sk_filters.apply_hysteresis_threshold(np_img, low, high)
    if output_type == "bool":
        pass
    elif output_type == "float":
        hyst = hyst.astype(float)
    else:
        hyst = (255 * hyst).astype("uint8")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Hysteresis Threshold: shape=%s dtype=%s (%.3f s)",
            hyst.shape,
            hyst.dtype,
            elapsed,
        )
    return hyst


def filter_otsu_threshold(
    np_img: np.ndarray, output_type: str = "uint8", debug: bool = False
) -> np.ndarray:
    """
    Compute Otsu threshold on image as a NumPy array and return binary image
    based on pixels above threshold.

    Args:
      np_img: Image as a NumPy array.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array (bool, float, or uint8) where True, 1.0, and 255 represent a
      pixel above Otsu threshold.
    """
    if debug:
        start = time.perf_counter()
    otsu_thresh_value = sk_filters.threshold_otsu(np_img)
    otsu = np_img > otsu_thresh_value
    if output_type == "bool":
        pass
    elif output_type == "float":
        otsu = otsu.astype(float)
    else:
        otsu = otsu.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Otsu Threshold: shape=%s dtype=%s (%.3f s)",
            otsu.shape,
            otsu.dtype,
            elapsed,
        )
    return otsu


def filter_local_otsu_threshold(
    np_img: np.ndarray,
    disk_size: int = 3,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Compute local Otsu threshold for each pixel and return binary image based on
    pixels being less than the local Otsu threshold.

    Args:
      np_img: Image as a NumPy array.
      disk_size: Radius of the disk structuring element used to compute the Otsu
        threshold for each pixel.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array (bool, float, or uint8) where local Otsu threshold values have
      been applied to original image.
    """
    if debug:
        start = time.perf_counter()
    if np_img.shape[-1] == 3:
        np_img = filter_rgb_to_grayscale(np_img)
    local_otsu = sk_filters.rank.otsu(np_img, sk_morphology.disk(disk_size))
    if output_type == "bool":
        pass
    elif output_type == "float":
        local_otsu = local_otsu.astype(float)
    else:
        local_otsu = local_otsu.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Otsu Local Threshold: shape=%s dtype=%s (%.3f s)",
            local_otsu.shape,
            local_otsu.dtype,
            elapsed,
        )
    return local_otsu


def filter_entropy(
    np_img: np.ndarray,
    neighborhood: int = 9,
    threshold: float = 5,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Filter image based on entropy (complexity).

    Args:
      np_img: Image as a NumPy array.
      neighborhood: Neighborhood size (defines height and width of 2D array of
        1's).
      threshold: Threshold value.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array (bool, float, or uint8) where True, 1.0, and 255 represent a
      measure of complexity.
    """
    if debug:
        start = time.perf_counter()
    if np_img.shape[-1] == 3:
        np_img = filter_rgb_to_grayscale(np_img)
    entr = (
        sk_filters.rank.entropy(np_img, np.ones((neighborhood, neighborhood)))
        > threshold
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        entr = entr.astype(float)
    else:
        entr = entr.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Entropy: shape=%s dtype=%s (%.3f s)",
            entr.shape,
            entr.dtype,
            elapsed,
        )
    return entr


def filter_canny(
    np_img: np.ndarray,
    sigma: float = 1,
    low_threshold: float | None = None,
    high_threshold: float | None = None,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Filter image based on Canny algorithm edges.

    Args:
      np_img: Image as a NumPy array.
      sigma: Width (std dev) of Gaussian.
      low_threshold: Low hysteresis threshold value.
      high_threshold: High hysteresis threshold value.
      output_type: Type of array to return (bool, float, or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array (bool, float, or uint8) representing Canny edge map (binary
      image).
    """
    if debug:
        start = time.perf_counter()
    if np_img.shape[-1] == 3:
        np_img = filter_rgb_to_grayscale(np_img)
    can = sk_feature.canny(
        np_img, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold
    )
    if output_type == "bool":
        pass
    elif output_type == "float":
        can = can.astype(float)
    else:
        can = can.astype("uint8") * 255
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Canny Edges: shape=%s dtype=%s (%.3f s)",
            can.shape,
            can.dtype,
            elapsed,
        )
    return can


# TODO: Optimize it because there are too many false positives
def get_microtome_artifact(img: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Get microtome artifact mask.
    Args:
        img: input image array
        debug: debug boolean
    Returns:
        mask for microtome artifact
    """
    if debug:
        start = time.perf_counter()
    gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    ret2, gray = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    kernel = np.ones((30, 30), np.uint8)
    closing = cv.morphologyEx(gray, cv.MORPH_CLOSE, kernel)
    closing = 255 - closing
    kernel = np.ones((10, 10), np.uint8)
    microtome_mask = cv.morphologyEx(closing, cv.MORPH_CLOSE, kernel)
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Mask RGB: shape=%s dtype=%s (%.3f s)",
            microtome_mask.shape,
            microtome_mask.dtype,
            elapsed,
        )
    return np.array(255 - microtome_mask)
