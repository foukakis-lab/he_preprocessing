"""Threshold, morphology and segmentation mask filters."""

import logging
import math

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
) -> np.ndarray:
    """
    Segment an RGB image with SLIC and paint each segment with its average color.

    SLIC is k-means clustering on color and position. The result is an image, not a
    mask.

    Args:
      np_img: RGB image of shape (H, W, 3).
      compactness: Balance between color and space. Higher values give more weight
        to position and more square segments.
      n_segments: Approximate number of segments.
    Returns:
      Image of shape (H, W, 3) where each pixel has the average color of its
      segment. It is uint8 for uint8 input.
    """
    labels = sk_segmentation.slic(
        np_img, compactness=compactness, n_segments=n_segments
    )
    result = sk_color.label2rgb(labels, np_img, kind="avg")
    return result


def filter_threshold(
    np_img: np.ndarray,
    threshold: float,
    output_type: str = "bool",
) -> np.ndarray:
    """
    Create a mask of the values that are greater than a threshold.

    Args:
      np_img: Array of any shape, for example a grayscale image.
      threshold: Values strictly above this become True.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of the same shape, True (or 1.0, 255) where the value is above
      `threshold`.
    """
    result = np_img > threshold
    if output_type == "bool":
        pass
    elif output_type == "float":
        result = result.astype(float)
    else:
        result = result.astype("uint8") * 255
    return result


def filter_remove_small_objects(
    np_img: np.ndarray,
    min_size: float = 3000,
    avoid_overmask: bool = True,
    overmask_thresh: float = 95,
    output_type: str = "uint8",
) -> np.ndarray:
    """
    Remove connected regions of True pixels that are smaller than a minimum size.

    True means foreground (kept, normally tissue). Pixels of a region with fewer than
    `min_size` pixels become False. Pixels are connected through shared edges, not
    corners. No False pixel becomes True.

    Overmasking: if `avoid_overmask` is True, the percentage of False pixels in the
    result is at least `overmask_thresh`, and `min_size` is at least 1, the filter
    runs again with half of `min_size`. This repeats until the percentage is low
    enough or `min_size` is below 1. The percentage counts all False pixels, also
    those that were already False in the input, so the result can stay above the
    limit.

    Args:
      np_img: Mask array. Every nonzero value counts as True.
      min_size: Regions with fewer pixels than this are removed.
      avoid_overmask: Whether to reduce `min_size` when too much is filtered out.
      overmask_thresh: Percentage (0-100) of False pixels that triggers the retry.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of the same shape, True (or 1.0, 255) for the remaining foreground.
    """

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

    return np_img


def filter_remove_small_holes(
    np_img: np.ndarray,
    min_size: int = 3000,
    output_type: str = "uint8",
) -> np.ndarray:
    """
    Fill holes (regions of False pixels) that are smaller than a minimum size.

    A region of False pixels, connected through shared edges, with fewer than
    `min_size` pixels becomes True. A region that touches the image border is filled
    too.

    Args:
      np_img: Boolean mask, True for foreground.
      min_size: Holes with fewer pixels than this are filled.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of the same shape with the small holes set to True (or 1.0, 255).
    """

    # old skimage rule: holes smaller than min_size are filled (size min_size kept)
    rem_sm = sk_morphology.remove_small_holes(np_img, max_size=math.ceil(min_size) - 1)

    if output_type == "bool":
        pass
    elif output_type == "float":
        rem_sm = rem_sm.astype(float)
    else:
        rem_sm = rem_sm.astype("uint8") * 255

    return rem_sm


def filter_hysteresis_threshold(
    np_img: np.ndarray,
    low: float = 50,
    high: float = 100,
    output_type: str = "uint8",
) -> np.ndarray:
    """
    Apply a two-level (hysteresis) threshold to an image.

    A pixel is True if it is above `low` and belongs to a connected region of pixels
    above `low` (connected through shared edges, not corners) that contains at least
    one pixel above `high`.

    Args:
      np_img: Single-channel image.
      low: Lower threshold, in the units of `np_img`.
      high: Upper threshold, in the units of `np_img`.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of the same shape, True (or 1.0, 255) for the selected pixels.
    """
    hyst = sk_filters.apply_hysteresis_threshold(np_img, low, high)
    if output_type == "bool":
        pass
    elif output_type == "float":
        hyst = hyst.astype(float)
    else:
        hyst = (255 * hyst).astype("uint8")
    return hyst


def filter_otsu_threshold(np_img: np.ndarray, output_type: str = "uint8") -> np.ndarray:
    """
    Create a mask of the pixels above the Otsu threshold of an image.

    True means brighter than the threshold. On a grayscale slide image this is
    normally the background, not the tissue.

    Args:
      np_img: Single-channel image.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of the same shape, True (or 1.0, 255) where the value is above the Otsu
      threshold.
    """
    otsu_thresh_value = sk_filters.threshold_otsu(np_img)
    otsu = np_img > otsu_thresh_value
    if output_type == "bool":
        pass
    elif output_type == "float":
        otsu = otsu.astype(float)
    else:
        otsu = otsu.astype("uint8") * 255
    return otsu


def filter_entropy(
    np_img: np.ndarray,
    neighborhood: int = 9,
    threshold: float = 5,
    output_type: str = "uint8",
) -> np.ndarray:
    """
    Create a mask of the pixels with high local entropy (much texture).

    The entropy, in bits, of the gray levels is measured in a square window around
    each pixel. Textured areas, such as tissue, give high values. The entropy is at most
    `log2(neighborhood ** 2)`, so a window of 5 pixels or less never exceeds 5.

    Args:
      np_img: Grayscale uint8 image (H, W), or RGB image (H, W, 3), which is first
        converted to grayscale.
      neighborhood: Height and width of the window in pixels.
      threshold: Pixels with entropy strictly above this become True.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Mask of shape (H, W), True (or 1.0, 255) where the entropy is above
      `threshold`.
    """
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
    return entr


def filter_canny(
    np_img: np.ndarray,
    sigma: float = 1,
    low_threshold: float | None = None,
    high_threshold: float | None = None,
    output_type: str = "uint8",
) -> np.ndarray:
    """
    Find edges with the Canny algorithm.

    Args:
      np_img: Grayscale image (H, W), or RGB image (H, W, 3), which is first
        converted to uint8 grayscale.
      sigma: Standard deviation of the Gaussian smoothing, in pixels.
      low_threshold: Lower hysteresis threshold on the edge strength, in the value
        scale of the grayscale image. None uses the default of `skimage`.
      high_threshold: Upper hysteresis threshold, like `low_threshold`.
      output_type: `bool`, `float` (values 1.0 and 0.0) or `uint8` (values 255 and 0).
        Any other string also gives uint8.
    Returns:
      Edge map of shape (H, W), True (or 1.0, 255) on edges.
    """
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
    return can


# TODO: Optimize it because there are too many false positives
def get_microtome_artifact(img: np.ndarray) -> np.ndarray:
    """
    Mask large dark areas, as a filter for microtome artifacts.

    The image is converted to grayscale and split into bright and dark with the Otsu
    threshold. Morphological closing with a 30x30 square turns dark areas that are too
    narrow to hold such a square into bright ones. At the image border, about 15 pixels
    of width are enough to stay dark. A 10x10 closing of the dark areas then fills small
    gaps in them.

    The result is 0 on the large dark areas, which on a slide image are normally the
    tissue. It is 255 on the bright background and also on thin dark structures such
    as narrow lines. So it does not single out thin artifacts: used as a keep mask,
    it keeps them and removes large tissue areas.

    Args:
      img: RGB uint8 image of shape (H, W, 3).
    Returns:
      uint8 mask of shape (H, W) with values 0 and 255, as described above.
    """
    gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    ret2, gray = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    kernel = np.ones((30, 30), np.uint8)
    closing = cv.morphologyEx(gray, cv.MORPH_CLOSE, kernel)
    closing = 255 - closing
    kernel = np.ones((10, 10), np.uint8)
    microtome_mask = cv.morphologyEx(closing, cv.MORPH_CLOSE, kernel)
    return np.array(255 - microtome_mask)
