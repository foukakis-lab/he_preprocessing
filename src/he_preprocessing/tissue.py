"""Tissue detection on tiles."""

import logging
import time
from operator import index
from typing import Any

import cv2
import numpy as np
import skimage.feature as sk_feature
import skimage.morphology as sk_morphology
from scipy.ndimage import binary_fill_holes  # type: ignore[import-untyped]

from he_preprocessing.color import rgb2gray, rgb2od
from he_preprocessing.imageops import pad_image
from he_preprocessing.masks import uint8_to_bool

logger = logging.getLogger(__name__)


def rgb2gray_1(tile: np.ndarray) -> np.ndarray:
    """
    Detect tissue in a rgb image: grayscale, Canny edges, then several
    morphological operations.
    Args:
      tile: A 3D NumPy array of shape (tile_size, tile_size, channels).
    Returns:
      A 2D boolean NumPy array of shape (tile_size, tile_size), True where
      tissue was detected.
    """
    # Convert 3D RGB image to 2D grayscale image (uint8), from
    # 0 (dense tissue) to 255 (plain background).
    tile = rgb2gray(tile)
    # ``1 - tile`` on uint8 wraps around: 0 -> 1, 1 -> 0 and x -> 257 - x
    # for x >= 2. That is the inverted image (255 - x) plus 2, so the
    # values run from 2 (plain background) up; Canny gives the same edges
    # as for the inverted image except around grey levels 0 and 1.
    tile = 1 - tile
    # Canny edge detection with hysteresis thresholding.
    # This returns a binary map of edges, with 1 equal to
    # an edge. The idea is that tissue would be full of
    # edges, while background would not.
    tile = sk_feature.canny(tile)
    # Binary closing, which is a dilation followed by
    # an erosion. This removes small dark spots, which
    # helps remove noise in the background.
    tile = sk_morphology.closing(tile, sk_morphology.disk(10), mode="ignore")
    # Binary dilation, which enlarges bright areas,
    # and shrinks dark areas. This helps fill in holes
    # within regions of tissue.
    tile = sk_morphology.dilation(tile, sk_morphology.disk(10), mode="ignore")
    # Fill remaining holes within regions of tissue.
    tile = binary_fill_holes(tile)
    return tile


def rgb2gray_2(tile: np.ndarray) -> np.ndarray:
    """
    Convert a rgb image to grayscale based on optical density and applied
    several morphological operations.
    Args:
      tile: A 3D NumPy array of shape (tile_size, tile_size, channels), at
        least 21x21 (the structuring element of the hole filling is 21x21).
    Returns:
      A 2D NumPy array of shape (tile_size, tile_size)
      representing the grayscale version of the RGB image.
    Raises:
      ValueError: if the tile is smaller than 21x21.
    """
    if tile.shape[0] < 21 or tile.shape[1] < 21:
        raise ValueError(f"tile must be at least 21x21 pixels, got shape {tile.shape}")
    # Convert to optical density values
    tile = rgb2od(tile)
    # Threshold at beta
    beta = 0.15
    tile = np.min(tile, axis=2) >= beta
    # Apply morphology for same reasons as above.
    tile = sk_morphology.closing(tile, sk_morphology.disk(2), mode="ignore")
    tile = sk_morphology.dilation(tile, sk_morphology.disk(2), mode="ignore")
    tile = binary_fill_holes(tile, sk_morphology.disk(10))
    tile = sk_morphology.closing(tile, sk_morphology.disk(2), mode="ignore")
    return tile


def bw_histogram(
    np_img: np.ndarray, max_value: Any = "auto", debug: bool = False
) -> np.ndarray:
    """
    Get the histogram of the grayscale version of an image
    Args:
      np_img: Image as a NumPy array.
      max_value: Maximum value that can be observed in the NumPy image.
                 Auto means that it will be either 255 if maximum value
                 is more than 1, otherwise it will be 1. It will be either
                 255 for 8-bit images or 1 if the image is normalized.
      debug: Show debug info if True.
    Returns:
      histogram
    """
    if debug:
        start = time.perf_counter()
    if len(np_img.shape) == 3 and np_img.shape[-1] == 3:
        bw = rgb2gray(np_img)
    else:
        bw = np_img
    if max_value == "auto":
        if np.amax(bw) > 1:
            max_value = 255
        else:
            max_value = 1
    np_hist, _ = np.histogram(bw, bins=256, range=(0, max_value))
    np_hist = np_hist.astype(float)
    if debug:
        logger.debug(
            "BW Histogram: shape=%s dtype=%s (%.3f s)",
            np_hist.shape,
            np_hist.dtype,
            time.perf_counter() - start,
        )
    return np_hist


def tissue_percent_1(np_img: np.ndarray) -> float:
    """
    Determine the percentage of a NumPy array that is tissue based on the
    rgb2gray1 function.
    Args:
      np_img: Image as a NumPy array.
    Returns:
      The percentage of the NumPy array that is tissue.
    """
    # Binarize image
    np_img_2 = rgb2gray_1(np_img)
    # Calculate percentage of tissue coverage.
    tissue_percentage = np_img_2.mean()
    return tissue_percentage


def tissue_percent_2(np_img: np.ndarray) -> float:
    """
    Determine the percentage of a NumPy array that is tissue based on the
    rgb2gray2 function.

    Args:
      np_img: Image as a NumPy array.
    Returns:
      The percentage of the NumPy array that is tissue.
    """
    np_img_2 = rgb2gray_2(np_img)
    percentage = np_img_2.mean()
    return percentage


def keep_tile(
    tile: np.ndarray,
    tile_size: int,
    tissue_threshold: float,
    pens_threshold: float = 0.2,
    roi_mask: np.ndarray | None = None,
    pad: bool = False,
    debug: bool = False,
) -> bool:
    """
    Determine if a tile should be kept.
    This filters out tiles based on size and a tissue percentage
    threshold, using a custom algorithm. If a tile has height &
    width equal to (tile_size, tile_size), and contains greater
    than or equal to the given percentage, then it will be kept;
    otherwise it will be filtered out.
    Args:
      tile: Tile is a 3D NumPy array of shape (tile_size, tile_size, channels).
      tile_size: The width and height of a square tile to be generated.
      tissue_threshold: Tissue percentage threshold.
      pens_threshold: Pens percentage threshold.
      roi_mask: Region of interest as a bool or uint8 (255/0) mask with the
        tile's height and width. If given, the tissue percentage is the share
        of tissue within the ROI, measured on the original tile; an empty ROI
        gives False. With pad=True the mask is padded like the tile (padding
        is outside the ROI). A mask of a different height or width raises
        ValueError. Neither tile nor mask is modified.
      debug: Show debug info if True.
    Returns:
      A Boolean indicating whether a tile should be kept for future usage.
    """
    if debug:
        start = time.perf_counter()
    roi = None
    if roi_mask is not None:
        roi = uint8_to_bool(roi_mask)
        if roi.shape != tile.shape[:2]:
            raise ValueError(
                f"roi_mask shape {roi.shape} does not match tile height and "
                f"width {tile.shape[:2]}"
            )

    if pad:
        if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
            tile = pad_image(tile, tile_size, 255)
            if roi is not None:
                # pad_image places the padding the same way for the 2-D mask
                # (it returns it with a trailing axis of length 1); the
                # padding is outside the ROI.
                roi = pad_image(roi.astype(np.uint8), tile_size, 0)[..., 0].astype(bool)

    if tile.shape[0:2] == (tile_size, tile_size):
        if roi is None:
            # Check 1
            percentage1 = tissue_percent_1(tile)
            # Check 2
            percentage2 = tissue_percent_2(tile)
            check = percentage1 >= tissue_threshold and percentage2 >= tissue_threshold
        elif not roi.any():
            check = False
        else:
            # Tissue share within the ROI, on the original tile.
            percentage1 = rgb2gray_1(tile)[roi].mean()
            percentage2 = rgb2gray_2(tile)[roi].mean()
            check = percentage1 >= tissue_threshold and percentage2 >= tissue_threshold
    else:
        check = False

    # TODO: Test it!!
    # if pens.pen_percent(tile) <= pens_threshold:
    #     check = check and True
    # else:
    #     check = check and False

    if debug:
        logger.debug("Keep tile: %s (%.3f s)", check, time.perf_counter() - start)
    return check


def is_blurry(
    np_img: np.ndarray,
    threshold: int,
    normalize: bool = True,
    masked: bool = False,
    verbose: int = 0,
) -> Any:
    """
    Detects if an image is blurry using the laplacian method of cv2.
    Args:
        np_img: The NumPy array representing the image.
        threshold: The threshold under which the image is considered blurry.
        normalize: Normalize the variance per tissue area.
        masked: Calculate variance based only on tissue area.
        verbose: Return blurriness variance if verbose > 0.
    """
    gray = rgb2gray(np_img)

    # ddepth: Depth of the destination image. Since our input is CV_8U we define
    # ddepth = CV_16S to avoid overflow
    # kernel_size: The kernel size of the Sobel operator to be applied internally.
    _blurry_var = None
    laplacian: Any = cv2.Laplacian(gray, ddepth=cv2.CV_64F, ksize=1)

    if masked:
        mask = ~get_tissue_mask(np_img, method="od")
        laplacian = np.ma.array(laplacian, mask=mask)

    blurry_var = laplacian.var()
    blurry_max = laplacian.max()
    # blurry_var = skimage.filters.edges.laplace(np_img).var()
    _blurry_var = blurry_var

    if normalize:
        _blurry_var = normalize_per_tissue_area(np_img, _blurry_var)
        threshold = threshold / (np_img.shape[1] ** 2)

    blurry = _blurry_var < threshold

    if verbose > 0:
        return blurry, blurry_var, blurry_max, _blurry_var, threshold
    else:
        return blurry


def normalize_per_tissue_area(np_img: np.ndarray, value: float) -> float:
    grayscale = get_tissue_mask(np_img, method="od")
    nonzero = int(np.count_nonzero(grayscale))
    return value / nonzero if nonzero > 0 else np.inf


def get_tissue_mask(np_img: np.ndarray, method: str = "od") -> np.ndarray:
    if method == "morph":
        return rgb2gray_1(np_img)
    elif method == "od":
        return rgb2gray_2(np_img)
    else:
        raise ValueError("method should be either 'morph' or 'od'.")


def otsu_threshold(np_img: np.ndarray, debug: bool = False) -> np.integer:
    """
    Determine the otsu's threshold to binarize the image.

    Returns the bin index (0-254) of the Otsu split of the 256-bin grayscale
    histogram from ``bw_histogram``; values up to and including the
    threshold are class 1. This equals skimage.filters.threshold_otsu of
    the grayscale image, except for a constant image, where this returns 0
    (skimage returns the constant value).

    Args:
      np_img: Image as a NumPy array.
      debug: Show debug info if True.
    Returns:
      Threshold value (a bin index, 0-254).
    """
    # heavily inspired by scikit-image otsu implementation
    # https://github.com/scikit-image/scikit-image/blob/master/skimage/filters/thresholding.py#L237
    if debug:
        start = time.perf_counter()
    np_hist = bw_histogram(np_img, debug=debug)

    bins = np.arange(256)

    # class sizes (pixel counts) for all possible thresholds
    w1 = np.cumsum(np_hist)
    w2 = np.cumsum(np_hist[::-1])[::-1]

    # class means for all possible thresholds
    # https://stackoverflow.com/questions/26248654/how-to-return-0-with-divide-by-zero
    a1 = np.cumsum(np_hist * bins)
    mean1 = np.divide(a1, w1, out=np.zeros_like(a1), where=w1 != 0)

    a2 = np.cumsum((np_hist * bins)[::-1])
    mean2 = np.divide(a2, w2[::-1], out=np.zeros_like(a2), where=w2[::-1] != 0)[::-1]

    # Clip ends to align class 1 and class 2 variables:
    # The last value of ``weight1``/``mean1`` should pair with zero values in
    # ``weight2``/``mean2``, which do not exist.
    variance12 = w1[:-1] * w2[1:] * (mean1[:-1] - mean2[1:]) ** 2

    idx = np.argmax(variance12)
    otsu_th = bins[:-1][idx]
    if debug:
        logger.debug(
            "Otsu Threshold: %s (%.3f s)", otsu_th, time.perf_counter() - start
        )
    return otsu_th


def tissue_percent_otsu(
    np_img: np.ndarray, threshold: Any = None, debug: bool = False
) -> Any:
    """
    Determine the fraction (0-1) of a NumPy array that is tissue.

    Tissue is counted in the ``bw_histogram`` bins at or below the threshold.

    Args:
      np_img: Image as a NumPy array.
      threshold: Last tissue bin, as an integer index. Default:
        ``otsu_threshold(np_img)``.
      debug: Show debug info if True.
    Returns:
      The fraction (0-1) of the NumPy array that is tissue.
    """
    if debug:
        start = time.perf_counter()
    if threshold is None:
        threshold = otsu_threshold(np_img, debug=debug)

    np_tile_hist = bw_histogram(np_img, debug=debug)
    tissue_end = max(0, index(threshold) + 1)
    tissue_perc = np.sum(np_tile_hist[:tissue_end]) / np.sum(np_tile_hist)
    if debug:
        logger.debug(
            "Tissue Percentage Otsu: %s (%.3f s)",
            tissue_perc,
            time.perf_counter() - start,
        )
    return tissue_perc


def background_percent_otsu(
    np_img: np.ndarray, threshold: Any = None, debug: bool = False
) -> Any:
    """
    Determine the fraction (0-1) of a NumPy array that is not tissue:
    ``1 - tissue_percent_otsu``.

    Args:
      np_img: Image as a NumPy array.
      threshold: Threshold to binarize image; an int, see
        ``tissue_percent_otsu``. Default: ``otsu_threshold(np_img)``.
      debug: Show debug info if True.
    Returns:
      The fraction (0-1) of the NumPy array that is not tissue.
    """
    if debug:
        start = time.perf_counter()
        logger.debug(
            "Background Percentage Otsu: (%.3f s)", time.perf_counter() - start
        )
    return 1.0 - tissue_percent_otsu(np_img, threshold, debug=debug)
