"""Tissue detection, tile selection and blur detection for image tiles."""

import logging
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
    Detect tissue in an RGB image from its edges.

    The image is converted to grayscale, Canny edges are found, and the edges are
    closed, dilated (both with a disk of radius 10) and their enclosed holes filled.
    Uniform areas, also dark ones, count as background, except within about 10 pixels
    of an edge or where edges enclose them.

    Args:
      tile: RGB image of shape (H, W, 3).
    Returns:
      Boolean mask of shape (H, W), True where tissue was detected.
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
    Detect tissue in an RGB image from its optical density.

    A pixel is first marked as tissue if the optical density of all three channels is
    at least 0.15, which for uint8 means that every channel is 219 or lower. So black
    pixels count as tissue. The mask is then cleaned with closing, dilation and hole
    filling. A hole inside a very thin ring of tissue may stay unfilled.

    Args:
      tile: RGB image of shape (H, W, 3) with values 0 to 255, at least 21x21
        pixels (the size of the disk used for hole filling).
    Returns:
      Boolean mask of shape (H, W), True where tissue was detected.
    Raises:
      ValueError: If the image is smaller than 21x21.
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


def keep_tile(
    tile: np.ndarray,
    tile_size: int,
    tissue_threshold: float,
    *,
    roi_mask: np.ndarray | None = None,
    pad: bool = False,
) -> bool:
    """
    Decide whether a tile should be kept, based on its size and tissue content.

    A tile is kept if it is `tile_size` x `tile_size` pixels and the tissue fraction
    found by each of `rgb2gray_1` and `rgb2gray_2` is at least `tissue_threshold`.

    Args:
      tile: RGB image of shape (H, W, 3).
      tile_size: Required height and width of the tile, in pixels.
      tissue_threshold: Minimum fraction of tissue, from 0 to 1.
      roi_mask: Region of interest as a mask with the tile's height and width;
        nonzero means inside. If given, the tissue fraction is measured within the
        region, and an empty region gives False.
      pad: If True, a tile that is too small is first padded with white (255),
        centered, to `tile_size`. The padding is outside the region of interest.
        Without `roi_mask` it is part of the measured area. The border between tile
        and padding can create edges, so tissue may be detected there.
    Returns:
      True if the tile should be kept. A tile of another size gives False. Neither
      `tile` nor `roi_mask` is modified.
    Raises:
      ValueError: If `roi_mask` does not match the tile's height and width; if `pad`
        is True and the tile is smaller than `tile_size` in one dimension but larger
        in the other; or if a tile of the right size is smaller than 21x21 (unless
        the region of interest is empty).
    """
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
            percentage1 = rgb2gray_1(tile).mean()
            # Check 2
            percentage2 = rgb2gray_2(tile).mean()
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

    return check


def is_blurry(
    np_img: np.ndarray,
    threshold: int,
    normalize: bool = True,
    masked: bool = False,
    verbose: int = 0,
) -> Any:
    """
    Decide whether an image is blurry from the variance of its Laplacian.

    A sharp image has strong local changes and thus a high variance. With
    `normalize`, the variance is divided by the number of tissue pixels (the `od`
    method of `get_tissue_mask`) and `threshold` is divided by the squared image
    width. An image without tissue then counts as not blurry.

    Args:
      np_img: RGB image of shape (H, W, 3), at least 21x21 pixels if `normalize` or
        `masked` is True.
      threshold: The image is blurry if the (normalized) variance is below the
        (adjusted) threshold.
      normalize: Whether to normalize by the tissue area.
      masked: Whether to compute the variance only over tissue pixels. Without any
        tissue pixel the variance is then undefined (a masked value).
      verbose: A value above 0 also returns the intermediate values.
    Returns:
      A boolean, True if blurry. With `verbose` above 0, the tuple (blurry, raw
      variance, maximum of the Laplacian, compared variance, compared threshold).
      With `masked`, without `normalize` and without any tissue, the result is a
      masked value instead of a boolean.
    Raises:
      ValueError: If tissue detection is needed and the image is smaller than 21x21.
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
        tissue = get_tissue_mask(np_img, method="od")
        tissue_pixels = int(np.count_nonzero(tissue))
        _blurry_var = _blurry_var / tissue_pixels if tissue_pixels > 0 else np.inf
        threshold = threshold / (np_img.shape[1] ** 2)

    blurry = _blurry_var < threshold

    if verbose > 0:
        return blurry, blurry_var, blurry_max, _blurry_var, threshold
    else:
        return blurry


def get_tissue_mask(np_img: np.ndarray, method: str = "od") -> np.ndarray:
    """
    Detect tissue in an RGB image with the chosen method.

    Args:
      np_img: RGB image of shape (H, W, 3).
      method: `od` for optical density (`rgb2gray_2`, image at least 21x21) or
        `morph` for edges and morphology (`rgb2gray_1`).
    Returns:
      Boolean mask of shape (H, W), True where tissue was detected.
    Raises:
      ValueError: If `method` is unknown, or the image is too small for `od`.
    """
    if method == "morph":
        return rgb2gray_1(np_img)
    elif method == "od":
        return rgb2gray_2(np_img)
    else:
        raise ValueError("method should be either 'morph' or 'od'.")
