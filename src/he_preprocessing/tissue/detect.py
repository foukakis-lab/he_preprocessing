"""Tissue-vs-background detection, tile quality gating, and artefact masks.

Ports ``rgb2gray_1``/``rgb2gray_2``/``tissue_percent_*``/``keep_tile``/
``is_blurry``/``get_microtome_artifact`` from ``utils.image`` and
``filter.filter``. The pre-1.0 code had two independent, differently-shaped
tissue detectors (``rgb2gray_1`` = Canny edges, ``rgb2gray_2`` = optical
density) that both produced a mask and were then reduced to a scalar
percentage by near-identical wrapper functions; here each detector is one
function returning a :data:`~he_preprocessing._typing.BoolMask`, and
:func:`tissue_percent` computes the scalar for either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing._enums import TissueDetectionMethod
from he_preprocessing._logging import get_logger
from he_preprocessing.constants import DEFAULT_LIGHT_INTENSITY
from he_preprocessing.masks.coverage import tissue_percent
from he_preprocessing.validation import require_rgb_uint8

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import BoolMask, RGBImage

_LOG = get_logger(__name__)

__all__ = [
    "detect_tissue",
    "is_blurry",
    "keep_tile",
    "microtome_artifact_mask",
    "tissue_mask_edges",
    "tissue_mask_optical_density",
    "tissue_percent",
]


def tissue_mask_edges(rgb: RGBImage, edge_disk_size: int = 10) -> BoolMask:
    """Detect tissue as regions dense in Canny edges.

    Tissue is textured and full of edges; glass background is nearly uniform.
    Slower and noisier than :func:`tissue_mask_optical_density` but does not
    depend on absolute staining intensity.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        edge_disk_size: Radius, in pixels, of the morphological closing/dilation
            disk used to consolidate edges into solid regions.

    Returns:
        An ``(H, W)`` boolean mask, ``True`` for detected tissue.

    Raises:
        ImageFormatError: If ``rgb`` is not ``(H, W, 3)`` ``uint8``.
    """
    import skimage.feature as sk_feature
    import skimage.morphology as sk_morphology
    from scipy.ndimage import binary_fill_holes

    from he_preprocessing.color.convert import invert, rgb_to_gray

    require_rgb_uint8(rgb)
    gray = invert(rgb_to_gray(rgb))
    edges = sk_feature.canny(gray)
    disk = sk_morphology.disk(edge_disk_size)
    closed = sk_morphology.closing(edges, disk)
    dilated = sk_morphology.dilation(closed, disk)
    return binary_fill_holes(dilated)  # type: ignore[no-any-return]


def tissue_mask_optical_density(
    rgb: RGBImage,
    beta: float = 0.15,
    light_intensity: float = DEFAULT_LIGHT_INTENSITY,
    morphology_disk_size: int = 2,
) -> BoolMask:
    """Detect tissue as regions with optical density above ``beta`` on every channel.

    Faster and more directly tied to the Beer-Lambert model than
    :func:`tissue_mask_edges`; this is the same ``beta`` threshold Macenko
    stain estimation uses to discard background before fitting stain vectors.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        beta: Minimum per-channel optical density for a pixel to count as tissue.
        light_intensity: Transmitted-light intensity :math:`I_0` used for the
            RGB-to-optical-density conversion.
        morphology_disk_size: Radius, in pixels, of the morphological
            closing/dilation/hole-filling disk used to consolidate the mask.

    Returns:
        An ``(H, W)`` boolean mask, ``True`` for detected tissue.

    Raises:
        ImageFormatError: If ``rgb`` is not ``(H, W, 3)`` ``uint8``.
    """
    import skimage.morphology as sk_morphology
    from scipy.ndimage import binary_fill_holes

    from he_preprocessing.normalization.od import rgb_to_od

    require_rgb_uint8(rgb)
    optical_density = rgb_to_od(rgb, light_intensity=light_intensity)
    mask = np.min(optical_density, axis=2) >= beta
    disk = sk_morphology.disk(morphology_disk_size)
    mask = sk_morphology.closing(mask, disk)
    mask = sk_morphology.dilation(mask, disk)
    mask = binary_fill_holes(mask, sk_morphology.disk(5 * morphology_disk_size))
    return sk_morphology.closing(mask, disk)  # type: ignore[no-any-return]


def detect_tissue(
    rgb: RGBImage, method: TissueDetectionMethod | str = TissueDetectionMethod.OD
) -> BoolMask:
    """Detect tissue with the requested method.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        method: ``"od"`` for :func:`tissue_mask_optical_density`, or
            ``"edges"``/:attr:`~he_preprocessing._enums.TissueDetectionMethod.OD`
            for :func:`tissue_mask_edges`. ``"tissueloc"`` is not handled here
            -- see :mod:`he_preprocessing.slide` for whole-slide tissue
            localisation.

    Returns:
        An ``(H, W)`` boolean tissue mask.

    Raises:
        ValueError: If ``method`` is ``"tissueloc"`` or otherwise unsupported here.
    """
    method = TissueDetectionMethod(method)
    if method is TissueDetectionMethod.OD:
        return tissue_mask_optical_density(rgb)
    if method is TissueDetectionMethod.TISSUELOC:
        msg = (
            "method='tissueloc' operates on a whole slide, not a single tile; "
            "use he_preprocessing.slide.locate_tissue instead"
        )
        raise ValueError(msg)
    msg = f"method must be 'od' or 'tissueloc', got {method!r}"
    raise ValueError(msg)


def keep_tile(
    tile: RGBImage,
    tile_size: int,
    tissue_threshold: float,
    *,
    pen_threshold: float | None = None,
) -> bool:
    """Decide whether a tile has enough tissue (and few enough pen marks) to keep.

    A tile is kept only if it is exactly ``(tile_size, tile_size)`` and its
    tissue percentage, by *both* :func:`tissue_mask_edges` and
    :func:`tissue_mask_optical_density`, is at least ``tissue_threshold``.

    Note:
        The pre-1.0 ``keep_tile`` accepted a ``pens_threshold`` parameter and
        an ``roi_mask``, but the actual pen-percentage check was commented out
        (``# TODO: Test it!!``) and never ran, and the ``roi_mask`` branch used
        `roi_mask != np.array(None)`, an always-true elementwise comparison
        that made the intended "was a mask passed?" check a no-op. Region-of-interest
        masking has moved to a separate, explicit step (mask the tile yourself
        before calling this); the pen check now actually runs when
        ``pen_threshold`` is given.

    Args:
        tile: An ``(H, W, 3)`` ``uint8`` RGB tile.
        tile_size: Required tile side length, in pixels.
        tissue_threshold: Minimum tissue fraction, in ``[0.0, 1.0]``, to keep the tile.
        pen_threshold: If given, the tile is also rejected when its pen-mark
            fraction (summed over red, green and blue pens) exceeds this value.

    Returns:
        ``True`` if the tile should be kept.

    Raises:
        ImageFormatError: If ``tile`` is not ``(H, W, 3)`` ``uint8``.
    """
    require_rgb_uint8(tile)
    if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
        return False

    edge_percent = tissue_percent(tissue_mask_edges(tile))
    od_percent = tissue_percent(tissue_mask_optical_density(tile))
    if edge_percent < tissue_threshold or od_percent < tissue_threshold:
        return False

    if pen_threshold is not None:
        from he_preprocessing._enums import PenColor
        from he_preprocessing.masks.color import pen_percent

        total_pen = sum(pen_percent(tile, color) for color in PenColor)
        if total_pen > pen_threshold:
            return False

    return True


def microtome_artifact_mask(rgb: RGBImage) -> BoolMask:
    """Mask likely microtome-cutting artefacts (folds, tears, debris streaks).

    Otsu-thresholds the grayscale image, then closes small gaps at two scales
    to separate large solid artefact regions from tissue texture.

    Warning:
        Ported as-is from the pre-1.0 implementation, which was marked
        ``# TODO: Optimize it because there are too many false positives`` and
        never revisited. Treat this as a coarse heuristic, not a validated
        detector.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        An ``(H, W)`` boolean mask, ``True`` for pixels *not* flagged as an artefact.

    Raises:
        ImageFormatError: If ``rgb`` is not ``(H, W, 3)`` ``uint8``.
    """
    import cv2 as cv

    require_rgb_uint8(rgb)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((30, 30), np.uint8))
    inverted = 255 - closed
    artifact = cv.morphologyEx(inverted, cv.MORPH_CLOSE, np.ones((10, 10), np.uint8))
    return (255 - artifact) > 0


def is_blurry(
    rgb: RGBImage,
    threshold: float,
    *,
    normalize: bool = True,
    tissue_only: bool = False,
) -> tuple[bool, float]:
    """Detect blur via the variance of the Laplacian.

    A sharp image has high-frequency detail everywhere, so the variance of its
    Laplacian is high; a blurry image is locally smooth, so the variance is low.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        threshold: Variance below which the image is considered blurry. When
            ``normalize=True`` this is a per-tissue-pixel threshold; scale it
            down accordingly from a raw Laplacian-variance threshold.
        normalize: If ``True``, divide the variance by both the number of
            tissue pixels (from :func:`tissue_mask_optical_density`) and the
            image width, matching the pre-1.0 tile-size-invariant scoring.
        tissue_only: If ``True``, compute the variance only over pixels inside
            the optical-density tissue mask, ignoring background.

    Note:
        On a tile with no detected tissue, the pre-1.0 ``normalize_per_tissue_area``
        divided by zero and relied on the removed ``np.Inf``; a threshold
        comparison against infinity then classified the tile as *not* blurry.
        This function instead treats a tile with no detectable tissue as
        blurry (with a logged warning), since "there is nothing to measure
        sharpness on" should not silently pass a tile through.

    Returns:
        A ``(is_blurry, score)`` pair. Higher ``score`` means sharper; compare
        it to ``threshold`` yourself if you need the raw value.

    Raises:
        ImageFormatError: If ``rgb`` is not ``(H, W, 3)`` ``uint8``.

    Example:
        >>> import numpy as np
        >>> flat = np.full((64, 64, 3), 200, np.uint8)
        >>> is_blurry(flat, threshold=1.0, normalize=False)[0]
        True
    """
    import cv2 as cv

    from he_preprocessing.color.convert import rgb_to_gray

    require_rgb_uint8(rgb)
    gray = rgb_to_gray(rgb)
    laplacian = cv.Laplacian(gray, ddepth=cv.CV_64F, ksize=1)

    if tissue_only:
        tissue = tissue_mask_optical_density(rgb)
        laplacian = np.ma.array(laplacian, mask=~tissue)

    variance = float(laplacian.var())

    if not normalize:
        return variance < threshold, variance

    tissue_pixels = int(np.count_nonzero(tissue_mask_optical_density(rgb)))
    if tissue_pixels == 0:
        _LOG.warning("is_blurry: no tissue pixels detected; treating image as blurry.")
        return True, 0.0
    normalized = variance / tissue_pixels
    normalized_threshold = threshold / (rgb.shape[1] ** 2)
    return normalized < normalized_threshold, normalized
