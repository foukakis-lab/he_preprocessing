"""Colour-threshold masks: near-gray rejection, and marker-pen detection.

Ports ``filter_green_channel``/``filter_grays``/``filter_{red,green,blue}_pen``
from ``filter.filter`` and the identical ``PENS_RGB`` threshold table that
``quality_control.pens`` maintained as a second, independent copy of the same
data. Both pre-1.0 implementations encoded each pen colour as 9-16 chained
``&``/``|`` boolean expressions; :data:`PEN_COLOR_THRESHOLDS` is the same data
as one small table, used by :func:`pen_mask` for detection (an ``OR`` of
"looks like this pen swatch") and, inverted, for rejection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing._enums import PenColor
from he_preprocessing._logging import get_logger
from he_preprocessing.validation import require_rgb_uint8

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import BoolMask, RGBImage

_LOG = get_logger(__name__)

__all__ = [
    "PEN_COLOR_THRESHOLDS",
    "gray_mask",
    "green_channel_mask",
    "pen_mask",
    "pen_percent",
]

# Each triple is an (r, g, b) reference swatch sampled from real pen marks;
# a pixel matches a colour if it is within `PEN_MATCH_TOLERANCE` in the
# direction that makes it "more like the pen" than the swatch itself -- see
# `_matches_swatch`. Ported verbatim from `quality_control.pens.PENS_RGB` /
# `filter.filter.filter_{red,green,blue}_pen`'s inline threshold tuples
# (originally from CODAIT/deep-histopath), which were two copies of the same
# 9 + 15 + 13 triples that had drifted (the deep-histopath green-pen list
# was missing here); this is the single copy.
PEN_COLOR_THRESHOLDS: dict[PenColor, tuple[tuple[int, int, int], ...]] = {
    PenColor.RED: (
        (150, 80, 90),
        (110, 20, 30),
        (185, 65, 105),
        (195, 85, 125),
        (220, 115, 145),
        (125, 40, 70),
        (200, 120, 150),
        (100, 50, 65),
        (85, 25, 45),
    ),
    PenColor.GREEN: (
        (150, 160, 140),
        (70, 110, 110),
        (45, 115, 100),
        (30, 75, 60),
        (195, 220, 210),
        (225, 230, 225),
        (170, 210, 200),
        (20, 30, 20),
        (50, 60, 40),
        (30, 50, 35),
        (65, 70, 60),
        (100, 110, 105),
        (165, 180, 180),
        (140, 140, 150),
        (185, 195, 195),
    ),
    PenColor.BLUE: (
        (60, 120, 190),
        (120, 170, 200),
        (175, 210, 230),
        (145, 210, 210),
        (37, 95, 160),
        (30, 65, 130),
        (130, 155, 180),
        (40, 35, 85),
        (30, 20, 65),
        (90, 90, 140),
        (60, 60, 120),
        (110, 110, 175),
    ),
}


def _matches_swatch(
    rgb: RGBImage, swatch: tuple[int, int, int], color: PenColor
) -> BoolMask:
    """Boolean mask of pixels "more extreme than" one reference swatch.

    For red: redder, less green, less blue than the swatch. For green: less
    red, greener, more blue than the swatch (green ink also raises blue,
    per the original implementation's comment). For blue: less red, less
    green, bluer than the swatch.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    sr, sg, sb = swatch
    if color is PenColor.RED:
        return (r > sr) & (g < sg) & (b < sb)
    if color is PenColor.GREEN:
        return (r < sr) & (g > sg) & (b > sb)
    return (r < sr) & (g < sg) & (b > sb)


def pen_mask(rgb: RGBImage, color: PenColor | str) -> BoolMask:
    """Mask pixels that look like a marker-pen mark of the given colour.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        color: Which pen colour to detect.

    Returns:
        A boolean mask, ``True`` where a pixel matches at least one of the
        colour's reference swatches.

    Raises:
        ImageFormatError: If ``rgb`` is not ``(H, W, 3)`` ``uint8``.
        ValueError: If ``color`` is not one of ``"red"``, ``"green"``, ``"blue"``.

    Example:
        >>> import numpy as np
        >>> tile = np.full((2, 2, 3), (30, 20, 65), np.uint8)
        >>> bool(pen_mask(tile, "blue").any())
        True
    """
    require_rgb_uint8(rgb)
    color = PenColor(color)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    for swatch in PEN_COLOR_THRESHOLDS[color]:
        mask |= _matches_swatch(rgb, swatch, color)
    return mask


def pen_percent(rgb: RGBImage, color: PenColor | str) -> float:
    """Fraction of an image's pixels that look like a marker-pen mark.

    Note:
        The pre-1.0 ``quality_control.pens.pen_percent`` called a nonexistent
        ``ndarray.avg()`` method and divided by 255 (a leftover from a
        0/255-valued mask), so it always raised ``AttributeError`` before
        returning. This computes the mean of the boolean mask directly.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        color: Which pen colour to measure.

    Returns:
        The fraction, in ``[0.0, 1.0]``, of pixels matching the pen colour.
    """
    return float(pen_mask(rgb, color).mean())


def green_channel_mask(
    rgb: RGBImage,
    green_threshold: int = 200,
    *,
    avoid_overmask: bool = True,
    overmask_threshold: float = 90,
) -> BoolMask:
    """Mask pixels whose green channel is below a threshold.

    Haematoxylin and eosin are both purplish/pinkish and so have little green
    in them; a high green channel value usually means glass background or a
    green pen mark. If masking out low-green pixels would remove more than
    ``overmask_threshold`` percent of the image, the threshold is relaxed
    (raised, retaining more pixels) and the mask recomputed.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        green_threshold: Pixels with a green channel at or above this value
            are masked out.
        avoid_overmask: If ``True``, relax the threshold rather than masking
            more than ``overmask_threshold`` percent of the image.
        overmask_threshold: Percentage of the image above which masking is
            considered excessive.

    Returns:
        A boolean mask, ``True`` for pixels to *keep*.

    Raises:
        ImageFormatError: If ``rgb`` is not ``(H, W, 3)`` ``uint8``.
    """
    from he_preprocessing.masks.coverage import mask_percent

    require_rgb_uint8(rgb)
    green = rgb[:, :, 1]
    threshold = green_threshold
    while True:
        mask = (green < threshold) & (green > 0)
        masked_percent = mask_percent(mask)
        if not (
            avoid_overmask and masked_percent >= overmask_threshold and threshold < 255  # noqa: PLR2004
        ):
            return mask
        new_threshold = int(np.ceil((255 - threshold) / 2 + threshold))
        _LOG.debug(
            "green_channel_mask: %.2f%% masked >= overmask threshold %.2f%% at "
            "green_threshold=%d, retrying at %d",
            masked_percent,
            overmask_threshold,
            threshold,
            new_threshold,
        )
        if new_threshold == threshold:
            return mask
        threshold = new_threshold


def gray_mask(rgb: RGBImage, tolerance: int = 15) -> BoolMask:
    """Mask near-gray pixels (background, not stained tissue).

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.
        tolerance: Maximum pairwise channel difference for a pixel to be
            considered gray.

    Returns:
        A boolean mask, ``True`` for pixels to *keep* (i.e. not gray).

    Raises:
        ImageFormatError: If ``rgb`` is not ``(H, W, 3)`` ``uint8``.
    """
    require_rgb_uint8(rgb)
    signed = rgb.astype(np.int16)
    rg_close = np.abs(signed[:, :, 0] - signed[:, :, 1]) <= tolerance
    rb_close = np.abs(signed[:, :, 0] - signed[:, :, 2]) <= tolerance
    gb_close = np.abs(signed[:, :, 1] - signed[:, :, 2]) <= tolerance
    return ~(rg_close & rb_close & gb_close)
