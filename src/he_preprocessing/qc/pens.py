"""Marker-pen quality control.

Detection itself lives in :mod:`he_preprocessing.masks.color` (it is a plain
image-to-mask function, not QC-specific); this module re-exports it under the
QC namespace, alongside a :func:`pen_summary` convenience for the common "give
me the coverage of every pen colour" query.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from he_preprocessing._enums import PenColor
from he_preprocessing.masks.color import PEN_COLOR_THRESHOLDS, pen_mask, pen_percent

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import RGBImage

__all__ = ["PEN_COLOR_THRESHOLDS", "pen_mask", "pen_percent", "pen_summary"]


def pen_summary(rgb: RGBImage) -> dict[PenColor, float]:
    """Pen-mark coverage fraction for every known pen colour.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        A mapping from each :class:`~he_preprocessing._enums.PenColor` to its
        coverage fraction in ``[0.0, 1.0]``.
    """
    return {color: pen_percent(rgb, color) for color in PenColor}
