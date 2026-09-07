"""Whole-slide image reading, tissue localisation, and tiling.

Requires the ``slide`` extra (``openslide-python`` + ``tissueloc``).
"""

from __future__ import annotations

from he_preprocessing.slide.io import (
    WholeSlideImage,
    open_slide,
    read_scaled_region,
    select_pyramid_level,
)
from he_preprocessing.slide.tiling import TileGenerator, map_to_level0

__all__ = [
    "TileGenerator",
    "WholeSlideImage",
    "map_to_level0",
    "open_slide",
    "read_scaled_region",
    "select_pyramid_level",
]
