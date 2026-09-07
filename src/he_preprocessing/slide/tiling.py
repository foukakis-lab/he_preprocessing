"""Deep-zoom tile generation and small-to-large coordinate mapping.

Ports ``create_tile_generator``/``get_x_zoom_level``/``small_to_large_mapping``
from ``utils.image``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import openslide
    from openslide.deepzoom import DeepZoomGenerator

__all__ = ["TileGenerator", "map_to_level0"]


@dataclass(slots=True)
class TileGenerator:
    """A deep-zoom tile generator with magnification lookup.

    Wraps :class:`openslide.deepzoom.DeepZoomGenerator`.

    Attributes:
        slide: The underlying open slide.
        tile_size: Tile side length, in pixels, excluding overlap.
        overlap: Overlap, in pixels, added to every side of each tile.
    """

    slide: openslide.OpenSlide
    tile_size: int = 256
    overlap: int = 0
    _generator: DeepZoomGenerator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Build the underlying :class:`DeepZoomGenerator`."""
        from openslide.deepzoom import DeepZoomGenerator

        self._generator = DeepZoomGenerator(
            self.slide,
            tile_size=self.tile_size,
            overlap=self.overlap,
            limit_bounds=True,
        )

    @property
    def generator(self) -> DeepZoomGenerator:
        """The underlying :class:`openslide.deepzoom.DeepZoomGenerator`."""
        return self._generator

    def level_for_magnification(self, magnification: float) -> int:
        """Find the deep-zoom level closest to a target objective magnification.

        Args:
            magnification: Target magnification, e.g. ``20`` for 20x.

        Returns:
            The deep-zoom level index. Falls back to the highest-resolution
            level if the slide does not report its objective power.
        """
        import openslide

        highest_level = self._generator.level_count - 1
        try:
            slide_magnification = int(
                self.slide.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER]
            )
        except (KeyError, ValueError):
            return highest_level
        level_offset = math.floor((slide_magnification / magnification) / 2)
        return highest_level - level_offset


def map_to_level0(
    point: tuple[int, int],
    level0_dimensions: tuple[int, int],
    scale_factor: float,
) -> tuple[int, int]:
    """Map a coordinate in a downscaled overview back to level-0 slide coordinates.

    Args:
        point: An ``(x, y)`` coordinate in the downscaled image.
        level0_dimensions: The slide's ``(width, height)`` at level 0.
        scale_factor: The downsample factor the point's coordinate space used.

    Returns:
        The corresponding ``(x, y)`` coordinate at level 0.
    """
    small_x, small_y = point
    large_w, large_h = level0_dimensions
    large_x = round(
        (large_w / scale_factor)
        / math.floor(large_w / scale_factor)
        * (scale_factor * small_x)
    )
    large_y = round(
        (large_h / scale_factor)
        / math.floor(large_h / scale_factor)
        * (scale_factor * small_y)
    )
    return large_x, large_y
