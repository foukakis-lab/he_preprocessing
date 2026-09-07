"""Tile/cell coordinate geometry and per-class cell-mask rendering.

Ports ``quality_control.cells`` and the QuPath cell-export mask generators
that were duplicated near-identically as ``filter.generate_tile_cell_mask``
and ``filter.generate_cell_mask`` in the pre-1.0 ``filter.filter`` module.
Both read the same QuPath ``cells_info*.csv`` export schema (columns
``cellClass``, ``coreID``, ``cellID``, ``nucleus_roi_x/y``, ``cell_roi_x/y``)
and differ only in whether cell coordinates come from a per-tile or a
per-slide CSV; :func:`render_cell_masks` takes the already-loaded table and a
size, so both call sites become one function plus a small amount of
path-parsing glue left to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing._logging import get_logger
from he_preprocessing.constants import CELL_CLASS_COLORS

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

    from he_preprocessing._typing import RGBImage

_LOG = get_logger(__name__)

__all__ = [
    "TileBox",
    "cell_in_tile",
    "parse_tile_coords",
    "render_cell_masks",
]


@dataclass(frozen=True, slots=True)
class TileBox:
    """A tile's pixel bounding box, as encoded in its filename.

    Attributes:
        x: Left edge, in slide pixel coordinates.
        y: Top edge, in slide pixel coordinates.
        width: Tile width in pixels.
        height: Tile height in pixels.
    """

    x: int
    y: int
    width: int
    height: int

    def contains(self, point_x: float, point_y: float) -> bool:
        """Whether a slide-coordinate point falls inside this box.

        Args:
            point_x: X coordinate, in the same units as :attr:`x`.
            point_y: Y coordinate, in the same units as :attr:`y`.

        Returns:
            ``True`` if the point is within the box (inclusive of edges).
        """
        return (
            self.x <= point_x <= self.x + self.width
            and self.y <= point_y <= self.y + self.height
        )


def parse_tile_coords(tile_name: str) -> TileBox:
    """Parse a tile's bounding box from a QuPath-style filename.

    Expects a segment like ``(x=1024,y=2048,w=512,h=512)`` in ``tile_name``.

    Args:
        tile_name: A tile filename or path containing the coordinate segment.

    Returns:
        The parsed :class:`TileBox`.

    Raises:
        ValueError: If the expected ``(k=v, ...)`` segment is not found or a
            value is not numeric.

    Example:
        >>> parse_tile_coords("slide-tile_1 (x=10,y=20,w=512,h=512).png")
        TileBox(x=10, y=20, width=512, height=512)
    """
    try:
        segment = tile_name.split("(")[1].split(")", maxsplit=1)[0]
        values = {}
        for entry in segment.split(","):
            key, value = entry.split("=")
            values[key.strip()] = float(value.strip())
    except (IndexError, ValueError) as exc:
        msg = f"Could not parse tile coordinates from {tile_name!r}"
        raise ValueError(msg) from exc
    return TileBox(
        x=int(values["x"]),
        y=int(values["y"]),
        width=int(values["w"]),
        height=int(values["h"]),
    )


def cell_in_tile(tile: TileBox, cell_x: float, cell_y: float) -> bool:
    """Whether a cell's nucleus centroid falls inside a tile's bounding box.

    Args:
        tile: The tile's bounding box.
        cell_x: Nucleus centroid X coordinate, in slide pixel coordinates.
        cell_y: Nucleus centroid Y coordinate, in slide pixel coordinates.

    Returns:
        ``True`` if the point is within the tile.
    """
    return tile.contains(cell_x, cell_y)


def _parse_roi(raw: str) -> np.ndarray:
    """Parse a QuPath ``"[1.0, 2.0, 3.0]"``-style ROI coordinate string."""
    inner = raw.split("[")[1].split("]", maxsplit=1)[0]
    return np.array([float(v) for v in inner.split(",")])


def render_cell_masks(
    cells: pd.DataFrame,
    *,
    width: int,
    height: int,
    origin_x: float,
    origin_y: float,
    downsample: float,
    class_colors: dict[str, tuple[int, int, int]] = CELL_CLASS_COLORS,
) -> tuple[RGBImage, RGBImage]:
    """Render per-class nucleus and cell masks from a QuPath cell export.

    Reproduces the pre-1.0 ``generate_tile_cell_mask``/``generate_cell_mask``
    rendering: each cell's polygon is filled with its class colour, in a
    coordinate frame flipped both vertically and horizontally relative to the
    slide (matching those functions' ``FLIP_TOP_BOTTOM`` + ``FLIP_LEFT_RIGHT``
    composition, which is a 180-degree rotation).

    Args:
        cells: A QuPath cell-export table with columns ``cellClass``,
            ``coreID``, ``cellID``, ``nucleus_roi_x``, ``nucleus_roi_y``,
            ``cell_roi_x``, ``cell_roi_y`` (the last two may be missing or
            ``NaN`` per row, in which case the nucleus ROI is reused).
        width: Output mask width, in pixels, before downsampling is applied
            (i.e. the tile or tissue-region width in slide pixels).
        height: Output mask height, in pixels, before downsampling.
        origin_x: X coordinate, in slide pixels, of the region's far edge used
            as the rendering origin (the pre-1.0 code used ``tile_x + tile_w``
            for tiles, and the tissue region's ``x + w`` for whole slides).
        origin_y: Y coordinate, in slide pixels, of the region's far edge.
        downsample: Divides both the region size and every coordinate before
            rendering.
        class_colors: RGB colour per ``cellClass`` value.

    Returns:
        A ``(nucleus_mask, cell_mask)`` pair, each an ``(H, W, 3)`` ``uint8``
        RGB image where ``H = round(height / downsample)`` and similarly for ``W``.

    Raises:
        MissingDependencyError: If ``shapely`` is not installed.
    """
    from PIL import Image, ImageDraw
    from shapely import geometry

    origin_x, origin_y = origin_x / downsample, origin_y / downsample
    out_width, out_height = int(width // downsample), int(height // downsample)
    nucleus_layer = Image.new("RGB", (out_width, out_height), "#000000")
    cell_layer = Image.new("RGB", (out_width, out_height), "#000000")
    nucleus_draw, cell_draw = ImageDraw.Draw(nucleus_layer), ImageDraw.Draw(cell_layer)

    # .to_dict("records") rather than .itertuples(): the namedtuple itertuples()
    # returns has a dynamic, per-DataFrame field set that pandas-stubs cannot
    # type precisely, which makes every attribute access on it fail strict
    # type-checking.
    for row_dict in cells.to_dict(orient="records"):
        cell_class = row_dict["cellClass"]
        color = class_colors.get(cell_class)
        if color is None:
            _LOG.warning(
                "Skipping cell %s:%s with unknown class %r",
                row_dict.get("coreID"),
                row_dict.get("cellID"),
                cell_class,
            )
            continue

        try:
            nucleus_x = _parse_roi(row_dict["nucleus_roi_x"])
            nucleus_y = _parse_roi(row_dict["nucleus_roi_y"])
        except (KeyError, IndexError, ValueError):
            _LOG.warning(
                "Skipping cell %s:%s with unparseable nucleus ROI",
                row_dict.get("coreID"),
                row_dict.get("cellID"),
            )
            continue

        try:
            cell_x = _parse_roi(row_dict["cell_roi_x"])
            cell_y = _parse_roi(row_dict["cell_roi_y"])
        except (KeyError, IndexError, ValueError, TypeError):
            cell_x, cell_y = nucleus_x, nucleus_y

        for draw, poly_x, poly_y in (
            (nucleus_draw, nucleus_x, nucleus_y),
            (cell_draw, cell_x, cell_y),
        ):
            polygon = geometry.Polygon(np.stack([poly_x, poly_y], axis=1))
            boundary_x, boundary_y = polygon.exterior.xy
            points = [
                (
                    round(origin_x - px / downsample),
                    round(origin_y - py / downsample),
                )
                for px, py in zip(boundary_x, boundary_y, strict=True)
            ]
            draw.polygon(points, fill=color, outline=color)

    def _flip(image: Image.Image) -> RGBImage:
        return np.array(image.transpose(Image.Transpose.ROTATE_180))

    return _flip(nucleus_layer), _flip(cell_layer)
