"""Cell and tile coordinates."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class TileCoords:
    """Position and size of a tile, in the units of its filename."""

    x: int | float
    y: int | float
    w: int | float
    h: int | float


@dataclass(frozen=True)
class Point:
    """A point such as a nucleus centroid."""

    x: int | float
    y: int | float


def check_cell_in_tile(tile_name: str, cell_path: str) -> bool:
    """
    Check if cell is out of the tile's boundaries.

    Args:
        tile_name: Tile's filename.
        cell_path: Cell's filepath.

    Returns:
        boolean: True if cell in tile, else false
    """
    tile_coords = get_tile_coords(tile_name)
    cell_coords = get_cell_coords(cell_path)

    if tile_coords.x <= cell_coords.x <= tile_coords.x + tile_coords.w:
        if tile_coords.y <= cell_coords.y <= tile_coords.y + tile_coords.h:
            return True
    return False


def get_tile_coords(tile_name: str) -> TileCoords:
    """
    Get coordinates of a tile from its filename.

    Args:
        tile_name: Filename of the tile, e.g. ``tile (x=100, y=200, w=64, h=64)``.

    Returns:
        TileCoords(x, y, w, h); each value is an int, or a float if not an integer.
        Other entries in the name (e.g. ``d=``) are ignored.

    Raises:
        ValueError: if one of x, y, w, h is missing.
    """
    tile_coords = tile_name.split("(")[1].split(")")[0].split(",")
    coords: dict[str, int | float] = {}
    for entry in tile_coords:
        key, value = entry.split("=")
        try:
            coords[key.strip()] = int(value.strip())
        except ValueError:
            coords[key.strip()] = float(value.strip())
    missing = [key for key in ("x", "y", "w", "h") if key not in coords]
    if missing:
        raise ValueError(f"Tile name {tile_name!r} is missing: {', '.join(missing)}")
    return TileCoords(coords["x"], coords["y"], coords["w"], coords["h"])


def get_cell_coords(cell_path: str) -> Point:
    """
    Get coordinates for the centroid of the cell's nucleus.

    Args:
        cell_path: Filepath for the cell.json file.

    Returns:
        Point(x, y) from the ``nucleusCentroid`` entry.
    """
    with open(cell_path) as f:
        centroid = json.load(f)["nucleusCentroid"]
    return Point(x=centroid["x"], y=centroid["y"])
