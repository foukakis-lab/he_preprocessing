"""Cell and tile coordinates."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class TileCoords:
    """
    Position and size of a tile, in the units used in the tile filename.

    Attributes:
      x: Horizontal start of the tile.
      y: Vertical start of the tile.
      w: Width of the tile.
      h: Height of the tile.
    """

    x: int | float
    y: int | float
    w: int | float
    h: int | float


@dataclass(frozen=True)
class Point:
    """
    A point, such as the center of a nucleus.

    Attributes:
      x: Horizontal position.
      y: Vertical position.
    """

    x: int | float
    y: int | float


def check_cell_in_tile(tile_name: str, cell_path: str) -> bool:
    """
    Check whether the nucleus centroid of a cell lies inside a tile.

    Points on the tile border count as inside.

    Args:
      tile_name: Tile filename, in the form read by `get_tile_coords`.
      cell_path: Path of the cell JSON file, read by `get_cell_coords`.
    Returns:
      True if the centroid is inside the tile, otherwise False.
    Raises:
      ValueError: If the tile name is not valid, see `get_tile_coords`.
      IndexError: If the tile name has no opening parenthesis.
      KeyError: If the JSON file has no `nucleusCentroid`, `x` or `y`.
    """
    tile_coords = get_tile_coords(tile_name)
    cell_coords = get_cell_coords(cell_path)

    if tile_coords.x <= cell_coords.x <= tile_coords.x + tile_coords.w:
        if tile_coords.y <= cell_coords.y <= tile_coords.y + tile_coords.h:
            return True
    return False


def get_tile_coords(tile_name: str) -> TileCoords:
    """
    Read the position and size of a tile from its filename.

    Args:
      tile_name: Filename with the values in parentheses, for example
        `tile (x=100, y=200, w=64, h=64)`.
    Returns:
      `TileCoords` with each value as an int, or as a float if it is not written as
      an integer. Other `name=number` entries (for example `d=1`) are ignored.
    Raises:
      ValueError: If one of x, y, w, h is missing, or any entry is not
        `name=number`.
      IndexError: If the name has no opening parenthesis.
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
    Read the centroid of a cell's nucleus from a JSON file.

    Args:
      cell_path: Path of a JSON file with a `nucleusCentroid` object that has `x`
        and `y`.
    Returns:
      `Point` with the centroid position.
    Raises:
      KeyError: If `nucleusCentroid`, `x` or `y` is missing.
    """
    with open(cell_path) as f:
        centroid = json.load(f)["nucleusCentroid"]
    return Point(x=centroid["x"], y=centroid["y"])
