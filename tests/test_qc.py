import dataclasses
import json

import numpy as np
import pytest
from pen_upstream import UPSTREAM, boundary_grid, pen_mask

from he_preprocessing.qc.cells import (
    Point,
    TileCoords,
    check_cell_in_tile,
    get_cell_coords,
    get_tile_coords,
)
from he_preprocessing.qc.pens import PENS_RGB, pen_percent

TILE = "tile_3 (x=100, y=200, w=400, h=400)"


def _cell(tmp_path, x, y):
    path = tmp_path / "cell.json"
    path.write_text(json.dumps({"nucleusCentroid": {"x": x, "y": y}, "cellID": 1}))
    return str(path)


def _image():
    img = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    img.flags.writeable = False
    return img


# First threshold of each pen colour in PENS_RGB, and a pixel that satisfies it.
PEN_PIXELS = {
    "red": (200, 50, 60),
    "green": (50, 200, 200),
    "blue": (10, 10, 250),
}


def _tile_with(color, k):
    img = np.full((10, 10, 3), 255, dtype=np.uint8)
    img.reshape(-1, 3)[:k] = PEN_PIXELS[color]
    img.flags.writeable = False
    return img


@pytest.mark.parametrize("color", ["red", "green", "blue"])
@pytest.mark.parametrize("k", [0, 1, 7, 50, 100])
def test_pen_percent_known_pixel_counts(color, k):
    assert pen_percent(_tile_with(color, k), color) == pytest.approx(k / 100)


@pytest.mark.parametrize("color", ["red", "green", "blue"])
def test_pen_percent_no_pen_pixels_is_zero(color):
    white = np.full((10, 10, 3), 255, dtype=np.uint8)
    assert pen_percent(white, color) == 0.0


@pytest.mark.parametrize("color", ["red", "green", "blue"])
def test_pen_percent_is_fraction(color):
    value = pen_percent(_image(), color)
    assert 0.0 <= value <= 1.0


def test_pen_percent_unknown_colour_raises_valueerror():
    assert "black" not in PENS_RGB
    with pytest.raises(ValueError, match="black"):
        pen_percent(_image(), "black")


def test_pen_percent_does_not_modify_input():
    img = _tile_with("red", 30)
    before = img.copy()
    pen_percent(img, "red")
    assert np.array_equal(img, before)


@pytest.mark.parametrize("color", list(UPSTREAM))
def test_pens_rgb_equals_upstream(color):
    assert PENS_RGB[color] == UPSTREAM[color]


@pytest.mark.parametrize("color", list(UPSTREAM))
def test_pen_percent_matches_upstream_thresholds_on_boundary_grid(color):
    grid = boundary_grid(color)
    assert pen_percent(grid, color) == pytest.approx(pen_mask(grid, color).mean())


def test_pen_percent_blue_ignores_pixel_only_the_old_range_caught():
    # (100, 200, 220) satisfied only the old (145, 210, 210): upstream has
    # (145, 180, 210), and no other blue triple matches it.
    img = np.full((10, 10, 3), (100, 200, 220), dtype=np.uint8)
    assert not pen_mask(img, "blue").any()
    assert pen_percent(img, "blue") == 0.0


def test_get_tile_coords_int():
    coords = get_tile_coords(TILE)
    assert isinstance(coords, TileCoords)
    assert dataclasses.asdict(coords) == {"x": 100, "y": 200, "w": 400, "h": 400}
    assert isinstance(coords.x, int)


def test_get_tile_coords_float():
    coords = get_tile_coords("tile_7 (x=10.5, y=20, w=64, h=64.25)")
    assert dataclasses.asdict(coords) == {"x": 10.5, "y": 20, "w": 64, "h": 64.25}
    assert isinstance(coords.x, float)
    assert isinstance(coords.y, int)


def test_get_cell_coords(tmp_path):
    coords = get_cell_coords(_cell(tmp_path, 150.5, 250))
    assert isinstance(coords, Point)
    assert dataclasses.asdict(coords) == {"x": 150.5, "y": 250}


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (150, 250, True),
        (100, 200, True),
        (500, 600, True),
        (99, 250, False),
        (501, 250, False),
        (150, 199, False),
        (150, 601, False),
    ],
)
def test_check_cell_in_tile(tmp_path, x, y, expected):
    assert check_cell_in_tile(TILE, _cell(tmp_path, x, y)) is expected


def test_get_tile_coords_ignores_extra_keys():
    coords = get_tile_coords("tile (x=1, y=2, w=3, h=4, d=2.5)")
    assert dataclasses.asdict(coords) == {"x": 1, "y": 2, "w": 3, "h": 4}


def test_get_tile_coords_rejects_missing_keys():
    with pytest.raises(ValueError, match="missing: h"):
        get_tile_coords("tile (x=1, y=2, w=3)")
