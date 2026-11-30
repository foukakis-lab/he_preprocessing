import json

import numpy as np
import pytest
from dotmap import DotMap

from he_preprocessing.qc.cells import (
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


@pytest.mark.parametrize("color", ["red", "green", "blue"])
def test_pen_percent_raises_until_s18(color):
    with pytest.raises(AttributeError):
        pen_percent(_image(), color)


def test_pen_percent_unknown_colour_raises_keyerror():
    assert "black" not in PENS_RGB
    with pytest.raises(KeyError):
        pen_percent(_image(), "black")


def test_pen_percent_does_not_modify_input():
    img = _image()
    before = img.copy()
    with pytest.raises(AttributeError):
        pen_percent(img, "red")
    assert np.array_equal(img, before)


def test_get_tile_coords_int():
    coords = get_tile_coords(TILE)
    assert isinstance(coords, DotMap)
    assert coords.toDict() == {"x": 100, "y": 200, "w": 400, "h": 400}
    assert isinstance(coords.x, int)


def test_get_tile_coords_float():
    coords = get_tile_coords("tile_7 (x=10.5, y=20, w=64, h=64.25)")
    assert coords.toDict() == {"x": 10.5, "y": 20, "w": 64, "h": 64.25}
    assert isinstance(coords.x, float)
    assert isinstance(coords.y, int)


def test_get_cell_coords(tmp_path):
    coords = get_cell_coords(_cell(tmp_path, 150.5, 250))
    assert isinstance(coords, DotMap)
    assert coords.toDict() == {"x": 150.5, "y": 250}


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
