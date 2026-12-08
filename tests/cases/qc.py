"""Reference cases for he_preprocessing.qc (pens, cell coordinates)."""

import dataclasses
import json

from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing.qc.cells import (
    check_cell_in_tile,
    get_cell_coords,
    get_tile_coords,
)
from he_preprocessing.qc.pens import pen_percent

_PEN = "he_preprocessing.quality_control.pens.pen_percent"
_TILE = "tile_3 (x=100, y=200, w=400, h=400)"
_TILE_FLOAT = "tile_7 (x=10.5, y=20, w=64, h=64.25)"

_BLACK_REASON = "ValueError: unknown colour (D16); unit-tested"


def _write_cell(directory, x, y):
    path = f"{directory}/cell.json"
    with open(path, "w") as f:
        json.dump({"nucleusCentroid": {"x": x, "y": y}, "cellID": 1}, f)
    return path


def _tile_coords(tile_name):
    return lambda images, name: dataclasses.asdict(get_tile_coords(tile_name))


def _cell_coords(images, name):
    with inputs.tempdir() as d:
        return dataclasses.asdict(get_cell_coords(_write_cell(d, 150.5, 250)))


def _cell_in_tile(x, y):
    def call(images, name):
        with inputs.tempdir() as d:
            return check_cell_in_tile(_TILE, _write_cell(d, x, y))

    return call


def _pen(color, reason=None):
    return RefCase(
        _PEN,
        color,
        inputs.ALL,
        lambda images, name: pen_percent(images[name], color),
        no_reference={n: reason for n in inputs.ALL} if reason else {},
    )


SYNTHETIC = [
    _pen("red"),
    _pen("green"),
    _pen("blue"),
    _pen("black", _BLACK_REASON),
    RefCase("get_tile_coords", "default", None, _tile_coords(_TILE)),
    RefCase("get_tile_coords", "float", None, _tile_coords(_TILE_FLOAT)),
    RefCase("get_cell_coords", "default", None, _cell_coords),
    RefCase("check_cell_in_tile", "inside", None, _cell_in_tile(150, 250)),
    RefCase("check_cell_in_tile", "edge", None, _cell_in_tile(500, 600)),
    RefCase("check_cell_in_tile", "outside_x", None, _cell_in_tile(99, 250)),
    RefCase("check_cell_in_tile", "outside_y", None, _cell_in_tile(150, 601)),
]
