"""Inputs for the case tables: the synthetic images, the manifests' input lists
and their recipe helpers.

Re-implemented from ``docs/rewrite/reference/manifest_util.py``,
``manifest_filter.py`` and ``manifest_norm.py`` (never imported). Only the
parts that build inputs are here, with the capture's dtypes, shapes and
values; the old calls themselves are what the tables replace. Things a recipe
does inline (``img / 255.0``, ``img[None]``, ``np.rot90`` stacks, the filter
configs) are copied into the case's ``call`` instead.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from .report import REFERENCE

SYNTHETIC_INPUTS = REFERENCE / "synthetic" / "inputs"
SLIDE_ENV = "HE_PUBLIC_SLIDE"

# --------------------------------------------------------------------------
# input lists (manifest_util, manifest_image/_filter)

ALL = (
    "black", "blurred", "he_01", "he_02", "he_03", "he_dark", "he_light",
    "near_white", "no_tissue", "nonsquare_200x300", "pen_blue", "pen_green",
    "pen_red", "saturated", "tiny_16", "white",
)  # fmt: skip
HEAVY = (
    "black", "he_01", "he_03", "he_dark", "he_light", "nonsquare_200x300",
    "pen_red", "saturated", "tiny_16", "white",
)  # fmt: skip
HE = ("he_01", "he_03", "nonsquare_200x300")  # manifest_image/_filter "HE"
FIT_IMAGE = "he_01"
NORM = ("he_02", "he_03", "he_light", "he_dark", "white", "black")

# Reasons for no_reference of pairs the capture excluded (status "excluded").
TINY_EXCLUDED = {
    "tiny_16": "excluded at capture: native crash in old rgb2gray_2 "
    "(21x21 binary_fill_holes structure on a 16x16 image)"
}
VAHADANE_EXCLUDED = {
    n: "excluded at capture: spams.trainDL segfaults when no pixel is non-white"
    for n in ("white", "near_white", "no_tissue")
}


def restrict(reasons: dict[str, str], names: tuple[str, ...]) -> dict[str, str]:
    """The reasons for ``names`` only, e.g. ``restrict(VAHADANE_EXCLUDED, NORM)``
    (capture ignored excluded names outside a case's inputs; RefCase does not)."""
    return {n: r for n, r in reasons.items() if n in names}


def load_images(directory: str | Path = SYNTHETIC_INPUTS) -> dict[str, np.ndarray]:
    """Every ``*.png`` by stem, as read-only arrays (like capture's loader)."""
    images = {}
    for p in sorted(Path(directory).glob("*.png")):
        with Image.open(p) as im:
            arr = np.array(im)
        arr.flags.writeable = False
        images[p.stem] = arr
    return images


def slide_path() -> str:
    """The public slide (``HE_PUBLIC_SLIDE``), for slide cases' ``call``."""
    path = os.environ.get(SLIDE_ENV)
    if not path:
        raise RuntimeError(f"{SLIDE_ENV} is not set")
    return path


# --------------------------------------------------------------------------
# masks and fixed values (manifest_util)

# Ruifrok-Johnston H and E optical-density vectors, rows normalised.
_HE = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
RUIFROK_HE = _HE / np.linalg.norm(_HE, axis=1)[:, None]


def gray_mask(img: np.ndarray, thresh: float = 200) -> np.ndarray:
    """Bool mask: True where the mean intensity is below ``thresh``."""
    a = np.asarray(img)
    g = a.mean(axis=2) if a.ndim == 3 else a
    return g < thresh


def gray_u8(img: np.ndarray) -> np.ndarray:
    """uint8 grayscale: rounded channel mean.

    Note: the ``mask_gray`` and ``pad_image_gray*`` recipes truncate instead
    (``img.mean(axis=2).astype(np.uint8)``); copy that inline.
    """
    a = np.asarray(img)
    if a.ndim == 3:
        return a.mean(axis=2).round().astype(np.uint8)
    return a.astype(np.uint8)


def roi_left_half(img: np.ndarray) -> np.ndarray:
    """uint8 ROI mask, 255 on the left half (the ``*_roi_left_half`` recipes)."""
    roi = np.zeros(img.shape[:2], np.uint8)
    roi[:, : img.shape[1] // 2] = 255
    return roi


# --------------------------------------------------------------------------
# files (manifest_util): recipes work in a temp cwd with relative paths


@contextlib.contextmanager
def tempdir() -> Iterator[str]:
    """Work in a fresh temp dir; yields ``"."`` (the cwd until exit)."""
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="he_case_") as d:
        os.chdir(d)
        try:
            yield "."
        finally:
            os.chdir(cwd)


def write_png(directory: str, img: np.ndarray, name: str = "image.png") -> str:
    path = os.path.join(directory, name)
    Image.fromarray(np.asarray(img)).save(path)
    return path


def listing(directory: str) -> list[str]:
    """Sorted relative file paths under ``directory``."""
    out = []
    for dirpath, _, files in os.walk(directory):
        for f in files:
            out.append(os.path.relpath(os.path.join(dirpath, f), directory))
    return sorted(out)


# --------------------------------------------------------------------------
# QuPath-style cell CSV fixtures (manifest_filter)

CELL_COLS = [
    "cellID", "coreID", "cellClass", "nucleus_roi_x", "nucleus_roi_y",
    "cell_roi_x", "cell_roi_y",
]  # fmt: skip


def _poly(cx: float, cy: float, r: float, n: int = 8) -> tuple[str, str]:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs = ["%.1f" % v for v in cx + r * np.cos(a)]  # noqa: UP031 (capture format)
    ys = ["%.1f" % v for v in cy + r * np.sin(a)]  # noqa: UP031
    return "[" + ",".join(xs) + "]", "[" + ",".join(ys) + "]"


def cell_rows(x0: float, y0: float) -> list[list[object]]:
    """Rows for 4 classes plus one unknown class (old code skips it)."""
    rows: list[list[object]] = []
    classes = (
        ("Tumor", 60, 60), ("Stroma", 200, 80), ("Immune cells", 120, 250),
        ("Other", 300, 300), ("Unknown", 150, 150),
    )  # fmt: skip
    for i, (cls, dx, dy) in enumerate(classes):
        nx, ny = _poly(x0 + dx, y0 + dy, 12)
        cx, cy = _poly(x0 + dx, y0 + dy, 30)
        rows.append([i + 1, "core1", cls, nx, ny, cx, cy])
    return rows


def _write_cells(path: str, rows: list[list[object]]) -> None:
    import pandas as pd

    pd.DataFrame(rows, columns=CELL_COLS).to_csv(path, index=False)


def tile_fixture(root: str) -> str:
    """``<root>/core/ds_4.0/a/tiles/tile_3 (...).png`` plus its cells CSV."""
    tiles = os.path.join(root, "core", "ds_4.0", "a", "tiles")
    os.makedirs(tiles)
    csv_dir = os.path.join(root, "core", "ds_4.0", "a", "tile_cells_csv")
    os.makedirs(csv_dir)
    _write_cells(os.path.join(csv_dir, "cells_info_tile_3.csv"), cell_rows(100, 200))
    img = os.path.join(tiles, "tile_3 (x=100,y=200,w=400,h=400,).png")
    open(img, "w").close()
    return img


def core_fixture(root: str) -> str:
    """``<root>/core/`` with cells_info.csv, tissue_coordinates.csv and an
    empty ``ds_4.0/a/b/img.png`` (returned)."""
    import pandas as pd

    core = os.path.join(root, "core")
    img_dir = os.path.join(core, "ds_4.0", "a", "b")
    os.makedirs(img_dir)
    _write_cells(os.path.join(core, "cells_info.csv"), cell_rows(0, 0))
    pd.DataFrame([[0, 0, 400, 400]], columns=["x", "y", "w", "h"]).to_csv(
        os.path.join(core, "tissue_coordinates.csv"), index=False
    )
    img = os.path.join(img_dir, "img.png")
    open(img, "w").close()
    return img


# --------------------------------------------------------------------------
# normaliser reference CSVs and the cell JSON (manifest_norm)

SLIDE_ID = "slide_1"
REINHARD_MEANS = [75.0, 20.0, -12.0]
REINHARD_STDS = [12.0, 7.0, 5.0]
MACENKO_MAXC = [1.2, 0.8]
TILE_NAME = "tile_3 (x=100, y=200, w=400, h=400)"


def stain_csv_row(method: str) -> dict[str, float]:
    row: dict[str, float] = {}
    if method == "macenko":
        row.update({f"he_matrix_{i}": v for i, v in enumerate(RUIFROK_HE.ravel())})
        row.update({f"saturation_vector_{i}": v for i, v in enumerate(MACENKO_MAXC)})
    elif method == "vahadane":
        row.update({f"stain_matrix_{i}": v for i, v in enumerate(RUIFROK_HE.ravel())})
    elif method == "reinhard":
        row.update({f"mean_{i}": v for i, v in enumerate(REINHARD_MEANS)})
        row.update({f"std_{i}": v for i, v in enumerate(REINHARD_STDS)})
    return row


def write_stain_csv(d: str, method: str, level: str) -> str:
    """``<d>/<method>_<level>.csv``; level "slide" adds a halved "other" row first."""
    import pandas as pd

    row: dict[str, object] = dict(stain_csv_row(method))
    if level == "slide":
        other = {k: (v * 0.5 if isinstance(v, float) else v) for k, v in row.items()}
        rows = [dict(other, slide="other"), dict(row, slide=SLIDE_ID)]
    else:
        rows = [row]
    path = os.path.join(d, f"{method}_{level}.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_cell_json(d: str, x: float, y: float) -> str:
    path = os.path.join(d, "cell.json")
    with open(path, "w") as f:
        json.dump({"nucleusCentroid": {"x": x, "y": y}, "cellID": 1}, f)
    return path
