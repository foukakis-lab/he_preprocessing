"""Reader for reference outputs written by the capture harness.

Format (defined by ``docs/rewrite/reference/capture.py``, re-implemented here,
never imported): a compressed ``.npz`` whose ``__structure__`` key holds JSON
describing how to rebuild the saved object from the other arrays.

Node types: ``nd`` (array), ``npscalar``, ``py`` (bool/int/float/complex),
``str``, ``none``, ``list``, ``tuple``, ``dict`` (str/int keys), ``pil``
(array + mode, palette for mode P), ``ma`` (masked array), ``masked``
(the ``np.ma.masked`` constant).

Masked arrays: ``__fill__`` is ignored. The capture loader restores the fill
value cast to the data dtype (uint8 default 999999 becomes 63), so a rebuilt
masked array gets numpy's default fill value and comparisons use only data
and mask.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

STRUCTURE_KEY = "__structure__"

_PY_TYPES: dict[str, type] = {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
}


def load(path: str | Path) -> Any:
    """Rebuild the object saved in a reference ``.npz`` (dtypes preserved)."""
    with np.load(str(path), allow_pickle=False) as z:
        structure = json.loads(str(z[STRUCTURE_KEY][()]))
        return _rebuild(structure, z)


def _rebuild(node: dict[str, Any], z: Any) -> Any:
    t = node["t"]
    if t == "none":
        return None
    if t == "str":
        return node["v"]
    if t == "nd":
        return z[node["k"]]
    if t == "npscalar":
        return z[node["k"]][()]
    if t == "masked":
        return np.ma.masked
    if t == "ma":
        # node["fill"] is deliberately not read (see module docstring).
        return np.ma.MaskedArray(z[node["k"]], mask=z[node["mask"]])
    if t == "py":
        return _PY_TYPES[node["type"]](z[node["k"]][()])
    if t == "pil":
        from PIL import Image

        img = Image.fromarray(z[node["k"]], mode=node["mode"])
        if "palette" in node:
            img.putpalette(z[node["palette"]].tolist())
        return img
    if t in ("list", "tuple"):
        items = [_rebuild(n, z) for n in node["items"]]
        return items if t == "list" else tuple(items)
    if t == "dict":
        return {item["key"]: _rebuild(item["v"], z) for item in node["items"]}
    raise ValueError(f"unknown node type {t!r}")
