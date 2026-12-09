"""Reader and writer for reference outputs in the capture harness format.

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
and mask. The writer still stores ``__fill__`` (as capture does); the hash
leaves it out (see ``content_hash``).

``save(obj, path)`` writes what capture's ``save_output`` writes: the same
structure JSON (``sort_keys``) and the same arrays under the same keys, in a
compressed ``.npz``. ``load(save(obj, path))`` rebuilds ``obj``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

STRUCTURE_KEY = "__structure__"
FILL = "__fill__"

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

        arr, mode = z[node["k"]], node["mode"]
        # mode "1": a bool array; passing mode="1" would read it as packed bits
        img = Image.fromarray(arr) if mode == "1" else Image.fromarray(arr, mode=mode)
        if "palette" in node:
            img.putpalette(z[node["palette"]].tolist())
        return img
    if t in ("list", "tuple"):
        items = [_rebuild(n, z) for n in node["items"]]
        return items if t == "list" else tuple(items)
    if t == "dict":
        return {item["key"]: _rebuild(item["v"], z) for item in node["items"]}
    raise ValueError(f"unknown node type {t!r}")


# --------------------------------------------------------------------------
# writer (capture's flatten / encode / _write, re-implemented)


class Unserialisable(Exception):
    """The object has a part the capture encoding cannot hold."""


def _child(prefix: str, name: str) -> str:
    return name if prefix == "" else prefix + "." + name


def _store(arrays: dict[str, np.ndarray], key: str, value: Any) -> str:
    key = key or "value"
    if key in arrays or key == STRUCTURE_KEY:
        raise Unserialisable(f"key collision at {key!r}")
    arr = np.array(value, copy=True)
    if arr.dtype.hasobject:
        raise Unserialisable(f"object array at {key!r}")
    arrays[key] = arr
    return key


def _flatten(obj: Any, prefix: str, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    from PIL import Image

    if obj is None:
        return {"t": "none"}
    if isinstance(obj, Image.Image):
        node = {
            "t": "pil",
            "mode": obj.mode,
            "k": _store(arrays, prefix, np.asarray(obj)),
        }
        palette = obj.getpalette() if obj.mode == "P" else None
        if palette is not None:
            pal = np.asarray(palette, np.uint8)
            node["palette"] = _store(arrays, _child(prefix, "__palette__"), pal)
        return node
    if obj is np.ma.masked or isinstance(obj, np.ma.core.MaskedConstant):
        return {"t": "masked"}
    if isinstance(obj, np.ma.MaskedArray):
        return {
            "t": "ma",
            "k": _store(arrays, prefix, np.ma.getdata(obj)),
            "mask": _store(arrays, _child(prefix, "__mask__"), np.ma.getmaskarray(obj)),
            "fill": _store(arrays, _child(prefix, FILL), np.asarray(obj.fill_value)),
        }
    if isinstance(obj, np.ndarray):
        return {"t": "nd", "k": _store(arrays, prefix, obj)}
    if isinstance(obj, np.generic):
        return {"t": "npscalar", "k": _store(arrays, prefix, obj)}
    if isinstance(obj, (bool, int, float, complex)):
        name = type(obj).__name__
        if name not in _PY_TYPES:  # capture would write a file it cannot load
            raise Unserialisable(f"{name} at {prefix or 'value'!r}")
        return {"t": "py", "type": name, "k": _store(arrays, prefix, obj)}
    if isinstance(obj, str):
        return {"t": "str", "v": obj}
    if isinstance(obj, (tuple, list)):
        kind = "list" if isinstance(obj, list) else "tuple"
        items = [_flatten(v, _child(prefix, str(i)), arrays) for i, v in enumerate(obj)]
        return {"t": kind, "items": items}
    if isinstance(obj, dict):
        entries = []
        for k, v in obj.items():
            if isinstance(k, bool) or not isinstance(k, (str, int)):
                where = prefix or "value"
                raise Unserialisable(
                    f"dict key of type {type(k).__name__} at {where!r}"
                )
            entries.append({"key": k, "v": _flatten(v, _child(prefix, str(k)), arrays)})
        return {"t": "dict", "items": entries}
    where = prefix or "value"
    raise Unserialisable(f"cannot serialise {type(obj).__name__} at {where!r}")


def encode(obj: Any) -> tuple[str, dict[str, np.ndarray]]:
    """``obj`` -> (structure JSON string, arrays by key); as capture's ``encode``."""
    arrays: dict[str, np.ndarray] = {}
    structure = _flatten(obj, "", arrays)
    return json.dumps(structure, sort_keys=True), arrays


def save(obj: Any, path: str | Path) -> Path:
    """Write ``obj`` to ``path`` (exactly that name) in the capture encoding.

    Written to a temporary file next to ``path`` first, then renamed, so an
    interrupted write never leaves a half-written reference. Returns ``path``.
    """
    structure, arrays = encode(obj)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload: dict[str, Any] = {**arrays, STRUCTURE_KEY: np.array(structure)}
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(tmp, path)
    return path


def content_hash(obj: Any) -> str:
    """sha256 of an output's content, independent of the zip/npz byte layout.

    Recipe (``structure, arrays = encode(obj)``)::

        h = sha256(b"structure\\0" + structure.encode("utf-8") + b"\\0")
        for key in sorted(arrays), skipping masked-array fill values
                (keys named by an "ma" node's "fill"; the reader ignores them):
            a = np.ascontiguousarray(arrays[key])
            h.update(json.dumps([key, a.dtype.str, list(a.shape)]).encode() + b"\\0")
            h.update(a.tobytes())
        return h.hexdigest()

    ``structure`` is the sorted-keys JSON that is stored in the file, so
    ``content_hash(load(save(obj, p))) == content_hash(obj)``. ``dtype.str``
    carries the byte order (``"<f8"``). Dict item order is part of the
    structure, so the same dict built in another order hashes differently.
    """
    structure, arrays = encode(obj)
    fills = set(_fill_keys(json.loads(structure)))
    h = hashlib.sha256(b"structure\0" + structure.encode("utf-8") + b"\0")
    for key in sorted(arrays):
        if key in fills:
            continue
        a = np.ascontiguousarray(arrays[key])
        h.update(json.dumps([key, a.dtype.str, list(a.shape)]).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def file_hash(path: str | Path) -> str:
    """``content_hash`` of a saved reference."""
    return content_hash(load(path))


def _fill_keys(node: dict[str, Any]) -> list[str]:
    if node["t"] == "ma":
        return [node["fill"]]
    if node["t"] in ("list", "tuple"):
        return [k for n in node["items"] for k in _fill_keys(n)]
    if node["t"] == "dict":
        return [k for item in node["items"] for k in _fill_keys(item["v"])]
    return []
