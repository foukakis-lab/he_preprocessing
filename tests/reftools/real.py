"""Owner-only comparison with the real-slide reference (``HE_REAL_REFERENCE_DIR``).

Folder layout (written by ``docs/rewrite/reference/cluster/capture_tiles.py``)::

    tiles/tNNNN.png
    outputs/batch_*/report.json
    outputs/batch_*/<dir>/<tile>__<variant>.npz

``provenance.csv`` (tile id -> slide) is never opened. Everything here is
private-data safe by construction: results are counts, a max abs difference
and tile ids; exceptions are reduced to their type name; no path, slide name
or pixel value is put into any text this module produces.

How a registered case maps onto the capture (``capture_tiles.select_cases``):

- inputs equal to one of the manifests' lists (ALL, HEAVY, NORM, HE): run on
  every tile;
- inputs ``("he_01",)``: run on the fit tile only (the first tile in sorted
  order, ``t0001``);
- ``noinput`` (constants, slide cases), other fixed names, ``build_stack`` and
  ``singleprocess_apply_function [filters]``: not compared; they still get a
  table row whose notes give the reason.

A (dir, variant) that an approved fix or swap step changed (an ``update`` entry
of ``tests/reference_updates.py``; ``add`` entries stay neutral as before) is not
failed when its tiles differ: the tile counts as ``n_changed`` and the row says
"changed on purpose (<step ids>)". A row whose compared tiles all differ that
way is neutral; with some passing tiles it passes. A call that raises counts as
changed only if that registry entry is an ``update --expect-error`` (status
``error``). A change in type, dtype or shape counts as changed only when the
latest ``update`` entry of that key recorded exactly that problem string (e.g.
``root: dtype float64 != uint8``); any other structural change fails.

A case passes only if at least one tile was compared and none failed. Tiles
missing from every report (crashed batch) fail; old non-ok statuses are counted
in the notes, not failed.

``call(images, name)`` gets ``{<tile id>: tile, "he_01": fit tile}``: the
synthetic name ``he_01`` is the fit tile (normalisers are fitted on it), and
the current input is named by its tile id. Cases need no flag for this.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from . import compare, inputs, npz
from .cases import RefCase, images_for
from .report import OK, Entry, Report, split_key

REAL_ENV = "HE_REAL_REFERENCE_DIR"
FIT_NAME = "he_01"
_EVERY_LISTS = tuple(
    frozenset(x) for x in (inputs.ALL, inputs.HEAVY, inputs.NORM, inputs.HE)
)
Mode = Literal["every", "fit"]
REGISTRY = Path(__file__).resolve().parent.parent / "reference_updates.py"
Changed = Mapping[tuple[str, str], Sequence[str]]


def _updates(path: Path) -> list[dict[str, Any]]:
    ns: dict[str, Any] = {"__name__": "_reference_updates"}
    exec(compile(path.read_text(), str(path), "exec"), ns)  # as tools/refs.py
    return [u for u in ns["UPDATES"] if u["action"] == "update"]


def load_changed(path: Path = REGISTRY) -> dict[tuple[str, str], list[str]]:
    """(dir, variant) -> sorted step ids of every ``update`` entry touching it."""
    out: dict[tuple[str, str], set[str]] = {}
    for u in _updates(path):
        for k in u["keys"]:
            d, _, v = split_key(k["key"])
            out.setdefault((d, v), set()).add(u["step"])
    return {k: sorted(v) for k, v in out.items()}


def load_changed_errors(path: Path = REGISTRY) -> set[tuple[str, str]]:
    """(dir, variant) with an ``update`` key whose LATEST status is ``error``."""
    latest: dict[str, tuple[tuple[str, str], str]] = {}
    for u in _updates(path):  # entries are in the order they were applied
        for k in u["keys"]:
            d, _, v = split_key(k["key"])
            latest[k["key"]] = ((d, v), k["status"])
    return {dv for dv, status in latest.values() if status == "error"}


def load_changed_problems(
    path: Path = REGISTRY,
) -> dict[tuple[str, str], frozenset[str]]:
    """(dir, variant) -> structural problems recorded by the LATEST ``update``
    entry of each of its keys (``str(Diff)`` strings, e.g.
    ``"root: dtype float64 != uint8"``); pairs with none are omitted."""
    latest: dict[str, tuple[tuple[str, str], list[str]]] = {}
    for u in _updates(path):  # entries are in the order they were applied
        for k in u["keys"]:
            d, _, v = split_key(k["key"])
            latest[k["key"]] = ((d, v), k["problems"])
    out: dict[tuple[str, str], set[str]] = {}
    for dv, problems in latest.values():
        if problems:
            out.setdefault(dv, set()).update(problems)
    return {dv: frozenset(p) for dv, p in out.items()}


class FolderError(Exception):
    """The reference folder cannot be used; the message never holds a path."""


def not_compared(case: RefCase) -> str | None:
    """Why the capture did not run ``case`` on tiles (None: it did)."""
    if case.dir == "build_stack" or (
        case.dir == "singleprocess_apply_function" and case.variant == "filters"
    ):
        return "hard-coded synthetic names"
    if case.inputs is None:
        return "noinput case"
    if frozenset(case.inputs) in _EVERY_LISTS or tuple(case.inputs) == (FIT_NAME,):
        return None
    return "other fixed input names"


def tile_mode(case: RefCase) -> Mode | None:
    """Where the capture ran ``case``: every tile, the fit tile, or nowhere."""
    if not_compared(case) is not None:
        return None
    assert case.inputs is not None
    return "fit" if tuple(case.inputs) == (FIT_NAME,) else "every"


@dataclass
class Row:
    """One summary-table line (one case and variant).

    ``notes`` holds counts and reasons only (never messages, paths or names).
    """

    case: str
    variant: str
    n_pass: int = 0
    failing: list[str] = field(default_factory=list)
    max_abs: float = 0.0
    notes: list[str] = field(default_factory=list)
    skipped: bool = False  # not compared at all (reason in notes)
    neutral: bool = False  # nothing compared but non-ok old refs / approved changes
    n_changed: int = 0  # tiles that differ on purpose (approved fix), not failures

    @property
    def n_fail(self) -> int:
        return len(self.failing)

    @property
    def ok(self) -> bool:
        """Not compared, neutral, or compared on a tile with no failure."""
        return self.skipped or self.neutral or (self.n_pass > 0 and not self.failing)


class Folder:
    """Reports of every batch, merged, plus the tiles; read lazily, read-only."""

    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        self._tiles = root / "tiles"
        self.tile_ids = sorted(p.stem for p in self._tiles.glob("*.png"))
        paths = sorted((root / "outputs").glob("batch_*/report.json"))
        if not self.tile_ids or not paths:
            raise FolderError("real reference folder has no tiles or no batch reports")
        # (dir, variant) -> tile id -> (entry, npz path); first batch wins
        self._index: dict[tuple[str, str], dict[str, tuple[Entry, Path]]] = {}
        try:
            for report in map(Report.load, paths):
                for key, entry in report.results.items():
                    d, name, v = split_key(key)
                    self._index.setdefault((d, v), {}).setdefault(
                        name, (entry, report.npz_path(key))
                    )
        except Exception as e:  # never show the message: it may hold the path
            raise FolderError(f"unreadable batch report ({type(e).__name__})") from None

    @property
    def fit_id(self) -> str:
        return self.tile_ids[0]

    def entries(self, case: RefCase) -> dict[str, tuple[Entry, Path]]:
        return self._index.get((case.dir, case.variant), {})

    def tile(self, tile_id: str) -> np.ndarray:
        with Image.open(self._tiles / f"{tile_id}.png") as im:
            return np.array(im)


def _join(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {n}" for k, n in sorted(counts.items()))


def _count_notes(counts: dict[str, int], text: str) -> list[str]:
    return [f"{n} {text.format(k)}" for k, n in sorted(counts.items())]


def run_case(
    case: RefCase,
    folder: Folder,
    skip_reason: str | None = None,
    changed: Changed | None = None,
    changed_errors: Collection[tuple[str, str]] = (),
    changed_problems: Mapping[tuple[str, str], Collection[str]] | None = None,
) -> Row:
    """Compare ``case`` on its tiles. A case the capture did not run (or that
    the caller marks with ``skip_reason``, e.g. "slide case") gets a row with
    the reason and no comparison. ``changed`` maps (dir, variant) to the step
    ids that changed it on purpose; ``changed_errors`` lists those whose new
    output is an error; ``changed_problems`` maps (dir, variant) to the
    structural problems (``str`` of a difference) its update recorded."""
    steps = (changed or {}).get((case.dir, case.variant))
    accepted = (changed_problems or {}).get((case.dir, case.variant), ())
    row = Row(case.dir, case.variant)
    reason = skip_reason or not_compared(case)
    if reason is not None:
        row.skipped = True
        row.notes.append(f"not compared: {reason}")
        return row
    mode = tile_mode(case)
    entries = folder.entries(case)
    wanted = [folder.fit_id] if mode == "fit" else folder.tile_ids
    policy = case.policy
    if case.dir == "get_concentrations" and case.variant in (
        "ruifrok",
        "ruifrok_lamda0.1",
    ):
        # S35: measured absolute difference from the legacy spams solver.
        policy = replace(policy, float64=replace(policy.float64, atol=6.4e-10))
    no_ref: dict[str, int] = {}
    raised: dict[str, int] = {}
    missing = 0
    fit = None
    for tile_id in wanted:
        found = entries.get(tile_id)
        if found is None:
            missing += 1  # e.g. a crashed batch: a failure, not a skip
            row.failing.append(tile_id)
            continue
        if found[0].status != OK:
            no_ref[found[0].status] = no_ref.get(found[0].status, 0) + 1
            continue  # the old code had no output: nothing to compare
        stage = "load"
        try:
            fit = folder.tile(folder.fit_id) if fit is None else fit
            tile = fit if tile_id == folder.fit_id else folder.tile(tile_id)
            name = FIT_NAME if mode == "fit" else tile_id
            imgs = {FIT_NAME: fit, tile_id: tile}
            stage = "call"
            new = case.call(images_for(case, imgs), name)
            stage = "load"
            expected = case.expected_output(npz.load(found[1]))
            leaves = compare.diffs(new, expected, policy)
        except Exception as e:  # type name only: messages may hold paths
            if stage == "call" and steps and (case.dir, case.variant) in changed_errors:
                row.n_changed += 1  # approved: the new code raises on purpose
                continue
            raised[type(e).__name__] = raised.get(type(e).__name__, 0) + 1
            row.failing.append(tile_id)
            continue
        for d in leaves:
            if np.isnan(d.max_abs) or np.isnan(row.max_abs):
                row.max_abs = float("nan")
            else:
                row.max_abs = max(row.max_abs, d.max_abs)
        if all(d.ok for d in leaves):
            row.n_pass += 1
        elif steps and all(d.ok or not d.problem or str(d) in accepted for d in leaves):
            row.n_changed += 1  # value differences, or a structure change recorded
        else:
            row.failing.append(tile_id)
    if not row.n_pass and not row.failing and (no_ref or row.n_changed):
        row.neutral = True  # nothing compared except non-ok refs / approved changes
    if row.neutral and not row.n_changed:
        if len(no_ref) == 1:
            row.notes.append(f"0 compared: all old refs {next(iter(no_ref))}")
        else:
            row.notes.append(f"0 compared: old refs {_join(no_ref)}")
    else:
        row.notes += _count_notes(no_ref, "no ref ({})")
    if row.n_changed and steps:
        ids = ", ".join(sorted(steps))
        row.notes.append(f"changed on purpose ({ids}): {row.n_changed} tiles")
    if missing:
        row.notes.append(f"{missing} missing from reports")
    row.notes += _count_notes(raised, "raised: {}")
    if not row.n_pass and not row.failing and not row.neutral:
        row.notes.append("0 tiles compared")
    return row


COLUMNS = (
    "case",
    "variant",
    "n pass",
    "n fail",
    "max abs diff",
    "failing tiles",
    "notes",
)
ROWS: list[Row] = []  # filled by the tests, printed by conftest at the end


def table(rows: list[Row]) -> list[str]:
    body = [
        (
            r.case,
            r.variant,
            str(r.n_pass),
            str(r.n_fail),
            f"{r.max_abs:.6g}",
            ",".join(r.failing),
            "; ".join(r.notes),
        )
        for r in rows
    ]
    widths = [max(len(c), *(len(b[i]) for b in body)) for i, c in enumerate(COLUMNS)]
    lines = [tuple(COLUMNS), *body]
    return [
        " | ".join(v.ljust(w) for v, w in zip(line, widths, strict=True)).rstrip()
        for line in lines
    ]
