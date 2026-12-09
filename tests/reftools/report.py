"""Reader and writer for the ``report.json`` written by the capture harness.

Format (defined by ``docs/rewrite/reference/capture.py``, re-implemented here,
never imported)::

    {"meta": {"inputs": [...], "slide_given": bool, ...},
     "results": {"<dir>/<input>__<variant>": {"case": str, "status": str,
                 "error": str | None, "reason": str | None, ...}},
     "skipped": {"<dotted old name>": "<reason>"}}

``<dir>`` is the dotted old function (``func`` cases) or the case id
(recipes); ``<input>`` is ``noinput`` for cases called without an image.
Statuses: ``ok`` (an ``.npz`` exists), ``error``, ``nondeterministic``,
``unserialisable``, ``no-slide``, ``excluded``.

An entry replaced by ``tools/refs.py`` (S05) carries ``updated_by: "SNN"``.
``read_raw`` / ``write_raw`` keep every field and write the capture layout
(``indent=1``, sorted keys, trailing newline).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NO_INPUT = "noinput"
OK = "ok"
NO_SLIDE = "no-slide"
REFERENCE = Path(__file__).resolve().parent.parent / "reference"
MISSING = (
    "{run} reference missing: regenerate with docs/rewrite/reference/capture.py, "
    "see its README"
)


def report_path(run: str) -> Path:
    """``tests/reference/<run>/outputs/report.json`` (run: synthetic or slide)."""
    return REFERENCE / run / "outputs" / "report.json"


@dataclass(frozen=True)
class Entry:
    """One (case, input) result of the capture run."""

    status: str
    error: str | None = None
    reason: str | None = None
    updated_by: str | None = None

    def describe(self) -> str:
        detail = self.error or self.reason
        text = f"{self.status}: {detail}" if detail else self.status
        return f"{text} (updated by {self.updated_by})" if self.updated_by else text


def split_key(key: str) -> tuple[str, str, str]:
    """``"<dir>/<input>__<variant>"`` -> ``(dir, input, variant)``."""
    directory, _, rest = key.partition("/")
    name, sep, variant = rest.partition("__")
    if not (directory and name and sep and variant):
        raise ValueError(f"malformed report key {key!r}")
    return directory, name, variant


def make_key(directory: str, name: str, variant: str) -> str:
    return f"{directory}/{name}__{variant}"


@dataclass(frozen=True)
class Report:
    meta: dict[str, Any]
    results: dict[str, Entry]
    path: Path

    @classmethod
    def load(cls, path: str | Path) -> Report:
        path = Path(path)
        raw = json.loads(path.read_text())
        results = {
            key: Entry(
                e["status"], e.get("error"), e.get("reason"), e.get("updated_by")
            )
            for key, e in raw["results"].items()
        }
        for key in results:
            split_key(key)  # fail early on a malformed key
        return cls(dict(raw.get("meta", {})), results, path)

    @property
    def outputs(self) -> Path:
        """The outputs root (``report.json`` sits in it)."""
        return self.path.parent

    def npz_path(self, key: str) -> Path:
        return self.outputs / f"{key}.npz"

    def dirs(self) -> set[str]:
        """Every reference directory named in the report (with or without .npz)."""
        return {split_key(k)[0] for k in self.results}

    def variants(self) -> set[tuple[str, str]]:
        """Every (dir, variant) named in the report."""
        return {(d, v) for d, _, v in map(split_key, self.results)}

    def inputs_of(self, directory: str, variant: str) -> set[str]:
        """Input names the report holds for one (dir, variant)."""
        out = set()
        for key in self.results:
            d, name, v = split_key(key)
            if d == directory and v == variant:
                out.add(name)
        return out


def read_raw(path: str | Path) -> dict[str, Any]:
    """The whole ``report.json`` as written (every field of every entry)."""
    raw: dict[str, Any] = json.loads(Path(path).read_text())
    return raw


def write_raw(path: str | Path, raw: dict[str, Any]) -> None:
    """Write ``raw`` like capture does, via a temporary file and a rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(raw, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)
