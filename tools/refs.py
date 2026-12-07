"""Replace reference outputs with the new code's, keep history, replay (Q4).

Not shipped. Run from the repo root, only after the owner approved the step
(D7)::

    python tools/refs.py update --step S46 --reason "..." --keys KEY [KEY ...]
                                [--expect-error] [--run synthetic|slide]
    python tools/refs.py add    --step S46 --reason "..." --keys KEY [KEY ...]
                                [--run synthetic|slide]
    python tools/refs.py replay [--run synthetic|slide]

    common options: --reference DIR  (default tests/reference)
                    --registry FILE  (default tests/reference_updates.py)

A KEY is a report key ``<dir>/<input>__<variant>`` or a glob over the report
keys (``"apply_image_filters_stain/*__macenko*"``); each must match a key.
New outputs come from the case registry (``tests/cases``: SYNTHETIC for the
synthetic run, SYNTHETIC + SLIDE for the slide run), called like the tests
call them, on the inputs in ``<reference>/synthetic/inputs``.

``update`` (a ``fix``/``swap`` changed outputs on purpose):
  moves the old ``.npz`` (if any) to ``<reference>/<run>/history/SNN/`` (same
  relative path) and the old report entry to ``history/SNN/report.json``,
  writes the new ``.npz``, sets the entry to ``{"case", "status": "ok",
  "error": None, "reason": None, "updated_by": "SNN"}``, and appends key, old
  and new status, max abs difference and share differing to
  ``history/SNN/changes.json``. ``--expect-error``: the new code must raise for
  every key (e.g. S51); the entry gets ``status: "error"`` with the message
  ``"<ExceptionType>: <message>"`` and the old ``.npz`` goes to history.
  Without it, any key that raises refuses the whole run.
``add`` (D6: newly works after a forced compatibility replacement): keys whose
  status is not ok get a ``.npz`` and ``status: "ok"`` with ``updated_by``; no
  history.
``replay`` (after a fresh capture from the old code): for every key, the
  latest registry entry of the run is checked (earlier entries are history):
  the new output's ``npz.content_hash`` (or the error message) must equal the
  stored one. Any mismatch, or a key with no registered case, refuses the
  run (except an unregistered key whose dir is in ``NOT_COMPARED`` with a
  reason starting "dropped by owner": it is skipped and printed): nothing is
  written, and each failing key is printed with the measured
  difference. Hashes match only in the same environment (machine, library
  versions, BLAS); on a mismatch the owner decides. When every key matches,
  outputs and entries are rewritten as ``update``/``add`` left them; history
  folders are not touched (the replaced outputs are the fresh capture's).

``update`` and ``add`` append one entry to the registry. Every command checks
everything before it writes anything, and the write phase is all-or-nothing:
if any write fails, every file it changed (outputs, report, history, registry)
is restored and new directories are removed, so a retry starts clean. If a
restore itself fails, the rollback still attempts every other path, saves the
originals it could not put back to ``<reference>/recovery/<time>-<random>/``
(beside the ``synthetic``/``slide`` runs, never inside their outputs; the
rollback never removes it) and exits 1 with ``ROLLBACK INCOMPLETE`` listing
each such path and its copy (or "original could not be saved" when even the
recovery folder cannot be written).
``--run slide`` is refused unless ``HE_PUBLIC_SLIDE`` is set. Refusals exit
with status 1.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from reftools import inputs, npz  # noqa: E402
from reftools.cases import Images, RefCase, images_for, read_only  # noqa: E402
from reftools.measure import difference  # noqa: E402
from reftools.report import NO_INPUT, OK, read_raw, split_key, write_raw  # noqa: E402

REFERENCE = TESTS / "reference"
REGISTRY = TESTS / "reference_updates.py"
RUNS = ("synthetic", "slide")
ERROR = "error"
STEP = re.compile(r"S\d\d[a-z]?")
MAX_ERROR_LEN = 1000


class Refused(Exception):
    """The command was refused; nothing was written."""


class Unregistered(Refused):
    """No case in the table computes this key."""


DROPPED = "dropped by owner"


@dataclass
class Outcome:
    """The new code's result for one key."""

    key: str
    old_status: str
    case: RefCase
    output: Any = None
    error: str | None = None
    hash: str | None = None
    diff: dict[str, Any] | None = None

    @property
    def status(self) -> str:
        return ERROR if self.error is not None else OK


@dataclass(frozen=True)
class Run:
    """Paths of one reference run (``synthetic`` or ``slide``)."""

    reference: Path
    name: str

    @property
    def outputs(self) -> Path:
        return self.reference / self.name / "outputs"

    @property
    def report(self) -> Path:
        return self.outputs / "report.json"

    @property
    def inputs(self) -> Path:
        return self.reference / "synthetic" / "inputs"

    def history(self, step: str) -> Path:
        return self.reference / self.name / "history" / step

    def npz(self, key: str, root: Path | None = None) -> Path:
        return (root or self.outputs) / f"{key}.npz"


# --------------------------------------------------------------------------
# computing new outputs


def expand(patterns: Sequence[str], keys: Sequence[str]) -> list[str]:
    """Report keys matching each pattern (exact key or glob), in order."""
    out: list[str] = []
    for p in patterns:
        found = [k for k in keys if fnmatch.fnmatchcase(k, p)] if p not in keys else [p]
        if not found:
            raise Refused(f"{p}: matches no key of the report")
        out += [k for k in found if k not in out]
    return out


def find_case(cases: Sequence[RefCase], key: str) -> tuple[RefCase, str]:
    directory, name, variant = split_key(key)
    for c in cases:
        if c.dir == directory and c.variant == variant and name in c.names:
            return c, name
    raise Unregistered(f"{key}: no case registered for it")


def compute(
    key: str, old_status: str, cases: Sequence[RefCase], images: Images
) -> Outcome:
    """Call the new code for ``key``; an exception becomes ``Outcome.error``."""
    case, name = find_case(cases, key)
    out = Outcome(key, old_status, case)
    try:
        out.output = case.call(
            images_for(case, images), None if name == NO_INPUT else name
        )
    except Exception as e:
        out.error = f"{type(e).__name__}: {e}"[:MAX_ERROR_LEN]
        return out
    try:
        out.hash = npz.content_hash(out.output)
    except npz.Unserialisable as e:
        raise Refused(f"{key}: new output cannot be saved: {e}") from e
    with tempfile.TemporaryDirectory() as tmp:  # check before anything is written
        if npz.file_hash(npz.save(out.output, Path(tmp) / "x.npz")) != out.hash:
            raise Refused(f"{key}: new output does not survive save/load")
    return out


def measured(out: Outcome, old: Path | None) -> dict[str, Any]:
    """Max abs difference and share differing of the new vs the old output."""
    if out.error is not None or old is None or not old.is_file():
        return {"max_abs_diff": None, "share_differing": None, "problems": []}
    d = difference(out.output, out.case.expected_output(npz.load(old)))
    return {
        "max_abs_diff": d.max_abs,
        "share_differing": d.share,
        "problems": list(d.problems),
    }


def check_run(run: Run) -> None:
    """The slide run needs the public slide: without it, slide cases would
    raise an environment error that could be recorded as a reference."""
    if run.name == "slide" and not os.environ.get(inputs.SLIDE_ENV):
        raise Refused(f"--run slide needs {inputs.SLIDE_ENV} (the public slide)")


def load_images(run: Run) -> Images:
    if not run.inputs.is_dir():
        raise Refused(f"inputs missing: {run.inputs}")
    return read_only(inputs.load_images(run.inputs))


def load_report(run: Run) -> dict[str, Any]:
    if not run.report.is_file():
        raise Refused(f"report missing: {run.report}")
    return read_raw(run.report)


# --------------------------------------------------------------------------
# the registry (tests/reference_updates.py)


def load_registry(path: Path) -> list[dict[str, Any]]:
    # compiled from source each time: no __pycache__ beside the registry, and
    # no stale bytecode after a rewrite within the same second
    namespace: dict[str, Any] = {"__name__": "_reference_updates"}
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    updates = namespace.get("UPDATES")
    if not isinstance(updates, list):
        raise Refused(f"{path}: UPDATES is not a list")
    return updates


def _literal(value: Any, indent: int) -> str:
    pad, inner = "    " * indent, "    " * (indent + 1)
    if isinstance(value, dict):
        items = [
            f"{inner}{json.dumps(k)}: {_literal(v, indent + 1)},\n"
            for k, v in value.items()
        ]
        return "{\n" + "".join(items) + pad + "}"
    if isinstance(value, list):
        if not value:
            return "[]"
        return (
            "[\n"
            + "".join(f"{inner}{_literal(v, indent + 1)},\n" for v in value)
            + pad
            + "]"
        )
    if isinstance(value, str):
        return json.dumps(value)  # a JSON string is a valid Python literal
    if isinstance(value, float) and not math.isfinite(value):
        return f'float("{value}")'
    return repr(value)


def render_registry(path: Path, updates: list[dict[str, Any]]) -> str:
    """The registry file with ``UPDATES`` re-rendered; text above it is kept."""
    text = path.read_text()
    head, sep, _ = text.partition("\nUPDATES")
    if not sep:
        raise Refused(f"{path}: no UPDATES assignment")
    return f"{head}\nUPDATES: list[dict[str, Any]] = {_literal(updates, 0)}\n"


def _record(out: Outcome) -> dict[str, Any]:
    return {
        "key": out.key,
        "old_status": out.old_status,
        "status": out.status,
        "hash": out.hash,
        "error": out.error,
        **(out.diff or measured(out, None)),
    }


# --------------------------------------------------------------------------
# writing (all-or-nothing)


class Journal:
    """Files a command changes, saved before their first change (and the
    directories it creates), so a failure while writing restores the folders
    and the registry exactly as they were."""

    def __init__(self, recovery_root: Path) -> None:
        self.recovery_root = recovery_root  # <reference>/recovery
        self.saved: dict[Path, bytes | None] = {}
        self.new_dirs: list[Path] = []

    def touch(self, *paths: Path) -> None:
        """Call before writing, moving or deleting any of ``paths``."""
        for path in paths:
            for p in (path, path.with_name(path.name + ".tmp")):
                if p not in self.saved:
                    self.saved[p] = p.read_bytes() if p.is_file() else None
            d = path.parent
            while not d.exists():
                self.new_dirs.append(d)
                d = d.parent

    def rollback(self, cause: BaseException) -> None:
        """Best effort: attempt every restore and removal; if any fails, save
        the originals that could not be put back to a recovery directory and
        raise ``RollbackFailed`` listing every path not restored."""
        failed: list[str] = []
        recovery: Path | None = None
        for i, (path, data) in enumerate(self.saved.items()):
            try:
                if data is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(data)
                continue
            except OSError as e:
                problem = f"{path}: {e!r}"
            if data is not None:
                try:
                    if recovery is None:
                        self.recovery_root.mkdir(parents=True, exist_ok=True)
                        stamp = time.strftime("%Y%m%d-%H%M%S-")
                        recovery = Path(
                            tempfile.mkdtemp(prefix=stamp, dir=self.recovery_root)
                        )
                    copy = recovery / f"{i}_{path.name}"
                    copy.write_bytes(data)
                    problem += f"; original saved at {copy}"
                except OSError as e:
                    problem += f"; original could not be saved: {e!r}"
            failed.append(problem)
        for d in sorted(set(self.new_dirs), key=lambda p: len(p.parts), reverse=True):
            if d.exists():
                try:
                    d.rmdir()
                except OSError as e:
                    failed.append(f"{d}: new directory not removed: {e!r}")
        if failed:
            raise RollbackFailed(
                f"writing failed ({cause!r}) and {len(failed)} path(s) were NOT "
                "restored; restore them by hand:\n  " + "\n  ".join(failed)
            ) from cause


class RollbackFailed(Exception):
    """Writing failed and the rollback could not restore everything."""


@contextmanager
def journal(reference: Path) -> Iterator[Journal]:
    """Run the write phase; on any exception roll everything back."""
    j = Journal(reference / "recovery")
    try:
        yield j
    except Exception as e:
        j.rollback(e)
        raise Refused(f"writing failed, everything restored: {e!r}") from e
    except BaseException as e:  # e.g. KeyboardInterrupt: restore, let it through
        j.rollback(e)
        raise


def _write(
    run: Run,
    report: dict[str, Any],
    outs: list[tuple[Outcome, str]],
    history: Path | None,
    j: Journal,
) -> None:
    """Write new outputs and entries (``updated_by`` = the paired step); move
    old outputs to ``history``, or delete them when it is None."""
    results = report["results"]
    j.touch(run.report)
    for out, step in outs:
        old = run.npz(out.key)
        j.touch(old)
        if old.is_file():
            if history is None:
                old.unlink()
            else:
                target = run.npz(out.key, history)
                j.touch(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(old, target)
        if out.error is None:
            npz.save(out.output, old)
        results[out.key] = {
            "case": results[out.key].get("case"),
            "status": out.status,
            "error": out.error,
            "reason": None,
            "updated_by": step,
        }
    write_raw(run.report, report)


def _check_step(step: str, reason: str) -> None:
    if not STEP.fullmatch(step):
        raise Refused(f"--step must look like S46 or S12b, not {step!r}")
    if not reason.strip():
        raise Refused("--reason is empty")


def change(
    action: str,
    step: str,
    patterns: Sequence[str],
    reason: str,
    run: Run,
    registry: Path,
    cases: Sequence[RefCase],
    expect_error: bool = False,
) -> list[Outcome]:
    """``update`` or ``add`` (see the module docstring)."""
    _check_step(step, reason)
    check_run(run)
    report = load_report(run)
    results = report["results"]
    keys = expand(patterns, list(results))
    history = run.history(step) if action == "update" else None
    old_entries: dict[str, Any] = {}
    if history is not None and (history / "report.json").is_file():
        old_entries = read_raw(history / "report.json")["results"]
    images = load_images(run)
    outs: list[Outcome] = []
    for key in keys:
        status = results[key]["status"]
        if key in old_entries:
            raise Refused(f"{key}: already updated by {step} (in {history})")
        if action == "add" and status == OK:
            raise Refused(f"{key}: status is ok; use update")
        out = compute(key, status, cases, images)
        if out.error is not None and not expect_error:
            raise Refused(
                f"{key}: new code raised {out.error} (use --expect-error if on purpose)"
            )
        if out.error is None and expect_error:
            raise Refused(f"{key}: new code did not raise (--expect-error)")
        out.diff = measured(out, run.npz(key) if status == OK else None)
        outs.append(out)

    updates = load_registry(registry)
    entry = {
        "step": step,
        "action": action,
        "run": run.name,
        "reason": reason,
        "keys": [_record(o) for o in outs],
    }
    text = render_registry(registry, [*updates, entry])

    with journal(run.reference) as j:
        if history is not None:
            changes_path = history / "changes.json"
            j.touch(history / "report.json", changes_path)
            history.mkdir(parents=True, exist_ok=True)
            old_entries.update({o.key: results[o.key] for o in outs})
            write_raw(history / "report.json", {"results": old_entries})
            changes = (
                json.loads(changes_path.read_text()) if changes_path.is_file() else []
            )
            changes += [{k: _record(o)[k] for k in _CHANGE_FIELDS} for o in outs]
            changes_path.write_text(json.dumps(changes, indent=1) + "\n")
        _write(run, report, [(o, step) for o in outs], history, j)
        j.touch(registry)
        registry.write_text(text)
    return outs


_CHANGE_FIELDS = (
    "key",
    "old_status",
    "status",
    "max_abs_diff",
    "share_differing",
    "problems",
)


def replay(
    run: Run,
    registry: Path,
    cases: Sequence[RefCase],
    not_compared: Mapping[str, str] | None = None,
) -> list[Outcome]:
    """Re-apply the run's latest registry entry per key (see the docstring).

    A key whose case is no longer registered is skipped (and printed) only
    when its dir is in ``not_compared`` with a reason starting "dropped by
    owner"; any other unregistered key fails."""
    not_compared = not_compared or {}
    latest: dict[str, tuple[str, dict[str, Any]]] = {}
    for entry in load_registry(registry):
        if entry["run"] == run.name:
            for rec in entry["keys"]:
                latest.pop(rec["key"], None)  # keep the order of the latest entry
                latest[rec["key"]] = (entry["step"], rec)
    if not latest:
        return []
    check_run(run)
    report = load_report(run)
    results = report["results"]
    images = load_images(run)
    outs: list[tuple[Outcome, str]] = []
    failures: list[str] = []
    for key, (step, rec) in latest.items():
        if key not in results:
            failures.append(f"{key} ({step}): not in {run.report}")
            continue
        try:
            out = compute(key, results[key]["status"], cases, images)
        except Unregistered as e:
            reason = not_compared.get(split_key(key)[0], "")
            if reason.startswith(DROPPED):
                print(f"skipped {key} ({step}): {reason}")
                continue
            failures.append(f"{e} ({step})")
            continue
        except Refused as e:
            failures.append(f"{e} ({step})")
            continue
        out.diff = measured(out, run.npz(key))
        if (out.hash, out.error) != (rec["hash"], rec["error"]):
            failures.append(_mismatch(out, rec, step))
        outs.append((out, step))
    if failures:
        raise Refused(
            f"replay: {len(failures)} key(s) do not match:\n  " + "\n  ".join(failures)
        )
    with journal(run.reference) as j:
        _write(run, report, outs, None, j)
    return [o for o, _ in outs]


def _mismatch(out: Outcome, rec: dict[str, Any], step: str) -> str:
    want = (
        f"error {rec['error']!r}" if rec["error"] is not None else f"hash {rec['hash']}"
    )
    got = f"error {out.error!r}" if out.error is not None else f"hash {out.hash}"
    now = out.diff or measured(out, None)
    return (
        f"{out.key} ({step}): expected {want}, got {got}; "
        f"registry diff vs old output: max abs {rec['max_abs_diff']}, "
        f"share {rec['share_differing']}; "
        f"now vs current reference file: max abs {now['max_abs_diff']}, "
        f"share {now['share_differing']}, problems {now['problems']}"
    )


# --------------------------------------------------------------------------
# CLI


def registered(run: str) -> tuple[list[RefCase], dict[str, str]]:
    """The case table for ``run`` and ``NOT_COMPARED`` from ``tests/cases``."""
    import cases

    table = list(cases.SYNTHETIC) + (list(cases.SLIDE) if run == "slide" else [])
    return table, dict(cases.NOT_COMPARED)


def main(
    argv: Sequence[str] | None = None,
    cases: Sequence[RefCase] | None = None,
    not_compared: Mapping[str, str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/refs.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {name: sub.add_parser(name) for name in ("update", "add", "replay")}
    for name, p in commands.items():
        p.add_argument("--run", choices=RUNS, default="synthetic")
        p.add_argument("--reference", type=Path, default=REFERENCE)
        p.add_argument("--registry", type=Path, default=REGISTRY)
        if name != "replay":
            p.add_argument("--step", required=True)
            p.add_argument("--reason", required=True)
            p.add_argument("--keys", nargs="+", required=True)
    commands["update"].add_argument("--expect-error", action="store_true")
    args = parser.parse_args(argv)

    run = Run(args.reference, args.run)
    if cases is None:
        table, not_compared = registered(args.run)
    else:
        table = list(cases)
    try:
        if args.command == "replay":
            outs = replay(run, args.registry, table, not_compared)
            label = f"replay {run.name}"
        else:
            expect = getattr(args, "expect_error", False)
            outs = change(
                args.command,
                args.step,
                args.keys,
                args.reason,
                run,
                args.registry,
                table,
                expect,
            )
            label = f"{args.step} {args.command} {run.name}"
    except Refused as e:
        print(f"refused, nothing written: {e}", file=sys.stderr)
        return 1
    except RollbackFailed as e:
        print(f"ROLLBACK INCOMPLETE: {e}", file=sys.stderr)
        return 1
    for o in outs:
        diff = o.diff or {}
        print(
            f"{o.key}: {o.old_status} -> {o.status}, "
            f"max abs diff {diff.get('max_abs_diff')}, "
            f"share differing {diff.get('share_differing')}"
        )
    n_err = sum(o.status == ERROR for o in outs)
    print(f"{label}: {len(outs)} key(s), {len(outs) - n_err} ok, {n_err} error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
