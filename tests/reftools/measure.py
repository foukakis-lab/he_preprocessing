"""Print how far candidate outputs are from the reference, without failing.

Usage, from the repo root::

    python -m tests.reftools.measure <dir> [variant] [--ref REF_OUTPUTS]

``<dir>`` holds candidate ``.npz`` outputs in the capture layout: either an
outputs root (``<dir>/<case-dir>/<input>__<variant>.npz``) or a single case
directory (``<dir>/<input>__<variant>.npz``). Each file is compared with
``REF_OUTPUTS/<case-dir>/<same file name>`` (default
``tests/reference/synthetic/outputs``); ``variant`` keeps only files named
``*__<variant>.npz``.

Per file it prints the max abs difference, the share of differing elements
(the numbers ``compare.assert_same`` reports), whether that is within the
default Q3 policy, and any structural mismatch. The exit status is 0 whatever
the differences are; it is 2 only for bad arguments.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import compare, npz

DEFAULT_REF = (
    Path(__file__).resolve().parent.parent / "reference" / "synthetic" / "outputs"
)


def measure_file(
    new_path: Path, ref_path: Path, policy: compare.Policy = compare.DEFAULT
) -> str:
    """One summary line for a candidate file against its reference file."""
    key = f"{new_path.parent.name}/{new_path.stem}"
    if not ref_path.is_file():
        return f"{key}: no reference file"
    d = difference(npz.load(new_path), npz.load(ref_path), policy)
    verdict = "within policy" if d.within_policy else "OUTSIDE policy"
    line = (
        f"{key}: max abs diff {d.max_abs:.6g}, "
        f"{100 * d.share:.4g} % differing ({d.differing}/{d.total}), {verdict}"
    )
    return "; ".join([line, *d.problems])


@dataclass(frozen=True)
class Difference:
    """All leaves of one output against its reference, summed up."""

    max_abs: float  # over every value leaf (NaN only for non-numeric leaves)
    differing: int
    total: int
    problems: tuple[str, ...]  # structural mismatches (type, dtype, shape, ...)
    within_policy: bool

    @property
    def share(self) -> float:
        return self.differing / self.total if self.total else 0.0


def difference(
    new: Any, ref: Any, policy: compare.Policy = compare.DEFAULT
) -> Difference:
    """Max abs difference and share differing of ``new`` vs ``ref``."""
    found = compare.diffs(new, ref, policy)
    values = [d for d in found if not d.problem]
    max_abs = max(
        (d.max_abs for d in values),
        default=0.0,
        key=lambda x: -1.0 if math.isnan(x) else x,
    )
    return Difference(
        max_abs=max_abs,
        differing=sum(d.differing for d in values),
        total=sum(d.total for d in values),
        problems=tuple(str(d) for d in found if d.problem),
        within_policy=all(d.ok for d in found),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tests.reftools.measure",
        description="Print new-vs-reference differences.",
    )
    parser.add_argument(
        "dir", type=Path, help="candidate outputs (outputs root or one case dir)"
    )
    parser.add_argument("variant", nargs="?", help="only files named *__<variant>.npz")
    parser.add_argument(
        "--ref", type=Path, default=DEFAULT_REF, help="reference outputs root"
    )
    args = parser.parse_args(argv)
    if not args.dir.is_dir():
        parser.error(f"not a directory: {args.dir}")
    pattern = f"*__{args.variant}.npz" if args.variant else "*.npz"
    files = sorted(args.dir.rglob(pattern))
    for path in files:
        ref_path = args.ref / path.parent.name / path.name
        try:
            print(measure_file(path, ref_path))
        except Exception as exc:  # report and go on: measuring never fails
            key = f"{path.parent.name}/{path.stem}"
            print(f"{key}: cannot compare: {type(exc).__name__}: {exc}")
    print(f"{len(files)} file(s) measured against {args.ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
