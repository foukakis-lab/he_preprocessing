"""Compare a new output with a reference output under the Q3 policy.

Q3 (owner decision, steps.md):

- integer and bool arrays/scalars, strings, Python ints/bools, None, shapes,
  dtypes, PIL modes/palettes, masks and structure: exact;
- float64 (and complex128): ``rtol=1e-7, atol=1e-10``;
  float32, float16 (and complex64): ``rtol=1e-5, atol=1e-6``;
  Python floats/complex count as float64;
- uint8 images computed from floats: off by 1 on at most a given share of the
  elements (Q3: 0.1 %), only for functions named in their step, with the
  measured difference. A step opts in with ``Policy(uint8_off_by_one=...)``;
  the default is exact.

Masked arrays compare data and mask only (never ``fill_value``). Dicts compare
their key sets (key order is ignored) and then each value.

``diffs`` returns one ``Diff`` per compared leaf; ``assert_same`` raises with
the path, the max abs difference and the share of differing elements of every
leaf outside the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Tol:
    rtol: float
    atol: float


@dataclass(frozen=True)
class Policy:
    """Tolerances for one comparison. ``Policy()`` is Q3's default."""

    float64: Tol = Tol(rtol=1e-7, atol=1e-10)
    float32: Tol = Tol(rtol=1e-5, atol=1e-6)
    uint8_off_by_one: float = 0.0  # allowed share of uint8 elements off by exactly 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.uint8_off_by_one <= 1.0:
            raise ValueError("uint8_off_by_one is a share in [0, 1]")

    def float_tol(self, dtype: np.dtype) -> Tol:
        wide = dtype.itemsize >= (16 if dtype.kind == "c" else 8)
        return self.float64 if wide else self.float32


DEFAULT = Policy()
EXACT = Policy(float64=Tol(0.0, 0.0), float32=Tol(0.0, 0.0))
Q3_UINT8_SHARE = 0.001  # the Q3 ceiling: 0.1 % of the pixels


@dataclass
class Diff:
    """Result for one leaf. ``problem`` is set for structural mismatches."""

    path: str
    ok: bool
    max_abs: float = 0.0
    differing: int = 0
    total: int = 0
    problem: str = ""

    @property
    def share(self) -> float:
        return self.differing / self.total if self.total else 0.0

    def __str__(self) -> str:
        if self.problem:
            return f"{self.path}: {self.problem}"
        return (
            f"{self.path}: max abs diff {self.max_abs:.6g}, "
            f"{100 * self.share:.4g} % differing ({self.differing}/{self.total})"
        )


def assert_same(new: Any, ref: Any, policy: Policy = DEFAULT) -> None:
    """Raise AssertionError unless ``new`` matches ``ref`` under ``policy``."""
    bad = [d for d in diffs(new, ref, policy) if not d.ok]
    if bad:
        lines = [str(d) for d in bad[:20]]
        if len(bad) > 20:
            lines.append(f"... and {len(bad) - 20} more")
        raise AssertionError(
            f"{len(bad)} mismatch(es) vs reference:\n  " + "\n  ".join(lines)
        )


def diffs(new: Any, ref: Any, policy: Policy = DEFAULT) -> list[Diff]:
    """Compare ``new`` with ``ref`` (as rebuilt by ``npz.load``); never raises."""
    out: list[Diff] = []
    _walk(new, ref, "root", policy, out)
    return out


def _type_name(obj: Any) -> str:
    return type(obj).__name__


def _walk(new: Any, ref: Any, path: str, policy: Policy, out: list[Diff]) -> None:
    from PIL import Image

    def problem(text: str) -> None:
        out.append(Diff(path, ok=False, problem=text))

    if ref is None or ref is np.ma.masked or isinstance(ref, str):
        if not (type(new) is type(ref) and (new is ref or new == ref)):
            problem(f"{new!r} != {ref!r}")
    elif isinstance(ref, Image.Image):
        if not isinstance(new, Image.Image):
            problem(f"type {_type_name(new)} != PIL image")
        elif new.mode != ref.mode:
            problem(f"PIL mode {new.mode} != {ref.mode}")
        elif new.getpalette() != ref.getpalette():
            problem("PIL palette differs")
        else:
            _arrays(np.asarray(new), np.asarray(ref), path, policy, out)
    elif isinstance(ref, np.ma.MaskedArray):
        if not isinstance(new, np.ma.MaskedArray):
            problem(f"type {_type_name(new)} != MaskedArray")
        else:
            _arrays(
                np.ma.getmaskarray(new),
                np.ma.getmaskarray(ref),
                path + ".mask",
                policy,
                out,
            )
            _arrays(np.ma.getdata(new), np.ma.getdata(ref), path + ".data", policy, out)
    elif isinstance(ref, np.ndarray):
        if not isinstance(new, np.ndarray) or isinstance(new, np.ma.MaskedArray):
            problem(f"type {_type_name(new)} != ndarray")
        else:
            _arrays(new, ref, path, policy, out)
    elif isinstance(ref, np.generic):
        if not isinstance(new, np.generic):
            problem(f"type {_type_name(new)} != numpy scalar")
        else:
            _arrays(np.asarray(new), np.asarray(ref), path, policy, out)
    elif isinstance(ref, (bool, int, float, complex)):
        if type(new) is not type(ref):
            problem(f"type {_type_name(new)} != {_type_name(ref)}")
        else:
            _arrays(np.asarray(new), np.asarray(ref), path, policy, out)
    elif isinstance(ref, (list, tuple)):
        if type(new) is not type(ref):
            problem(f"type {_type_name(new)} != {_type_name(ref)}")
        elif len(new) != len(ref):
            problem(f"length {len(new)} != {len(ref)}")
        else:
            for i, (a, b) in enumerate(zip(new, ref, strict=True)):
                _walk(a, b, f"{path}[{i}]", policy, out)
    elif isinstance(ref, dict):
        if not isinstance(new, dict):
            problem(f"type {_type_name(new)} != dict")
        elif new.keys() != ref.keys():
            missing = sorted(map(repr, ref.keys() - new.keys()))
            extra = sorted(map(repr, new.keys() - ref.keys()))
            problem(f"dict keys differ: missing {missing}, extra {extra}")
        else:
            for k, v in ref.items():
                _walk(new[k], v, f"{path}[{k!r}]", policy, out)
    else:
        problem(f"unsupported reference type {_type_name(ref)}")


def _arrays(
    new: np.ndarray, ref: np.ndarray, path: str, policy: Policy, out: list[Diff]
) -> None:
    if new.dtype != ref.dtype:
        out.append(Diff(path, ok=False, problem=f"dtype {new.dtype} != {ref.dtype}"))
        return
    if new.shape != ref.shape:
        out.append(Diff(path, ok=False, problem=f"shape {new.shape} != {ref.shape}"))
        return
    total = ref.size
    kind = ref.dtype.kind
    if kind in "fc":
        equal = (new == ref) | (np.isnan(new) & np.isnan(ref))
        tol = policy.float_tol(ref.dtype)
        ok = bool(
            np.isclose(new, ref, rtol=tol.rtol, atol=tol.atol, equal_nan=True).all()
        )
    else:
        equal = new == ref
        ok = bool(equal.all())
    neq = ~np.asarray(equal, dtype=bool)
    differing = int(neq.sum())
    max_abs = 0.0
    if differing:
        if kind in "biufc":
            wide = np.complex128 if kind == "c" else np.float64
            with np.errstate(invalid="ignore", over="ignore"):
                d = np.abs(new[neq].astype(wide) - ref[neq].astype(wide))
            max_abs = float(np.max(np.where(np.isnan(d), np.inf, d)))
        else:
            max_abs = float("nan")  # strings, datetimes, ...: no numeric distance
    if not ok and ref.dtype == np.uint8 and policy.uint8_off_by_one > 0:
        ok = max_abs <= 1 and differing <= policy.uint8_off_by_one * total
    out.append(Diff(path, ok=ok, max_abs=max_abs, differing=differing, total=total))
