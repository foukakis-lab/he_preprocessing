"""Case entries and the per-(case, input) check against a capture report.

A ``RefCase`` says how the NEW code reproduces one captured (dir, variant):

    RefCase(
        dir="he_preprocessing.utils.image.rgb2hed",   # reference directory
        variant="default",
        inputs=inputs.HEAVY,                          # manifest's list; None = noinput
        call=lambda images, name: rgb2hed(images[name]),
        no_reference={"tiny_16": "excluded at capture: ..."},
        tolerance=None,                               # None = compare.DEFAULT (Q3)
        writable_input=False,
    )

``call(images, name)`` gets every synthetic input by name and the current
input (``None`` for noinput cases) and returns the new output. It states the
new callable and its kwargs, copied from the manifest. ``project_expected``
can select the retained part of a captured output when the old API also returned
fields that were explicitly dropped.

Inputs are read-only (D4): each call gets its own read-only mapping of
read-only copies of the shared images (copies own their data, so there is
no shared ``.base`` to unlock), so new code that writes into its input
raises and no call can change the inputs of later cases.
``writable_input=True`` gives fresh writable copies (no case needs it now).

Per (case, input), by report status (``check_pair``):

- ``ok``: the output is compared with the ``.npz``; listing the input in
  ``no_reference`` is an error (the reference exists).
- ``no-slide``: never waived by ``no_reference``; the case belongs in the
  SLIDE table (compared with the public-slide run).
- any other status (``error``, ``excluded``, ``nondeterministic``,
  ``unserialisable``): the input must be in ``no_reference`` with a reason,
  else the test fails (D5); nothing is called.

``check_keys``: the report's input names for (dir, variant) must equal the
case's inputs. ``check_slide_case``: a SLIDE case is a noinput case whose
synthetic status is ``no-slide`` (so it cannot hide a synthetic case).
``uncovered``: coverage is per (dir, variant).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from . import compare, npz
from .report import NO_INPUT, NO_SLIDE, OK, Report, make_key

Images = Mapping[str, np.ndarray]


@dataclass(frozen=True)
class RefCase:
    dir: str
    variant: str
    inputs: Sequence[str] | None
    call: Callable[[Images, str | None], Any]
    no_reference: Mapping[str, str] = field(default_factory=dict)
    tolerance: compare.Policy | None = None
    writable_input: bool = False
    project_expected: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        if "/" in self.dir or not self.dir:
            raise ValueError(f"bad reference dir {self.dir!r}")
        if not self.variant or "__" in self.variant:
            raise ValueError(f"{self.dir}: bad variant {self.variant!r}")
        if self.inputs is not None:
            if isinstance(self.inputs, str) or not self.inputs:
                raise ValueError(f"{self.label}: inputs is a non-empty list or None")
            if len(set(self.inputs)) != len(self.inputs):
                raise ValueError(f"{self.label}: duplicate inputs")
            object.__setattr__(self, "inputs", tuple(self.inputs))
        unknown = set(self.no_reference) - set(self.names)
        if unknown:
            raise ValueError(
                f"{self.label}: no_reference names unknown inputs {unknown}"
            )
        for name, reason in self.no_reference.items():
            if not (isinstance(reason, str) and reason.strip()):
                raise ValueError(f"{self.label}: no_reference[{name!r}] needs a reason")

    @property
    def label(self) -> str:
        return f"{self.dir} [{self.variant}]"

    @property
    def names(self) -> tuple[str, ...]:
        """Input names as they appear in report keys (``noinput`` for None)."""
        return (NO_INPUT,) if self.inputs is None else tuple(self.inputs)

    def key(self, name: str) -> str:
        return make_key(self.dir, name, self.variant)

    @property
    def policy(self) -> compare.Policy:
        return self.tolerance if self.tolerance is not None else compare.DEFAULT

    def expected_output(self, captured: Any) -> Any:
        """Return the part of the captured output this case still provides."""
        if self.project_expected is not None:
            return self.project_expected(captured)
        return captured


def pairs(cases: Iterable[RefCase]) -> list[tuple[RefCase, str]]:
    """Every (case, input name) to check; for pytest parametrisation."""
    return [(c, n) for c in cases for n in c.names]


def read_only(images: Images) -> Images:
    """Read-only owners: arrays that are writable are copied first."""
    out = {}
    for name, arr in images.items():
        if arr.flags.writeable:
            arr = arr.copy()
            arr.flags.writeable = False
        out[name] = arr
    return MappingProxyType(out)


def images_for(case: RefCase, images: Images) -> Images:
    """What one ``call`` gets: fresh copies of every input, read-only unless
    ``writable_input``; the shared ``images`` cannot be changed through it."""
    copies = {n: np.array(a, copy=True) for n, a in images.items()}
    if case.writable_input:
        return copies
    for a in copies.values():
        a.flags.writeable = False
    return MappingProxyType(copies)


def check_keys(case: RefCase, report: Report) -> None:
    """The report's inputs for (dir, variant) must equal the case's inputs."""
    found = report.inputs_of(case.dir, case.variant)
    expected = set(case.names)
    if found != expected:
        raise AssertionError(
            f"{case.label}: report inputs differ from the case: "
            f"missing from report {sorted(expected - found)}, "
            f"not in case {sorted(found - expected)}"
        )


def check_pair(case: RefCase, name: str, report: Report, images: Images) -> str:
    """Check one (case, input) against the report; return what was done.

    Raises AssertionError on a mismatch, an unaccounted non-ok entry (D5) or a
    stale ``no_reference`` entry.
    """
    key = case.key(name)
    entry = report.results.get(key)
    if entry is None:
        raise AssertionError(f"{key}: not in {report.path}")
    if entry.status == NO_SLIDE:
        raise AssertionError(
            f"{key}: report status is no-slide; register this case in SLIDE "
            "(no_reference cannot waive it)"
        )
    if entry.status != OK:
        if name not in case.no_reference:
            raise AssertionError(
                f"{key}: report status is {entry.describe()!r}; "
                "list the input in no_reference with a reason (D5)"
            )
        return f"no reference ({entry.status}): {case.no_reference[name]}"
    if name in case.no_reference:
        raise AssertionError(
            f"{key}: status ok (a reference exists) but listed in no_reference; "
            "remove it there"
        )
    new = case.call(images_for(case, images), None if name == NO_INPUT else name)
    expected = case.expected_output(npz.load(report.npz_path(key)))
    compare.assert_same(new, expected, case.policy)
    return "compared"


def check_slide_case(case: RefCase, synthetic: Report) -> None:
    """A SLIDE case must be noinput and ``no-slide`` in the synthetic report."""
    if case.inputs is not None:
        raise AssertionError(f"{case.label}: a SLIDE case has inputs=None")
    entry = synthetic.results.get(case.key(NO_INPUT))
    status = entry.status if entry else "missing"
    if status != NO_SLIDE:
        raise AssertionError(
            f"{case.label}: synthetic status is {status!r}, not no-slide; "
            "register it in SYNTHETIC"
        )


def uncovered(
    report: Report, cases: Iterable[RefCase], not_compared: Iterable[str]
) -> list[str]:
    """``"dir [variant]"`` of every report variant that is neither registered
    in a table nor under a NOT_COMPARED directory (which covers all variants)."""
    done = {(c.dir, c.variant) for c in cases}
    skip = set(not_compared)
    return [
        f"{d} [{v}]"
        for d, v in sorted(report.variants())
        if (d, v) not in done and d not in skip
    ]
