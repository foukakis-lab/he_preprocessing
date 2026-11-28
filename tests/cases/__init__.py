"""Case tables: which reference (dir, variant)s the new code is compared with.

Registration: a step adds a module ``tests/cases/<topic>.py`` (or extends an
existing one); no harness code is edited. This package imports every
submodule whose name does not start with ``_`` and concatenates what each
defines (at least one of):

    SYNTHETIC: list[RefCase]    # compared with tests/reference/synthetic
    SLIDE: list[RefCase]        # the (dir, variant)s whose synthetic status is
                                #   no-slide (noinput); compared with the
                                #   public-slide run, need HE_PUBLIC_SLIDE
    NOT_COMPARED: dict[str, str]  # reference dir (all its variants) -> reason

A NOT_COMPARED reason starts with one of ``REASON_KINDS`` (dropped by the
owner, infrastructure, display-only), e.g. ``"dropped by owner (S12): ..."``.
Helper names in a topic module are private (``_HEAVY_CASES``), so that a
misspelled table is caught.

Import fails on: a module defining none of the three names, a public
module-level list of RefCase or ``*COMPARE*`` name other than the three
(misspelled table), a (dir, variant) registered twice, a dir both in a table
and in NOT_COMPARED, a dir in NOT_COMPARED of two modules, or a reason of
another kind.

Coverage is per (dir, variant): every variant in the synthetic report must
be in a table or under a NOT_COMPARED dir. Until S60 the coverage test only
lists the pending ones; S60 sets ``COVERAGE_ENFORCED = True`` below.
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType

from reftools.cases import RefCase

COVERAGE_ENFORCED = False  # S60 flips this to True
REASON_KINDS = ("dropped by owner", "infrastructure", "display-only")
TABLE_NAMES = ("SYNTHETIC", "SLIDE", "NOT_COMPARED")

SYNTHETIC: list[RefCase] = []
SLIDE: list[RefCase] = []
NOT_COMPARED: dict[str, str] = {}


def check_module(module: ModuleType) -> None:
    """Reject a topic module whose tables would be silently ignored."""
    names = vars(module)
    for n, value in names.items():
        if n.startswith("_") or n in TABLE_NAMES:
            continue
        holds_cases = isinstance(value, (list, tuple)) and any(
            isinstance(v, RefCase) for v in value
        )
        if holds_cases or (n.isupper() and "COMPARE" in n):
            raise ValueError(
                f"{module.__name__}.{n}: not a table name {TABLE_NAMES} "
                "(misspelled? make helpers private with a leading _)"
            )
    if not any(n in names for n in TABLE_NAMES):
        raise ValueError(f"{module.__name__} defines none of {TABLE_NAMES}")


def _register() -> None:
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{info.name}")
        check_module(module)
        SYNTHETIC.extend(getattr(module, "SYNTHETIC", []))
        SLIDE.extend(getattr(module, "SLIDE", []))
        for d, reason in getattr(module, "NOT_COMPARED", {}).items():
            if d in NOT_COMPARED:
                raise ValueError(f"{d} is in NOT_COMPARED twice ({info.name})")
            NOT_COMPARED[d] = reason
    validate(SYNTHETIC + SLIDE, NOT_COMPARED)


def validate(cases: list[RefCase], not_compared: dict[str, str]) -> None:
    seen: set[tuple[str, str]] = set()
    for c in cases:
        if (c.dir, c.variant) in seen:
            raise ValueError(f"{c.label} is registered twice")
        seen.add((c.dir, c.variant))
        if c.dir in not_compared:
            raise ValueError(f"{c.dir} is in a case table and in NOT_COMPARED")
    for d, reason in not_compared.items():
        if not reason.startswith(REASON_KINDS):
            raise ValueError(
                f"NOT_COMPARED[{d!r}]: reason must start with one of {REASON_KINDS}"
            )


_register()
