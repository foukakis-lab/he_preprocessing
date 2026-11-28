"""Compare the new code with the synthetic reference, case by case.

Tables live in ``tests/cases`` (see its docstring); the per-pair rules are in
``reftools.cases``. Everything skips when the local reference is absent.
"""

from __future__ import annotations

import cases
import numpy as np
import pytest
from reftools import inputs, npz
from reftools.cases import (
    Images,
    RefCase,
    check_keys,
    check_pair,
    check_slide_case,
    pairs,
    read_only,
    uncovered,
)
from reftools.report import MISSING, Report, report_path

RUN = "synthetic"
PAIRS = pairs(cases.SYNTHETIC)


@pytest.fixture(scope="module")
def report() -> Report:
    path = report_path(RUN)
    if not path.is_file() or not inputs.SYNTHETIC_INPUTS.is_dir():
        pytest.skip(MISSING.format(run=RUN))
    return Report.load(path)


@pytest.fixture(scope="module")
def images(report: Report) -> Images:
    return read_only(inputs.load_images())


def test_inputs_match_report(report: Report, images: Images) -> None:
    assert tuple(sorted(images)) == inputs.ALL == tuple(report.meta["inputs"])
    assert set(inputs.HEAVY) <= set(inputs.ALL) and set(inputs.NORM) <= set(inputs.ALL)


@pytest.mark.parametrize("case", cases.SLIDE, ids=lambda c: c.label)
def test_slide_case_is_slide_only(case: RefCase, report: Report) -> None:
    check_slide_case(case, report)


def test_helpers_reproduce_captured(report: Report, images: Images) -> None:
    """gray_mask / gray_u8 rebuild what capture fed to old code: np_to_pil of
    the bool mask is mask * 255, filter_threshold(gray_u8, 100) is gray > 100."""
    from PIL import Image

    for n in inputs.ALL:
        pil = npz.load(report.npz_path(f"np_to_pil_bool/{n}__bool"))
        assert isinstance(pil, Image.Image)
        mask = inputs.gray_mask(images[n])
        np.testing.assert_array_equal(np.asarray(pil), mask.astype(np.uint8) * 255)
        thr = npz.load(report.npz_path(f"filter_threshold/{n}__bool"))
        np.testing.assert_array_equal(thr, inputs.gray_u8(images[n]) > 100)


@pytest.mark.parametrize("case", cases.SYNTHETIC, ids=lambda c: c.label)
def test_report_keys(case: RefCase, report: Report) -> None:
    check_keys(case, report)


@pytest.mark.parametrize(("case", "name"), PAIRS, ids=[c.key(n) for c, n in PAIRS])
def test_case(case: RefCase, name: str, report: Report, images: Images) -> None:
    check_pair(case, name, report, images)


def test_coverage(report: Report) -> None:
    stale = sorted(set(cases.NOT_COMPARED) - report.dirs())
    assert not stale, f"NOT_COMPARED names directories not in the report: {stale}"
    pending = uncovered(report, cases.SYNTHETIC + cases.SLIDE, cases.NOT_COMPARED)
    if pending:
        msg = (
            f"{len(pending)} reference (dir, variant)s are in no case table and not in "
            "NOT_COMPARED:\n  " + "\n  ".join(pending)
        )
        if cases.COVERAGE_ENFORCED:
            pytest.fail(msg)
        print(f"coverage not enforced before S60; {msg}")
