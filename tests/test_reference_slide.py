"""Compare the new code with the public-slide reference (slide cases only).

The slide run repeats every synthetic case; only the slide cases (table
``cases.SLIDE``: the (dir, variant)s whose synthetic status is ``no-slide``,
checked without the slide in test_reference_synthetic.py) are compared here.
Skips when ``HE_PUBLIC_SLIDE`` is unset or the local reference is absent.
"""

from __future__ import annotations

import os

import cases
import pytest
from reftools import inputs
from reftools.cases import Images, RefCase, check_keys, check_pair, pairs, read_only
from reftools.report import MISSING, Report, report_path

pytestmark = pytest.mark.slide

RUN = "slide"
PAIRS = pairs(cases.SLIDE)


@pytest.fixture(scope="module")
def report() -> Report:
    if not os.environ.get(inputs.SLIDE_ENV):
        pytest.skip(f"{inputs.SLIDE_ENV} is not set")
    path = report_path(RUN)
    if not path.is_file() or not inputs.SYNTHETIC_INPUTS.is_dir():
        pytest.skip(MISSING.format(run=RUN))
    return Report.load(path)


@pytest.fixture(scope="module")
def images(report: Report) -> Images:
    return read_only(inputs.load_images())


def test_slide_run(report: Report) -> None:
    assert report.meta.get("slide_given") is True, "report was captured without --slide"


@pytest.mark.parametrize("case", cases.SLIDE, ids=lambda c: c.label)
def test_report_keys(case: RefCase, report: Report) -> None:
    check_keys(case, report)


@pytest.mark.parametrize(("case", "name"), PAIRS, ids=[c.key(n) for c, n in PAIRS])
def test_case(case: RefCase, name: str, report: Report, images: Images) -> None:
    check_pair(case, name, report, images)
