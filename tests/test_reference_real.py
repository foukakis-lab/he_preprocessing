"""Compare the new code with the real-slide reference (owner only).

Run by the owner: ``pytest -m reference_real -q --tb=no -p no:cacheprovider``.
Skips when ``HE_REAL_REFERENCE_DIR`` is unset; errors when it is set but
unusable. Output is the summary table printed by conftest (case, variant,
n pass, n fail, max abs difference, failing tile ids, notes) and nothing else:
no paths, slide names or image data.
Later steps only add cases to the tables in ``tests/cases``; see
``reftools/real.py`` for how a case is mapped onto the tiles.
"""

from __future__ import annotations

import os

import cases
import pytest
from reftools import real
from reftools.cases import RefCase

pytestmark = pytest.mark.reference_real

# Every registered case gets a row; slide cases (inputs None) say why not.
ALL_CASES = [(c, None) for c in cases.SYNTHETIC] + [
    (c, "slide case") for c in cases.SLIDE
]


CHANGED = real.load_changed()  # approved fixes: differences are not failures
CHANGED_ERRORS = real.load_changed_errors()
CHANGED_PROBLEMS = real.load_changed_problems()  # recorded structural changes


@pytest.fixture(scope="module")
def folder() -> real.Folder:
    root = os.environ.get(real.REAL_ENV)
    if not root:
        pytest.skip(f"{real.REAL_ENV} is not set")
    try:
        return real.Folder(root)
    except real.FolderError as e:
        pytest.fail(str(e), pytrace=False)  # set but unusable: never a quiet skip


def test_folder_readable(folder: real.Folder) -> None:
    assert folder.tile_ids


@pytest.mark.parametrize(
    ("case", "skip_reason"), ALL_CASES, ids=[c.label for c, _ in ALL_CASES]
)
def test_case(case: RefCase, skip_reason: str | None, folder: real.Folder) -> None:
    row = real.run_case(
        case, folder, skip_reason, CHANGED, CHANGED_ERRORS, CHANGED_PROBLEMS
    )
    real.ROWS.append(row)
    if row.neutral:  # table row is kept; shows as skipped in pytest
        pytest.skip("neutral: no old reference or changed on purpose (see table notes)")
    assert row.ok, f"{row.n_fail} failed, {row.n_pass} passed (see table)"
