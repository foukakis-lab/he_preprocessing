"""The new Vahadane dictionary learning against the old spams runs (D26).

Reads the git-ignored capture ``tests/reference/synthetic/vahadane_runs/``
(10 old runs per synthetic input, made by ``docs/rewrite/reference/
vahadane_runs.py``); skipped when it is absent.

Rules, against the mean of the old runs:

- stain vectors (matrices and fitted targets): per stain row, the angle between
  the new vector and the normalised old mean is at most the largest pairwise
  angle between old runs of that row plus 2 degrees;
- tiles (uint8): the old mean is rounded to the nearest uint8 value; the mean
  absolute difference of the new tile is at most the largest mean absolute
  difference of any old run plus 2 grey levels;
- hematoxylin (float in [0, 1]): the same rule, the margin being 2 grey levels
  as a fraction, 2 / 255.

`black` is a special case: the old dictionary was NaN (rank-1 input), so its
angles are undefined and its old tiles are NaN casts (all 255). The new code
returns a finite dictionary there, so the keys in ``OLD_UNDEFINED`` are not
compared (no tolerance is invented); ``tiles_slide_csv`` does not use the
learned dictionary of the tile and is compared as usual.

Inputs with under 1 % tissue (white, near_white, no_tissue) are the other
exception: since S47 ``transform`` returns them unchanged, where the old code
transformed them. They are checked to come back unchanged, not against the old
tiles (the old ones encode the bug S47 fixed).
"""

from __future__ import annotations

import numpy as np
import pytest
from reftools import inputs
from reftools.report import REFERENCE

from he_preprocessing.normalization import utils, vahadane

RUNS = REFERENCE / "synthetic" / "vahadane_runs"
ANGLE_MARGIN = 2.0
GREY_MARGIN = 2.0
RUIFROK_HE = utils.normalize_rows(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]]))

# Keys whose old values come from a NaN dictionary (angle undefined).
OLD_UNDEFINED = {"black": {"tiles_default", "tiles_no_luminosity"}}

pytestmark = pytest.mark.skipif(
    not RUNS.is_dir(), reason="vahadane_runs capture (tests/reference) is absent"
)

NAMES = sorted(p.stem for p in RUNS.glob("*.npz")) if RUNS.is_dir() else []


def _angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Degrees between rows of a and b, both (..., 3), not necessarily unit."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def _vector_budget(old: np.ndarray, new: np.ndarray) -> list[tuple[float, float]]:
    """(angle of new to old mean, allowed angle) for each stain row."""
    mean = old.mean(axis=0)
    out = []
    for row in range(2):
        runs = old[:, row]
        spread = max(_angles(x, y) for x in runs for y in runs)
        out.append((float(_angles(new[row], mean[row])), float(spread) + ANGLE_MARGIN))
    return out


def _normalizer(fit_image: np.ndarray, luminosity: bool) -> vahadane.VahadaneNormalizer:
    return vahadane.VahadaneNormalizer(luminosity=luminosity).fit(fit_image)


@pytest.mark.parametrize("name", NAMES)
def test_new_vahadane_is_inside_the_old_spread(name: str) -> None:
    images = inputs.load_images()
    image, fit_image = images[name], images[inputs.FIT_IMAGE]
    old = np.load(RUNS / f"{name}.npz")
    assert "tiles_slide_csv" in old.files

    results: dict[str, list[tuple[float, float]]] = {}
    if "matrix_default" in old.files:
        results["matrix_default"] = _vector_budget(
            old["matrix_default"], vahadane.get_stain_matrix(image)
        )
        results["matrix_thr0.9_lamda0.05"] = _vector_budget(
            old["matrix_thr0.9_lamda0.05"],
            vahadane.get_stain_matrix(image, threshold=0.9, lamda=0.05),
        )
    if "target_default" in old.files:
        for key, luminosity in (("default", True), ("no_luminosity", False)):
            target = _normalizer(fit_image, luminosity).stain_vectors
            results[f"target_{key}"] = _vector_budget(old[f"target_{key}"], target)

    tiles = {
        "tiles_slide_csv": _normalizer(fit_image, True).transform(
            image, slide_stain_matrix_reference=RUIFROK_HE
        )
    }
    if "tiles_default" in old.files:
        tiles["tiles_default"] = _normalizer(fit_image, True).transform(image)
        tiles["tiles_no_luminosity"] = _normalizer(fit_image, False).transform(image)
    for key, tile in tiles.items():
        if not utils.has_enough_tissue(utils.standardize_brightness(image)[0]):
            np.testing.assert_array_equal(tile, image)
            continue
        runs = old[key].astype(np.float64)
        mean = np.rint(runs.mean(axis=0))
        spread = max(np.mean(np.abs(run - mean)) for run in runs)
        diff = np.mean(np.abs(tile.astype(np.float64) - mean))
        results[key] = [(float(diff), float(spread) + GREY_MARGIN)]
    if "hematoxylin" in old.files:
        runs = old["hematoxylin"]
        mean = runs.mean(axis=0)
        spread = max(np.mean(np.abs(run - mean)) for run in runs)
        h = _normalizer(fit_image, True).hematoxylin(image)
        diff = np.mean(np.abs(h - mean))
        results["hematoxylin"] = [(float(diff), float(spread) + GREY_MARGIN / 255)]

    for key, rows in results.items():
        for measured, allowed in rows:
            if key in OLD_UNDEFINED.get(name, ()) or not np.isfinite(allowed):
                continue  # old dictionary was NaN: angle undefined
            assert measured <= allowed, f"{name} {key}: {measured} > {allowed}"
