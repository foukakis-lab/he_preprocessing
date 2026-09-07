"""Tests for he_preprocessing.normalization.od -- the numerical core.

These are the highest-stakes tests in the suite: every stain normaliser
builds on rgb_to_od/od_to_rgb and unmix_concentrations.
"""

from __future__ import annotations

import numpy as np
import pytest

from he_preprocessing.exceptions import ImageFormatError, StainEstimationError
from he_preprocessing.normalization.od import (
    normalize_rows,
    not_white_mask,
    od_to_rgb,
    rgb_to_od,
    standardize_brightness,
    unmix_concentrations,
)


def test_rgb_to_od_zero_at_light_intensity() -> None:
    image = np.full((2, 2, 3), 240, np.uint8)
    od = rgb_to_od(image, light_intensity=240.0)
    assert np.allclose(od, 0.0)


def test_rgb_to_od_does_not_mutate_input() -> None:
    image = np.zeros((2, 2, 3), np.uint8)
    original = image.copy()
    rgb_to_od(image)
    assert (image == original).all()


def test_rgb_to_od_rejects_bad_light_intensity() -> None:
    with pytest.raises(ValueError, match="light_intensity"):
        rgb_to_od(np.zeros((2, 2, 3), np.uint8), light_intensity=0.0)


def test_rgb_to_od_rejects_non_rgb() -> None:
    with pytest.raises(ImageFormatError):
        rgb_to_od(np.zeros((2, 2), np.uint8))


@pytest.mark.parametrize("value", [1, 127, 200, 255])
def test_od_roundtrip_exact(value: int) -> None:
    image = np.full((3, 3, 3), value, np.uint8)
    assert (od_to_rgb(rgb_to_od(image)) == image).all()


def test_od_roundtrip_zero_floors_to_one() -> None:
    """rgb_to_od floors intensity at 1 before the log (avoiding log(0) = inf),
    so 0 and 1 are indistinguishable in optical-density space by design."""
    image = np.zeros((3, 3, 3), np.uint8)
    assert (od_to_rgb(rgb_to_od(image)) == 1).all()


def test_od_roundtrip_full_range() -> None:
    values = np.arange(1, 256, dtype=np.uint8)  # 0 excluded; see test above
    image = np.stack([values, values, values], axis=-1).reshape(1, 255, 3)
    assert (od_to_rgb(rgb_to_od(image)) == image).all()


def test_od_to_rgb_clips_out_of_range() -> None:
    huge = np.full((2, 2, 3), -10.0)  # negative OD -> intensity above light_intensity
    result = od_to_rgb(huge)
    assert result.max() <= 255
    assert result.dtype == np.uint8


def test_normalize_rows_unit_norm() -> None:
    result = normalize_rows(np.array([[3.0, 4.0], [1.0, 0.0]]))
    norms = np.linalg.norm(result, axis=1)
    assert np.allclose(norms, 1.0)


def test_normalize_rows_zero_row_stays_zero() -> None:
    result = normalize_rows(np.array([[0.0, 0.0], [1.0, 1.0]]))
    assert (result[0] == 0.0).all()
    assert not np.isnan(result).any()


def test_standardize_brightness_returns_uint8() -> None:
    image = np.full((8, 8, 3), 180, np.uint8)
    result, percentile = standardize_brightness(image)
    assert result.dtype == np.uint8
    assert result.shape == image.shape
    assert percentile > 0


def test_standardize_brightness_all_black_is_safe() -> None:
    image = np.zeros((4, 4, 3), np.uint8)
    result, percentile = standardize_brightness(image)
    assert percentile == 0.0
    assert (result == image).all()


def test_standardize_brightness_rejects_bad_percentile() -> None:
    with pytest.raises(ValueError, match="percentile"):
        standardize_brightness(np.zeros((2, 2, 3), np.uint8), percentile=-1.0)


def test_not_white_mask_shape_and_dtype() -> None:
    image = np.full((4, 4, 3), 250, np.uint8)  # near-white
    mask = not_white_mask(image)
    assert mask.shape == (4, 4)
    assert mask.dtype == np.bool_
    assert not mask.any()


def test_unmix_concentrations_lstsq_shape() -> None:
    stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
    image = np.full((4, 4, 3), 180, np.uint8)
    result = unmix_concentrations(image, stains, solver="lstsq")
    assert result.shape == (16, 2)


def test_unmix_concentrations_nnls_matches_scipy_reference() -> None:
    """The closed-form two-atom NNLS solver must match a generic optimizer."""
    scipy_optimize = pytest.importorskip("scipy.optimize")

    stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
    stains = stains / np.linalg.norm(stains, axis=1, keepdims=True)
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (6, 6, 3), dtype=np.uint8)
    regularizer = 0.01

    ours = unmix_concentrations(image, stains, solver="nnls", regularizer=regularizer)
    od = rgb_to_od(image).reshape(-1, 3)

    assert (ours >= 0).all()

    max_gap = 0.0
    for i in range(od.shape[0]):

        def objective(a: np.ndarray, pixel_od: np.ndarray = od[i]) -> float:
            return 0.5 * float(
                np.sum((pixel_od - a @ stains) ** 2)
            ) + regularizer * float(np.sum(a))

        reference = scipy_optimize.minimize(
            objective,
            x0=np.array([0.5, 0.5]),
            bounds=[(0, None), (0, None)],
            method="L-BFGS-B",
            options={"ftol": 1e-16, "gtol": 1e-14},
        )
        max_gap = max(max_gap, abs(objective(ours[i]) - reference.fun))

    assert max_gap < 1e-8


def test_unmix_concentrations_rejects_bad_stain_matrix_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        unmix_concentrations(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 3)))


def test_unmix_concentrations_rejects_negative_regularizer() -> None:
    stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
    with pytest.raises(ValueError, match="regularizer"):
        unmix_concentrations(np.zeros((2, 2, 3), np.uint8), stains, regularizer=-1.0)


def test_unmix_concentrations_rank_deficient_raises() -> None:
    degenerate = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # identical rows
    with pytest.raises(StainEstimationError):
        unmix_concentrations(
            np.full((2, 2, 3), 180, np.uint8), degenerate, solver="nnls"
        )
