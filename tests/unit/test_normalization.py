"""Tests for the three stain-normalisation estimators."""

from __future__ import annotations

import numpy as np
import pytest

from he_preprocessing.normalization import create_normalizer
from he_preprocessing.normalization.macenko import (
    MacenkoNormalizer,
    estimate_stain_matrix,
)
from he_preprocessing.normalization.reinhard import ReinhardNormalizer, lab_mean_std
from he_preprocessing.normalization.vahadane import VahadaneNormalizer
from he_preprocessing.normalization.vahadane import (
    estimate_stain_matrix as vahadane_matrix,
)

METHODS = ["macenko", "vahadane", "reinhard"]


@pytest.mark.parametrize("method", METHODS)
def test_normalizer_fit_transform_roundtrip(
    method: str, he_tile: np.ndarray, he_tile_2: np.ndarray
) -> None:
    normalizer = create_normalizer(method)
    normalizer.fit(he_tile)
    result = normalizer.transform(he_tile_2)
    assert result.shape == he_tile_2.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("method", METHODS)
def test_normalizing_target_against_itself_is_close(
    method: str, he_tile: np.ndarray
) -> None:
    """A target run through its own fitted normaliser should roughly reproduce.

    standardize_luminosity is disabled here: with it enabled, transform()
    legitimately returns the *brightness-standardized* target (its 95th
    L-percentile rescaled to 255), which need not equal the raw, un-standardized
    input this test compares against -- that is not a round-trip failure.
    """
    normalizer = create_normalizer(method, standardize_luminosity=False)
    normalizer.fit(he_tile)
    result = normalizer.transform(he_tile)
    mean_abs_diff = np.abs(result.astype(int) - he_tile.astype(int)).mean()
    assert mean_abs_diff < 15


def test_create_normalizer_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="not-a-method"):
        create_normalizer("not-a-method")


def test_macenko_transform_before_fit_raises(he_tile: np.ndarray) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        MacenkoNormalizer().transform(he_tile)


def test_vahadane_transform_before_fit_raises(he_tile: np.ndarray) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        VahadaneNormalizer().transform(he_tile)


def test_reinhard_transform_before_fit_raises(he_tile: np.ndarray) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        ReinhardNormalizer().transform(he_tile)


def test_estimate_stain_matrix_shape(he_tile: np.ndarray) -> None:
    matrix = estimate_stain_matrix(he_tile)
    assert matrix.shape == (2, 3)
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0)


def test_vahadane_stain_matrix_nonnegative(he_tile: np.ndarray) -> None:
    matrix = vahadane_matrix(he_tile)
    assert matrix.shape == (2, 3)
    assert (matrix >= -1e-9).all()  # non-negative dictionary, up to solver tolerance


def test_reinhard_handles_flat_source_without_division_error(
    he_tile: np.ndarray,
) -> None:
    flat = np.full((8, 8, 3), 128, np.uint8)
    normalizer = ReinhardNormalizer()
    normalizer.fit(he_tile)
    result = normalizer.transform(flat)  # must not raise or produce NaN/inf
    assert np.isfinite(result).all()


def test_lab_mean_std_shape(he_tile: np.ndarray) -> None:
    means, stds = lab_mean_std(he_tile)
    assert means.shape == (3,)
    assert stds.shape == (3,)
    assert 0 <= means[0] <= 100  # L channel is unpacked to [0, 100]


def test_reinhard_slide_level_reference_used_directly(
    he_tile: np.ndarray, he_tile_2: np.ndarray
) -> None:
    normalizer = ReinhardNormalizer()
    normalizer.fit(he_tile)
    means, stds = lab_mean_std(he_tile_2)
    result = normalizer.transform(he_tile_2, source_means=means, source_stds=stds)
    assert result.shape == he_tile_2.shape
