"""Tests for he_preprocessing.masks.threshold."""

from __future__ import annotations

import numpy as np
import pytest

from he_preprocessing.masks.threshold import (
    canny_edges,
    entropy_mask,
    hysteresis_threshold,
    local_otsu_threshold,
    otsu_threshold,
    remove_small_holes,
    remove_small_objects,
    threshold_above,
)


def test_threshold_above() -> None:
    image = np.array([0, 5, 10, 15])
    assert list(threshold_above(image, 7)) == [False, False, True, True]


def test_otsu_threshold_bimodal(rng: np.random.Generator) -> None:
    dark = rng.integers(0, 50, (32, 16)).astype(np.uint8)
    bright = rng.integers(200, 255, (32, 16)).astype(np.uint8)
    image = np.concatenate([dark, bright], axis=1)
    mask = otsu_threshold(image)
    assert mask[:, :16].mean() < 0.1
    assert mask[:, 16:].mean() > 0.9


def test_local_otsu_threshold_accepts_rgb(he_tile: np.ndarray) -> None:
    result = local_otsu_threshold(he_tile)
    assert result.shape == he_tile.shape[:2]


def test_hysteresis_threshold_rejects_bad_bounds() -> None:
    with pytest.raises(ValueError, match="low"):
        hysteresis_threshold(np.zeros((4, 4), np.uint8), low=100, high=50)


def test_entropy_mask_accepts_rgb(he_tile: np.ndarray) -> None:
    mask = entropy_mask(he_tile)
    assert mask.dtype == np.bool_


def test_canny_edges_accepts_rgb(he_tile: np.ndarray) -> None:
    mask = canny_edges(he_tile)
    assert mask.shape == he_tile.shape[:2]


def test_remove_small_objects_drops_isolated_pixel() -> None:
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True  # big blob, kept
    mask[0, 0] = True  # isolated pixel, dropped
    result = remove_small_objects(mask, min_size=10)
    assert result[0, 0] == False  # noqa: E712
    assert result[10, 10] == True  # noqa: E712


def test_remove_small_objects_relaxes_under_overmask() -> None:
    # A real 3x3 blob (9 px), well above what a maximally-relaxed min_size=1
    # would remove -- avoids depending on scikit-image's exact <vs<= boundary
    # at the smallest possible min_size, which shifted during its own
    # min_size -> max_size deprecation transition.
    mask = np.zeros((20, 20), bool)
    mask[0:3, 0:3] = True
    result = remove_small_objects(mask, min_size=1000, overmask_threshold=10)
    assert result[1, 1] == True  # noqa: E712 -- relaxed enough to keep the blob


def test_remove_small_holes_fills_small_hole() -> None:
    mask = np.ones((20, 20), bool)
    mask[9:11, 9:11] = False  # a 2x2 hole
    result = remove_small_holes(mask, min_size=100)
    assert result.all()
