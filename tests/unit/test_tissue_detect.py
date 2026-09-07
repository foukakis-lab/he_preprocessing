"""Tests for he_preprocessing.tissue.detect."""

from __future__ import annotations

import numpy as np
import pytest

from he_preprocessing.tissue.detect import (
    detect_tissue,
    is_blurry,
    keep_tile,
    tissue_mask_optical_density,
)


def test_detect_tissue_od_returns_bool_mask(he_tile: np.ndarray) -> None:
    mask = detect_tissue(he_tile, "od")
    assert mask.dtype == np.bool_
    assert mask.shape == he_tile.shape[:2]


def test_detect_tissue_rejects_tissueloc() -> None:
    with pytest.raises(ValueError, match="whole slide"):
        detect_tissue(np.zeros((4, 4, 3), np.uint8), "tissueloc")


def test_background_has_little_tissue() -> None:
    background = np.full((64, 64, 3), 240, np.uint8)  # near-white, like glass
    mask = tissue_mask_optical_density(background)
    assert mask.mean() < 0.5


def test_keep_tile_rejects_wrong_size(he_tile: np.ndarray) -> None:
    assert (
        keep_tile(he_tile, tile_size=he_tile.shape[0] + 1, tissue_threshold=0.0)
        is False
    )


def test_keep_tile_accepts_zero_threshold(he_tile: np.ndarray) -> None:
    assert keep_tile(he_tile, tile_size=he_tile.shape[0], tissue_threshold=0.0) is True


def test_keep_tile_rejects_full_threshold_on_background() -> None:
    background = np.full((32, 32, 3), 240, np.uint8)
    assert keep_tile(background, tile_size=32, tissue_threshold=0.99) is False


def test_is_blurry_flat_image_is_blurry() -> None:
    flat = np.full((32, 32, 3), 180, np.uint8)
    blurry, _ = is_blurry(flat, threshold=1.0, normalize=False)
    assert blurry is True


def test_is_blurry_no_tissue_normalized_is_blurry() -> None:
    background = np.full((32, 32, 3), 240, np.uint8)
    blurry, score = is_blurry(background, threshold=1.0, normalize=True)
    assert blurry is True
    assert score == 0.0
