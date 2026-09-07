"""Tests for he_preprocessing.color.enhance."""

from __future__ import annotations

import numpy as np

from he_preprocessing.color.enhance import (
    adaptive_equalize,
    equalize,
    kmeans_segment,
    local_equalize,
    region_adjacency_merge,
)


def _structured_image(size: int = 64) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    channels = [(x * 2) % 256, (y * 2) % 256, (x + y) % 256]
    return np.stack(channels, axis=-1).astype(np.uint8)


def test_equalize_preserves_shape_and_dtype() -> None:
    image = _structured_image()
    result = equalize(image)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_adaptive_equalize_preserves_shape() -> None:
    result = adaptive_equalize(_structured_image())
    assert result.shape == (64, 64, 3)


def test_local_equalize_converts_rgb_to_gray() -> None:
    result = local_equalize(_structured_image())
    assert result.shape == (64, 64)


def test_kmeans_segment_uint8_output() -> None:
    result = kmeans_segment(_structured_image(), n_segments=20)
    assert result.dtype == np.uint8
    assert result.shape == (64, 64, 3)


def test_region_adjacency_merge_uint8_output() -> None:
    result = region_adjacency_merge(_structured_image(), n_segments=20)
    assert result.dtype == np.uint8


def test_region_adjacency_merge_handles_degenerate_slic(
    rng: np.random.Generator,
) -> None:
    """SLIC can collapse incoherent input to one segment; must not crash."""
    noise = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    result = region_adjacency_merge(noise, n_segments=50)
    assert result.shape == (64, 64, 3)
