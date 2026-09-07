"""Tests for he_preprocessing.transform."""

from __future__ import annotations

import numpy as np
import pytest

from he_preprocessing.transform import (
    apply_mask,
    create_mosaic,
    overlay_mask,
    pad_to_size,
    replace_color,
    resize,
    tile_image,
)


def test_pad_to_size_centers_content() -> None:
    image = np.ones((4, 6, 3), np.uint8)
    padded = pad_to_size(image, 10, value=0)
    assert padded.shape == (10, 10, 3)
    assert padded[0, 0, 0] == 0
    assert padded[5, 5, 0] == 1


def test_pad_to_size_noop_when_already_target_size() -> None:
    image = np.ones((10, 10, 3), np.uint8)
    assert pad_to_size(image, 10) is image


def test_pad_to_size_rejects_oversized_image() -> None:
    with pytest.raises(ValueError, match="larger"):
        pad_to_size(np.zeros((20, 20, 3), np.uint8), 10)


def test_resize_array() -> None:
    image = np.zeros((10, 20, 3), np.uint8)
    result = resize(image, (5, 5))
    assert isinstance(result, np.ndarray)
    assert result.shape == (5, 5, 3)


def test_resize_pil_image() -> None:
    from PIL import Image

    image = Image.new("RGB", (10, 20))
    result = resize(image, (5, 5))
    assert result.size == (5, 5)


def test_apply_mask_multiplicative_default() -> None:
    image = np.full((4, 4, 3), 100, np.uint8)
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = True
    result = apply_mask(image, mask)
    assert (result[0, 0] == 100).all()
    assert (result[1, 1] == 0).all()


def test_apply_mask_with_background_color() -> None:
    image = np.full((4, 4, 3), 100, np.uint8)
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = True
    result = apply_mask(image, mask, background=(255, 0, 0))
    assert tuple(result[1, 1]) == (255, 0, 0)
    assert tuple(result[0, 0]) == (100, 100, 100)


def test_tile_image_covers_whole_image() -> None:
    image = (np.arange(25 * 25 * 3) % 256).reshape(25, 25, 3).astype(np.uint8)
    tiles = tile_image(image, tile_size=10, offset=10)
    assert isinstance(tiles, list)
    assert len(tiles) == 9  # ceil(25/10) ** 2
    assert tiles[-1].shape == (5, 5, 3)  # cropped edge tile


def test_tile_image_with_mask_returns_pair() -> None:
    image = np.zeros((20, 20, 3), np.uint8)
    mask = np.zeros((20, 20), bool)
    tiles, mask_tiles = tile_image(image, tile_size=10, offset=10, mask=mask)
    assert len(tiles) == len(mask_tiles) == 4


def test_create_mosaic_shape() -> None:
    batch = np.zeros((6, 4, 4, 3), np.uint8)
    mosaic = create_mosaic(batch, n_columns=3)
    assert mosaic.shape == (8, 12, 3)


def test_create_mosaic_rejects_uneven_columns() -> None:
    batch = np.zeros((5, 4, 4, 3), np.uint8)
    with pytest.raises(ValueError, match="evenly divide"):
        create_mosaic(batch, n_columns=3)


def test_overlay_mask_rejects_bad_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        overlay_mask(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), bool), alpha=2.0)


def test_overlay_mask_shape() -> None:
    image = np.zeros((4, 4, 3), np.uint8)
    mask = np.zeros((4, 4), bool)
    result = overlay_mask(image, mask, alpha=0.5)
    assert result.shape == (4, 4, 3)
    assert result.dtype == np.uint8


def test_replace_color_exact_match_only() -> None:
    image = np.zeros((2, 2, 3), np.uint8)
    image[0, 0] = (10, 20, 30)
    result = replace_color(image, (10, 20, 30), (1, 2, 3))
    assert tuple(result[0, 0]) == (1, 2, 3)
    assert tuple(result[1, 1]) == (0, 0, 0)


def test_replace_color_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length"):
        replace_color(np.zeros((2, 2, 3), np.uint8), (1, 2, 3), (1, 2))
