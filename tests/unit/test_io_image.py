"""Tests for he_preprocessing.io.image."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from he_preprocessing.io.image import (
    load_image,
    np_to_pil,
    pil_to_np,
    save_image,
    save_thumbnail,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_save_and_load_roundtrip(tmp_path: Path, he_tile: np.ndarray) -> None:
    path = tmp_path / "sub" / "tile.png"
    save_image(he_tile, path)
    loaded = load_image(path)
    assert (loaded == he_tile).all()


def test_save_image_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "c.png"
    save_image(np.zeros((4, 4, 3), np.uint8), path)
    assert path.exists()


def test_load_image_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does-not-exist.png")


def test_save_thumbnail_preserves_aspect_ratio(tmp_path: Path) -> None:
    image = np.zeros((20, 40, 3), np.uint8)
    path = tmp_path / "thumb.jpg"
    save_thumbnail(image, path, max_size=10)
    thumb = load_image(path)
    assert thumb.shape[0] == 5
    assert thumb.shape[1] == 10


def test_save_thumbnail_rejects_bad_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_size"):
        save_thumbnail(np.zeros((4, 4, 3), np.uint8), tmp_path / "x.png", max_size=0)


def test_np_to_pil_scales_float() -> None:
    array = np.full((2, 2, 3), 0.5)
    image = np_to_pil(array)
    assert (np.array(image) == 128).all()


def test_np_to_pil_scales_bool() -> None:
    array = np.array([[True, False]])
    image = np_to_pil(array)
    assert list(np.array(image).ravel()) == [255, 0]


def test_pil_to_np_roundtrip() -> None:
    from PIL import Image

    image = Image.new("RGB", (5, 3), (10, 20, 30))
    array = pil_to_np(image)
    assert array.shape == (3, 5, 3)
    assert tuple(array[0, 0]) == (10, 20, 30)
