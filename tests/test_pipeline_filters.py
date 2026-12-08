"""Unit tests for the image filter recipes and their legacy entry points."""

from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from he_preprocessing.filter import filter as legacy
from he_preprocessing.pipeline.filters import (
    apply_filters_to_image,
    apply_image_filters,
    apply_image_original_filters,
)
from he_preprocessing.pipeline.runner import BatchError, filter_images


def _config(**changes):
    return {
        "green": False,
        "grays": False,
        "redPen": False,
        "greenPen": False,
        "bluePen": False,
        "remove_microtome_artifacts": False,
        "stain_norm": False,
        "remove_small_objects": False,
        "tileSize": None,
        **changes,
    }


def _gray_and_pink_tile():
    tile = np.full((32, 48, 3), 120, dtype=np.uint8)
    tile[:, 24:] = [160, 80, 150]
    return tile


def test_gray_filter_removes_only_the_gray_pixels():
    tile = _gray_and_pink_tile()
    expected = tile.copy()
    expected[:, :24] = 0

    result = apply_image_filters(
        tile, filters2apply=_config(grays=True, mask_background=None)
    )

    np.testing.assert_array_equal(result, expected)


def test_original_recipe_removes_gray_pixels_and_small_objects():
    tile = _gray_and_pink_tile()
    tile[0, 0] = [160, 80, 150]
    expected = tile.copy()
    expected[:, :24] = 0

    result = apply_image_original_filters(tile)

    np.testing.assert_array_equal(result, expected)


def test_filter_recipe_pads_to_tile_size_with_configured_value():
    tile = _gray_and_pink_tile()
    result = apply_image_filters(
        tile, filters2apply=_config(tileSize=51, constant_pad_value=173)
    )

    expected = np.full((51, 51, 3), 173, dtype=np.uint8)
    expected[9:41, 1:49] = tile
    np.testing.assert_array_equal(result, expected)


def test_legacy_filter_shims():
    assert legacy.apply_image_filters is apply_image_filters
    assert legacy.apply_image_original_filters is apply_image_original_filters


def test_filter_wrapper_loads_roi_and_accepts_pil_image(tmp_path):
    tile = _gray_and_pink_tile()
    roi = np.zeros(tile.shape[:2], dtype=np.uint8)
    roi[:, :24] = 255
    roi_path = tmp_path / "roi.png"
    Image.fromarray(roi).save(roi_path)

    result = apply_filters_to_image(
        Image.fromarray(tile),
        roi_f=roi_path,
        filters2apply=_config(apply_mask=True, mask_background=173),
    )

    expected = tile.copy()
    expected[:, 24:] = 173
    np.testing.assert_array_equal(result, expected)


def test_legacy_filter_wrapper_keeps_no_save_tuple():
    tile = _gray_and_pink_tile()
    result, info = legacy.apply_filters_to_image(
        tile, filters2apply=_config(), save=False
    )

    np.testing.assert_array_equal(result, tile)
    assert info == {}


def test_stain_normalization_without_reference_requires_fit() -> None:
    config = _config(
        stain_norm=True,
        stain_norm_method="macenko",
        stain_norm_luminosity=True,
        stain_norm_reference={"dataset_level": None, "slide_level": None},
    )

    with pytest.raises(RuntimeError, match=r"^call fit\(\) first$"):
        apply_image_filters(_gray_and_pink_tile(), filters2apply=config)


class _SlideNormalizer:
    def transform(self, image, *, slide):
        if slide is not None:
            image[:, :, 0] = slide["red"]
        return image


@pytest.mark.parametrize("workers", [1, 2])
def test_filter_images_returns_rgb_tiles_and_matches_metadata(tmp_path, workers):
    first = _gray_and_pink_tile()
    second = np.full(first.shape[:2], 77, dtype=np.uint8)
    roi = np.full(first.shape[:2], 255, dtype=np.uint8)
    roi[:, 24:] = 0

    first_path = tmp_path / "first.png"
    second_path = str(tmp_path / "second.png")
    roi_path = tmp_path / "roi.png"
    Image.fromarray(first).save(first_path)
    Image.fromarray(second).save(second_path)
    Image.fromarray(roi).save(roi_path)

    paths = [first_path, second_path]
    results = filter_images(
        paths,
        _config(
            apply_mask=True,
            mask_background=173,
            stain_norm=True,
            stain_normalizer=_SlideNormalizer(),
            stain_norm_mask=False,
        ),
        roi_paths=[roi_path, None],
        slides=[None, {"red": 191}],
        workers=workers,
    )

    expected_first = first.copy()
    expected_first[:, 24:] = 173
    expected_second = np.stack((np.full_like(second, 191), second, second), axis=-1)
    assert list(results) == paths
    np.testing.assert_array_equal(results[first_path], expected_first)
    np.testing.assert_array_equal(results[second_path], expected_second)


def test_filter_images_keeps_distinct_path_spellings_and_reports_read_errors(tmp_path):
    tile = _gray_and_pink_tile()
    path = tmp_path / "tile.png"
    Image.fromarray(tile).save(path)
    paths = [path, tmp_path / "missing.png", f"{tmp_path}/./tile.png"]

    results = filter_images(paths, _config())

    assert list(results) == paths
    error = results[paths[1]]
    assert isinstance(error, BatchError)
    assert error.type == "FileNotFoundError"
    assert "missing.png" in error.message
    for image_path in (paths[0], paths[2]):
        np.testing.assert_array_equal(results[image_path], tile)


@pytest.mark.parametrize(
    ("paths", "metadata", "message"),
    [
        (
            ["tile.png", "tile.png"],
            {"roi_paths": [None, "roi.png"], "slides": ["a", "b"]},
            "duplicate",
        ),
        (["tile.png"], {"roi_paths": []}, "roi_paths"),
        (["tile.png"], {"slides": [None, None]}, "slides"),
    ],
)
def test_filter_images_rejects_invalid_batches_before_processing(
    monkeypatch, paths, metadata, message
):
    filter_image = Mock()
    monkeypatch.setattr("he_preprocessing.pipeline.runner._filter_image", filter_image)

    with pytest.raises(ValueError, match=message):
        filter_images(paths, _config(), **metadata)

    filter_image.assert_not_called()
