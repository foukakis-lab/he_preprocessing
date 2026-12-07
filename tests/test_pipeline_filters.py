"""Unit tests for the image filter recipes and their legacy entry points."""

import numpy as np
from PIL import Image

from he_preprocessing.filter import filter as legacy
from he_preprocessing.pipeline.filters import (
    apply_filters_to_image,
    apply_image_filters,
    apply_image_original_filters,
)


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


def test_legacy_filter_list_still_runs_without_writing_outputs(tmp_path):
    path = tmp_path / "tile.png"
    Image.fromarray(_gray_and_pink_tile()).save(path)
    output = tmp_path / "out"
    roi_output = tmp_path / "roi_out"

    result = legacy.apply_filters_to_image_list(
        [path],
        _config(),
        save=True,
        display=False,
        output_dir=output,
        output_roi_path_list=[roi_output],
    )

    assert result == ([path], {})
    assert not output.exists()
    assert not roi_output.exists()
