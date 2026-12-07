"""Unit tests for the image filter recipes and their legacy entry points."""

import numpy as np
from PIL import Image

from he_preprocessing.filter import filter as legacy
from he_preprocessing.pipeline.filters import (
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


def test_legacy_wrapper_still_saves_the_final_image(tmp_path):
    tile = _gray_and_pink_tile()
    result, info = legacy.apply_filters_to_image(
        tile,
        filters2apply=_config(),
        image_name="tile",
        image_ext="png",
        output_dir=tmp_path,
    )

    np.testing.assert_array_equal(result, tile)
    assert info == {}
    with Image.open(tmp_path / "tile.png") as image:
        np.testing.assert_array_equal(np.asarray(image), result)
