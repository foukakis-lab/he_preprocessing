"""Unit tests for the image filter recipes."""

from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from he_preprocessing.normalization import MacenkoNormalizer, ReinhardNormalizer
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
        "stain_norm": False,
        "stain_norm_mask": False,
        "stain_norm_luminosity": True,
        "stain_norm_method": "macenko",
        "remove_small_objects": False,
        "apply_mask": False,
        "mask_background": 0,
        "constant_pad_value": 0,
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


def test_stain_normalization_without_reference_names_the_settings() -> None:
    config = _config(
        stain_norm=True,
        stain_norm_method="macenko",
        stain_norm_luminosity=True,
        stain_norm_reference={"dataset_level": None, "slide_level": None},
    )

    with pytest.raises(RuntimeError, match="stain_normalizer.*dataset_level"):
        apply_image_filters(_gray_and_pink_tile(), filters2apply=config)


def test_stain_normalization_keeps_the_other_reference_errors() -> None:
    config = _config(stain_norm=True, stain_norm_method="unknown-method")
    with pytest.raises(ValueError, match="unknown-method"):
        apply_image_filters(_gray_and_pink_tile(), filters2apply=config)

    config = _config(stain_norm=True, stain_normalizer=ReinhardNormalizer())
    with pytest.raises(RuntimeError, match=r"^call fit\(\) first$"):
        apply_image_filters(_gray_and_pink_tile(), filters2apply=config)


def test_pipeline_rejects_pickle_before_loading_references(tmp_path, monkeypatch):
    def unexpected_read(*args, **kwargs):
        pytest.fail("The pipeline tried to read a checkpoint or CSV")

    monkeypatch.setattr(np, "load", unexpected_read)
    monkeypatch.setattr(
        "he_preprocessing.pipeline.filters.load_dataset_reference", unexpected_read
    )
    monkeypatch.setattr(
        "he_preprocessing.pipeline.filters.load_slide_reference", unexpected_read
    )
    config = _config(
        stain_norm=True,
        stain_normalizer=tmp_path / "legacy.pickle",
        stain_norm_reference={
            "dataset_level": "target.csv",
            "slide_level": "slide.csv",
        },
    )

    with pytest.raises(ValueError, match="not supported.*fit.*npz"):
        apply_image_filters(_gray_and_pink_tile(), filters2apply=config)


@pytest.mark.parametrize("source", ["dataset", "object", "checkpoint"])
def test_stain_pipeline_applies_dataset_target_and_selected_slide(source, tmp_path):
    dataset = tmp_path / "dataset.csv"
    slide_csv = tmp_path / "slide.csv"
    header = "mean_0,mean_1,mean_2,std_0,std_1,std_2"
    dataset.write_text(f"{header}\n70,8,2,10,7,5\n")
    slide_csv.write_text(f"slide,{header}\n1,55,0,0,22,12,10\n2,50,5,4,19,14,9\n")
    normalizer = ReinhardNormalizer(False, [70, 8, 2], [10, 7, 5])
    config = _config(
        stain_norm=True,
        stain_norm_method="reinhard",
        stain_norm_luminosity=False,
        stain_norm_mask=False,
        stain_norm_reference={"dataset_level": dataset, "slide_level": slide_csv},
    )
    if source == "object":
        config["stain_normalizer"] = normalizer
    elif source == "checkpoint":
        checkpoint = tmp_path / "reinhard.npz"
        normalizer.save(checkpoint)
        config["stain_normalizer"] = str(checkpoint)
    tile = _gray_and_pink_tile()

    actual = apply_image_filters(tile, filters2apply=config, slide=2)
    expected = normalizer.transform(
        tile, slide_means=[50, 5, 4], slide_stds=[19, 14, 9]
    )

    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual, normalizer.transform(tile))


class _SlideNormalizer(MacenkoNormalizer):
    def transform(self, image, *, slide_stain_matrix_reference=None):
        image[:, :, 0] = slide_stain_matrix_reference[0, 0]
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

    slide_csv = tmp_path / "slide.csv"
    slide_csv.write_text(
        "slide,"
        + ",".join(f"he_matrix_{i}" for i in range(6))
        + "\n1,120,0,0,0,0,0\n2,191,0,0,0,0,0\n"
    )
    paths = [first_path, second_path]
    results = filter_images(
        paths,
        _config(
            apply_mask=True,
            mask_background=173,
            stain_norm=True,
            stain_normalizer=_SlideNormalizer(),
            stain_norm_mask=False,
            stain_norm_reference={"slide_level": slide_csv},
        ),
        roi_paths=[roi_path, None],
        slides=[None, 2],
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


@pytest.mark.parametrize("apply_mask", [False, True])
@pytest.mark.parametrize(
    ("content", "error"),
    [(None, FileNotFoundError), (b"not an image", UnidentifiedImageError)],
)
def test_unreadable_roi_file_raises_and_names_the_file(
    tmp_path, content, error, apply_mask
):
    tile_path = tmp_path / "tile.png"
    Image.fromarray(_gray_and_pink_tile()).save(tile_path)
    roi_path = tmp_path / "bad_roi.png"
    if content is not None:
        roi_path.write_bytes(content)
    config = _config(apply_mask=apply_mask)

    with pytest.raises(error, match=r"bad_roi\.png"):
        apply_filters_to_image(
            _gray_and_pink_tile(), roi_f=roi_path, filters2apply=config
        )

    result = filter_images([tile_path], config, roi_paths=[roi_path])[tile_path]
    assert isinstance(result, BatchError)
    assert result.type == error.__name__
    assert "bad_roi.png" in result.message


@pytest.mark.parametrize("size", [30, 2000])
@pytest.mark.parametrize("suffix", ["bmp", "png"])
@pytest.mark.parametrize("apply_mask", [True, False])
def test_damaged_roi_file_raises_an_error_that_names_it(
    tmp_path, size, suffix, apply_mask
):
    path = tmp_path / f"roi.{suffix}"
    noise = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    Image.fromarray(noise).save(path)
    path.write_bytes(path.read_bytes()[:size])

    with pytest.raises(OSError, match=f"roi.{suffix}"):
        apply_filters_to_image(
            _gray_and_pink_tile(),
            roi_f=path,
            filters2apply=_config(apply_mask=apply_mask),
        )
