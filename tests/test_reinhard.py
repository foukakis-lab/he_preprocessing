import logging

import cv2 as cv
import numpy as np
import pytest

from he_preprocessing.normalization import reinhard


def test_transform_logs_and_returns_a_copy_on_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    image = np.full((2, 3), 255, dtype=np.uint8)
    normalizer = reinhard.ReinhardNormalizer(
        luminosity=False,
        dataset_means=[75.0, 20.0, -12.0],
        dataset_stds=[12.0, 7.0, 5.0],
    )

    transformed = normalizer.transform(tile=image)

    np.testing.assert_array_equal(transformed, image, strict=True)
    assert not np.shares_memory(transformed, image)
    assert len(caplog.records) == 1
    assert caplog.records[0].name == reinhard.__name__
    assert caplog.records[0].levelno == logging.WARNING


def test_merge_back_accepts_read_only_channels() -> None:
    image = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    channels = reinhard.lab_split(image)
    for channel in channels:
        channel.setflags(write=False)

    merged = reinhard.merge_back(*channels)

    np.testing.assert_array_equal(merged, image, strict=True)


def test_merge_back_preserves_legacy_result_for_identical_channels() -> None:
    channel = np.full((2, 2), 25, dtype=np.float32)
    channel.setflags(write=False)

    merged = reinhard.merge_back(channel, channel, channel)

    expected = np.tile(np.array([255, 70, 0], dtype=np.uint8), (2, 2, 1))
    np.testing.assert_array_equal(merged, expected, strict=True)
    np.testing.assert_array_equal(channel, np.full((2, 2), 25, dtype=np.float32))


@pytest.mark.parametrize(
    ("order", "third_view"),
    [((0, 1, 2), False), ((0, 2, 1), False), ((2, 0, 1), False), ((0, 1, 2), True)],
)
def test_merge_back_preserves_legacy_result_for_overlapping_views(
    order: tuple[int, int, int],
    third_view: bool,
) -> None:
    def channels(base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        third = base[:, 4:] if third_view else np.full((2, 3), -50, dtype=np.float32)
        views = base[:, :3], base[:, 4:1:-1], third
        return views[order[0]], views[order[1]], views[order[2]]

    base = np.arange(14, dtype=np.float32).reshape(2, 7)
    legacy_base = base.copy()
    lightness, green_red, blue_yellow = channels(legacy_base)
    lightness *= 2.55
    green_red += 128.0
    blue_yellow += 128.0
    legacy_lab = np.clip(cv.merge((lightness, green_red, blue_yellow)), 0, 255)
    expected = cv.cvtColor(legacy_lab.astype(np.uint8), cv.COLOR_LAB2RGB)
    original = base.copy()
    base.setflags(write=False)

    merged = reinhard.merge_back(*channels(base))

    np.testing.assert_array_equal(merged, expected, strict=True)
    np.testing.assert_array_equal(base, original, strict=True)


def _legacy_merge(
    lightness: np.ndarray, green_red: np.ndarray, blue_yellow: np.ndarray
) -> np.ndarray:
    lightness *= 2.55
    green_red += 128.0
    blue_yellow += 128.0
    lab = np.clip(cv.merge((lightness, green_red, blue_yellow)), 0, 255)
    return cv.cvtColor(lab.astype(np.uint8), cv.COLOR_LAB2RGB)


def test_merge_back_preserves_legacy_result_for_transposed_view() -> None:
    def channels(base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return base, base.T, np.full((3, 3), -50, dtype=np.float32)

    base = np.arange(9, dtype=np.float32).reshape(3, 3)
    expected = _legacy_merge(*channels(base.copy()))
    original = base.copy()
    base.setflags(write=False)

    merged = reinhard.merge_back(*channels(base))

    np.testing.assert_array_equal(merged, expected, strict=True)
    np.testing.assert_array_equal(base, original, strict=True)


def test_merge_back_preserves_legacy_result_for_broadcast_channel() -> None:
    row = np.arange(4, dtype=np.float32)
    broadcast = np.broadcast_to(row, (3, 4))
    assert broadcast.strides[0] == 0
    other = np.full((3, 4), 7, dtype=np.float32)
    third = np.full((3, 4), -20, dtype=np.float32)
    expected = _legacy_merge(broadcast.copy(), other.copy(), third.copy())

    merged = reinhard.merge_back(broadcast, other, third)

    np.testing.assert_array_equal(merged, expected, strict=True)
    np.testing.assert_array_equal(broadcast, np.broadcast_to(row, (3, 4)))
    np.testing.assert_array_equal(other, np.full((3, 4), 7, dtype=np.float32))
    np.testing.assert_array_equal(third, np.full((3, 4), -20, dtype=np.float32))


def test_merge_back_leaves_independent_writable_channels_unchanged() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8)
    channels = reinhard.lab_split(image)
    originals = [channel.copy() for channel in channels]

    reinhard.merge_back(*channels)

    for channel, original in zip(channels, originals, strict=True):
        np.testing.assert_array_equal(channel, original, strict=True)


def _sliding_base() -> np.ndarray:
    return np.arange(7, dtype=np.float32)


def test_merge_back_uses_logical_values_for_self_overlapping_channel() -> None:
    base = _sliding_base()
    lightness = np.lib.stride_tricks.sliding_window_view(base, 4, writeable=True)
    assert lightness.strides == (4, 4)
    green_red = np.full((4, 4), 7, dtype=np.float32)
    blue_yellow = np.full((4, 4), -20, dtype=np.float32)
    expected = _legacy_merge(lightness.copy(), green_red.copy(), blue_yellow.copy())

    merged = reinhard.merge_back(lightness, green_red, blue_yellow)

    np.testing.assert_array_equal(merged, expected, strict=True)
    np.testing.assert_array_equal(base, _sliding_base())
    np.testing.assert_array_equal(green_red, np.full((4, 4), 7, dtype=np.float32))
    np.testing.assert_array_equal(blue_yellow, np.full((4, 4), -20, dtype=np.float32))


def test_merge_back_uses_logical_values_for_identical_self_overlapping_channels() -> (
    None
):
    def view(base: np.ndarray) -> np.ndarray:
        return np.lib.stride_tricks.sliding_window_view(base, 4, writeable=True)

    scratch = view(_sliding_base())
    blue_yellow = np.full((4, 4), -20, dtype=np.float32)
    scratch *= 2.55
    scratch += 128.0
    third = blue_yellow + 128.0
    lab = np.clip(
        cv.merge(
            (
                np.ascontiguousarray(scratch),
                np.ascontiguousarray(scratch),
                np.ascontiguousarray(third),
            )
        ),
        0,
        255,
    )
    expected = cv.cvtColor(lab.astype(np.uint8), cv.COLOR_LAB2RGB)
    base = _sliding_base()
    lightness = view(base)

    merged = reinhard.merge_back(lightness, lightness, blue_yellow)

    np.testing.assert_array_equal(merged, expected, strict=True)
    np.testing.assert_array_equal(base, _sliding_base())
    np.testing.assert_array_equal(blue_yellow, np.full((4, 4), -20, dtype=np.float32))


def _reinhard() -> reinhard.ReinhardNormalizer:
    return reinhard.ReinhardNormalizer(
        luminosity=False,
        dataset_means=[75.0, 20.0, -12.0],
        dataset_stds=[12.0, 7.0, 5.0],
    )


def _one_color(color: tuple[int, int, int], size: int) -> np.ndarray:
    return np.full((size, size, 3), color, dtype=np.uint8)


def test_rounding_gives_a_one_color_tile_a_nonzero_deviation() -> None:
    _, stds = reinhard.get_mean_std(_one_color((202, 81, 61), 224))
    assert np.max(stds) > 0


@pytest.mark.parametrize("luminosity", [False, True])
@pytest.mark.parametrize(
    "tile",
    [
        _one_color((255, 255, 255), 64),
        _one_color((0, 0, 0), 64),
        _one_color((202, 81, 61), 224),
        _one_color((150, 90, 160), 7),
    ],
    ids=["white", "black", "red", "purple"],
)
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_transform_returns_a_tile_with_a_constant_channel_unchanged(
    tile: np.ndarray, luminosity: bool, caplog: pytest.LogCaptureFixture
) -> None:
    normalizer = _reinhard()
    normalizer.luminosity = luminosity
    before = tile.copy()

    assert normalizer.transform(tile) is tile
    np.testing.assert_array_equal(tile, before)
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "constant" in caplog.records[0].message


def test_transform_returns_a_gray_tile_unchanged_without_luminosity() -> None:
    tile = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=2)
    assert _reinhard().transform(tile) is tile


def test_transform_still_normalizes_a_nearly_constant_tile() -> None:
    tile = _one_color((240, 238, 241), 8)
    tile[0, 0] = (225, 215, 230)

    transformed = _reinhard().transform(tile)

    expected = _one_color((214, 177, 211), 8)  # from before the constant check
    expected[0, 0] = (56, 0, 77)
    np.testing.assert_array_equal(transformed, expected)


def test_transform_uses_slide_statistics_for_a_white_tile() -> None:
    tile = _one_color((255, 255, 255), 8)

    transformed = _reinhard().transform(
        tile, slide_means=[70.0, 8.0, 2.0], slide_stds=[10.0, 7.0, 5.0]
    )

    assert transformed is not tile
    assert (transformed != tile).any()
