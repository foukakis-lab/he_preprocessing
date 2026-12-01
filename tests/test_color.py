import warnings

import numpy as np
import pytest

from he_preprocessing import color


def _readonly(a):
    a = a.copy()
    a.flags.writeable = False
    return a


def test_rgb2od_does_not_write_input():
    img = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    img[0, 0] = 0
    img[3, 4, 1] = 0
    ro = _readonly(img)
    out = color.rgb2od(ro)
    assert np.array_equal(ro, img)
    expected = img.copy()
    expected[expected == 0] = 1
    assert np.array_equal(out, np.maximum(-1 * np.log(expected / 255), 1e-6))


def test_rgb2hsd_does_not_write_input():
    batch = np.random.default_rng(1).random((2, 6, 6, 3))
    batch[0, 0, 0] = 0.0
    batch[1, 2, 3, 1] = 0.0
    ro = _readonly(batch)
    out = color.rgb2hsd(ro)
    assert np.array_equal(ro, batch)
    assert out.shape == (2, 6, 6, 3)
    assert np.isfinite(out).all()
    assert np.array_equal(out, color.rgb2hsd(batch.copy()))


def test_rgb2hsd_does_not_write_hwc_input():
    tile = np.random.default_rng(2).random((6, 6, 3)) + 0.1
    ro = _readonly(tile)
    out = color.rgb2hsd(ro)
    assert np.array_equal(ro, tile)
    assert out.shape == (6, 6, 3)


def _tile(dtype):
    rng = np.random.default_rng(3)
    if dtype == np.uint8:
        return rng.integers(1, 256, (5, 7, 3), dtype=np.uint8)
    return rng.random((5, 7, 3)) + 0.1


@pytest.mark.parametrize("dtype", [np.float64, np.uint8])
def test_rgb2hsd_tile_equals_batch_of_one(dtype):
    tile = _tile(dtype)
    out_tile = color.rgb2hsd(tile)
    out_batch = color.rgb2hsd(tile[None])
    assert out_tile.shape == (5, 7, 3)
    assert out_batch.shape == (1, 5, 7, 3)
    assert np.array_equal(out_tile, out_batch[0])


def test_rgb2hsd_batch_equals_tiles_one_by_one():
    batch = np.stack([_tile(np.float64), _tile(np.float64)[::-1].copy() * 0.9])
    out = color.rgb2hsd(batch)
    assert out.shape == (2, 5, 7, 3)
    for k in range(2):
        assert np.array_equal(out[k], color.rgb2hsd(batch[k]))


def test_rgb2hsd_uint8_equals_float_path():
    rng = np.random.default_rng(4)
    tile = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    tile[0, 0] = 0
    tile[2, 3, 1] = 0
    batch = rng.integers(0, 256, (2, 5, 7, 3), dtype=np.uint8)
    for x in (tile, batch):
        out = color.rgb2hsd(x)
        assert out.dtype == np.float64
        assert np.array_equal(out, color.rgb2hsd(x.astype(np.float64) / 255.0))


def test_rgb2hsd_all_black_uint8_is_finite_and_warning_free():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = color.rgb2hsd(np.zeros((4, 4, 3), dtype=np.uint8))
    assert out.shape == (4, 4, 3)
    assert np.isfinite(out).all()


def test_rgb2hsd_does_not_write_uint8_input():
    img = np.random.default_rng(5).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    img[0, 0] = 0
    ro = _readonly(img)
    out = color.rgb2hsd(ro)
    assert np.array_equal(ro, img)
    assert np.isfinite(out).all()


_FILTERS = [
    color.filter_rgb_to_grayscale,
    color.filter_invert,
    color.filter_contrast_stretch,
    color.filter_histogram_equalization,
    color.filter_adaptive_equalization,
    color.filter_local_equalization,
]


_DEBUG_LABELS = {
    "filter_rgb_to_grayscale": "Gray",
    "filter_invert": "Inverted",
    "filter_contrast_stretch": "Contrast Stretch",
    "filter_histogram_equalization": "Hist Equalization",
    "filter_adaptive_equalization": "Adapt Equalization",
    "filter_local_equalization": "Local Equalization",
}


def _filter_img():
    return np.random.default_rng(5).integers(0, 256, (40, 40, 3), dtype=np.uint8)


@pytest.mark.filterwarnings("ignore:This might be a color image")
@pytest.mark.parametrize("func", _FILTERS, ids=lambda f: f.__name__)
def test_filter_does_not_write_input(func):
    img = _filter_img()
    ro = _readonly(img)
    func(ro)
    assert np.array_equal(ro, img)


@pytest.mark.filterwarnings("ignore:This might be a color image")
@pytest.mark.parametrize("func", _FILTERS, ids=lambda f: f.__name__)
def test_filter_debug_logs_once(func, caplog):
    img = _filter_img()
    with caplog.at_level("DEBUG", logger="he_preprocessing.color"):
        plain = func(img)
        assert not caplog.records
        logged = func(img, debug=True)
    records = [r for r in caplog.records if r.name == "he_preprocessing.color"]
    assert len(records) == 1
    assert records[0].levelname == "DEBUG"
    assert records[0].getMessage().startswith(_DEBUG_LABELS[func.__name__] + ": ")
    assert np.array_equal(plain, logged)
