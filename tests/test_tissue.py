import numpy as np
import pytest

from he_preprocessing import tissue


def _readonly(a):
    a = a.copy()
    a.flags.writeable = False
    return a


def _tile(h, w, seed=0):
    rng = np.random.default_rng(seed)
    return _readonly(rng.integers(1, 256, (h, w, 3), dtype=np.uint8))


SMALL = [(16, 16), (20, 30), (30, 20)]

GUARDED = {
    "rgb2gray_2": tissue.rgb2gray_2,
    "get_tissue_mask_od": lambda t: tissue.get_tissue_mask(t, method="od"),
    "tissue_percent_2": tissue.tissue_percent_2,
    "normalize_per_tissue_area": lambda t: tissue.normalize_per_tissue_area(t, 1.0),
    "is_blurry_normalize": lambda t: tissue.is_blurry(t, 100, normalize=True),
    "is_blurry_masked": lambda t: tissue.is_blurry(
        t, 100, normalize=False, masked=True
    ),
}


@pytest.mark.parametrize("name", GUARDED)
@pytest.mark.parametrize("shape", SMALL)
def test_guard_rejects_tiles_below_21(name, shape):
    with pytest.raises(ValueError, match="21x21"):
        GUARDED[name](_tile(*shape))


@pytest.mark.parametrize("name", GUARDED)
def test_guard_accepts_21x21(name):
    GUARDED[name](_tile(21, 21))


def test_guard_does_not_touch_unguarded_paths():
    tile = _tile(16, 16)
    tissue.rgb2gray_1(tile)
    tissue.get_tissue_mask(tile, method="morph")
    tissue.is_blurry(tile, 100, normalize=False)
    assert not tissue.keep_tile(tile, 32, 0.5)


def test_rgb2gray_2_does_not_write_input():
    tile = _tile(40, 40)
    before = tile.copy()
    out = tissue.rgb2gray_2(tile)
    assert np.array_equal(tile, before)
    assert out.shape == (40, 40)


def test_is_blurry_masked_does_not_write_input():
    tile = _tile(40, 40)
    before = tile.copy()
    tissue.is_blurry(tile, 100, normalize=False, masked=True)
    assert np.array_equal(tile, before)


def test_keep_tile_pad_does_not_write_input():
    tile = _tile(40, 40)
    before = tile.copy()
    assert isinstance(tissue.keep_tile(tile, 64, 0.5, pad=True), bool | np.bool_)
    assert np.array_equal(tile, before)


def test_keep_tile_roi_mask_does_not_write_input():
    tile = _tile(40, 40)
    roi = _readonly(np.zeros((40, 40), np.uint8))
    before = tile.copy()
    tissue.keep_tile(tile, 40, 0.5, roi_mask=roi)
    assert np.array_equal(tile, before)


@pytest.mark.parametrize("method", ["otsu", "", "OD"])
def test_get_tissue_mask_bad_method(method):
    with pytest.raises(ValueError, match="morph"):
        tissue.get_tissue_mask(_tile(30, 30), method=method)


def test_normalize_per_tissue_area_no_tissue_is_inf():
    white = _readonly(np.full((30, 30, 3), 255, np.uint8))
    assert tissue.normalize_per_tissue_area(white, 5.0) == np.inf
