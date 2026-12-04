import logging
import warnings

import numpy as np
import pytest
import skimage.filters
from reftools.inputs import load_images

from he_preprocessing import tissue
from he_preprocessing.color import rgb2gray
from he_preprocessing.imageops import pad_image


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


def _half_tissue_tile():
    """64x64: left half dense dark texture (tissue), right half white."""
    rng = np.random.default_rng(1)
    tile = np.full((64, 64, 3), 255, np.uint8)
    tile[:, :32] = rng.integers(20, 120, (64, 32, 3), dtype=np.uint8)
    return _readonly(tile)


def _roi(side, dtype=np.uint8):
    roi = np.zeros((64, 64), np.uint8)
    if side == "left":
        roi[:, :32] = 255
    else:
        roi[:, 32:] = 255
    return roi.astype(bool) if dtype is bool else roi


@pytest.mark.parametrize("dtype", [np.uint8, bool])
def test_keep_tile_roi_over_background_half_rejects(dtype):
    tile = _half_tissue_tile()
    # whole tile: shares 0.66 / 0.53 (checks 1 / 2); right half: 0.33 / 0.06
    assert tissue.keep_tile(tile, 64, 0.5)
    assert not tissue.keep_tile(tile, 64, 0.5, roi_mask=_roi("right", dtype))


@pytest.mark.parametrize("dtype", [np.uint8, bool])
def test_keep_tile_roi_over_tissue_half_keeps(dtype):
    tile = _half_tissue_tile()
    # no ROI: the whole-tile share (0.66 / 0.53) is below 0.7; in the tissue half
    # it is 1.0 / 1.0
    assert not tissue.keep_tile(tile, 64, 0.7)
    assert tissue.keep_tile(tile, 64, 0.7, roi_mask=_roi("left", dtype))


def test_keep_tile_empty_roi_is_false():
    tile = _half_tissue_tile()
    assert not tissue.keep_tile(tile, 64, 0.0, roi_mask=np.zeros((64, 64), np.uint8))


def test_keep_tile_wrong_tile_size_is_false_with_roi():
    assert not tissue.keep_tile(
        _half_tissue_tile(), 128, 0.0, roi_mask=np.full((64, 64), 255, np.uint8)
    )


def test_keep_tile_roi_mask_does_not_write_input():
    tile = _half_tissue_tile()
    before = tile.copy()
    tissue.keep_tile(tile, 64, 0.5, roi_mask=_readonly(_roi("right")))
    assert np.array_equal(tile, before)


@pytest.mark.parametrize("shape", [(64, 32), (32, 64), (63, 64)])
def test_keep_tile_roi_shape_mismatch_raises(shape):
    roi = np.full(shape, 255, np.uint8)
    with pytest.raises(ValueError, match="roi_mask shape"):
        tissue.keep_tile(_half_tissue_tile(), 64, 0.5, roi_mask=roi)


def test_keep_tile_roi_pad_aligns_with_padded_tile():
    # dark 30x20 tile padded white to 64x64: rows 17..46, cols 22..41
    tile = _readonly(np.full((30, 20, 3), 50, np.uint8))
    x1, y1 = (64 - 30) // 2, (64 - 20) // 2
    roi = np.full((30, 20), 255, np.uint8)
    padded_tile = pad_image(tile, 64, 255)
    padded_roi = pad_image(roi, 64, 0)[..., 0].astype(bool)
    assert padded_roi.shape == (64, 64)
    assert padded_roi[x1 : x1 + 30, y1 : y1 + 20].all()
    assert padded_roi.sum() == 30 * 20
    assert (padded_tile[padded_roi] == 50).all()  # ROI sits on the dark pixels
    assert tissue.keep_tile(tile, 64, 0.9, roi_mask=roi, pad=True)
    # no ROI: the whole padded tile is mostly white, so it is rejected
    assert not tissue.keep_tile(tile, 64, 0.9, pad=True)


def test_keep_tile_roi_pad_only_area_is_empty_roi():
    tile = _readonly(np.full((30, 20, 3), 50, np.uint8))
    assert not tissue.keep_tile(
        tile, 64, 0.0, roi_mask=np.zeros((30, 20), np.uint8), pad=True
    )


@pytest.mark.parametrize("method", ["otsu", "", "OD"])
def test_get_tissue_mask_bad_method(method):
    with pytest.raises(ValueError, match="morph"):
        tissue.get_tissue_mask(_tile(30, 30), method=method)


def test_normalize_per_tissue_area_no_tissue_is_inf():
    white = _readonly(np.full((30, 30, 3), 255, np.uint8))
    assert tissue.normalize_per_tissue_area(white, 5.0) == np.inf


def _debug_cases():
    return {
        "keep_tile": (
            lambda t, d: tissue.keep_tile(t, 256, 0.5, 0.2, None, False, d),
            "Keep tile",
        ),
        "bw_histogram": (lambda t, d: tissue.bw_histogram(t, debug=d), "BW Histogram"),
        "otsu_threshold": (
            lambda t, d: tissue.otsu_threshold(t, debug=d),
            "Otsu Threshold",
        ),
        "tissue_percent_otsu": (
            lambda t, d: tissue.tissue_percent_otsu(t, debug=d),
            "Tissue Percentage Otsu",
        ),
        "background_percent_otsu": (
            lambda t, d: tissue.background_percent_otsu(t, debug=d),
            "Background Percentage Otsu",
        ),
    }


@pytest.mark.parametrize("name", list(_debug_cases()))
def test_debug_logs_label_and_keeps_value(name, caplog):
    func, label = _debug_cases()[name]
    tile = _tile(256, 256, seed=3)
    expected = func(tile, False)
    with caplog.at_level(logging.DEBUG, logger="he_preprocessing.tissue"):
        got = func(tile, True)
    assert np.array_equal(got, expected)
    assert any(
        r.levelno == logging.DEBUG and label in r.getMessage() for r in caplog.records
    )


@pytest.mark.parametrize(
    "func",
    [
        tissue.otsu_threshold,
        tissue.tissue_percent_otsu,
        tissue.background_percent_otsu,
    ],
)
def test_otsu_functions_leave_readonly_input_unchanged(func):
    tile = _tile(64, 64, seed=4)
    before = tile.copy()
    func(tile)
    assert np.array_equal(tile, before)


@pytest.mark.parametrize(("pixel", "threshold"), [(0, None), (255, np.uint8(255))])
def test_tissue_and_background_percent_otsu_include_threshold(pixel, threshold):
    tile = np.full((16, 16, 3), pixel, dtype=np.uint8)
    tissue_fraction = tissue.tissue_percent_otsu(tile, threshold)
    background_fraction = tissue.background_percent_otsu(tile, threshold)

    assert tissue_fraction == 1.0
    assert background_fraction == 0.0
    assert tissue_fraction + background_fraction == 1.0


def test_tissue_percent_otsu_rejects_float_threshold():
    tile = _tile(16, 16, seed=5)
    with pytest.raises(TypeError):
        tissue.tissue_percent_otsu(tile, threshold=200.0)


def test_keep_tile_positional_order_with_debug_last():
    tile = _tile(256, 256, seed=6)
    assert tissue.keep_tile(tile, 256, 0.5, 0.2, None, False, True) == tissue.keep_tile(
        tile, 256, 0.5
    )


# --- otsu_threshold (S25b) ---------------------------------------------------


def _two_level_tile(low, high):
    tile = np.full((40, 40, 3), low, dtype=np.uint8)
    tile[:, 20:] = high
    return _readonly(tile)


def test_otsu_threshold_empty_top_bins_matches_skimage():
    tile = _two_level_tile(60, 150)  # bins above 150 are empty
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = tissue.otsu_threshold(tile)
    assert got == skimage.filters.threshold_otsu(rgb2gray(tile))


def test_otsu_threshold_emits_no_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tissue.otsu_threshold(_two_level_tile(60, 150))
    assert not caught


@pytest.mark.parametrize("name", sorted(set(load_images()) - {"white", "black"}))
def test_otsu_threshold_matches_skimage_on_synthetic_inputs(name):
    img = load_images()[name]
    assert tissue.otsu_threshold(img) == skimage.filters.threshold_otsu(rgb2gray(img))


def test_otsu_threshold_constant_white_is_zero():
    # Documented, out of scope: skimage returns 255 for a constant image.
    assert tissue.otsu_threshold(np.full((20, 20, 3), 255, dtype=np.uint8)) == 0
