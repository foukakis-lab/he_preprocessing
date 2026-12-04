import logging
import warnings

import numpy as np
import pytest
from pen_upstream import UPSTREAM, boundary_grid, pen_mask

from he_preprocessing import masks


def _readonly(a):
    a = a.copy()
    a.flags.writeable = False
    return a


@pytest.fixture
def rgb_and_mask():
    rng = np.random.default_rng(0)
    img = rng.integers(1, 256, (8, 8, 3), dtype=np.uint8)
    mask = rng.random((8, 8)) > 0.5
    return _readonly(img), _readonly(mask)


@pytest.mark.parametrize("background", [255, [255, 0, 0], (255, 0, 0)])
def test_mask_rgb_background_does_not_write_input(rgb_and_mask, background):
    img, mask = rgb_and_mask
    before = img.copy()
    out = masks.mask_rgb(img, mask, background=background)
    assert np.array_equal(img, before)
    assert out is not img
    bg = [background] * 3 if isinstance(background, int) else list(background)
    assert np.array_equal(out[mask], img[mask])
    assert (out[~mask] == np.array(bg, np.uint8)).all()


def test_mask_rgb_default_does_not_write_input(rgb_and_mask):
    img, mask = rgb_and_mask
    before = img.copy()
    out = masks.mask_rgb(img, mask)
    assert np.array_equal(img, before)
    assert np.array_equal(out[mask], img[mask])
    assert (out[~mask] == 0).all()


@pytest.mark.parametrize("background", [255, [255, 0, 0]])
def test_mask_rgb_mask3_equal_channels_matches_2d(rgb_and_mask, background):
    img, mask = rgb_and_mask
    mask3 = np.dstack([mask] * 3)
    out = masks.mask_rgb(img, mask3, background=background)
    assert np.array_equal(out, masks.mask_rgb(img, mask, background=background))
    assert out.dtype == img.dtype


def test_mask_rgb_mask3_background_is_per_channel():
    img = np.full((2, 2, 3), 9, np.uint8)
    mask3 = np.ones((2, 2, 3), bool)
    mask3[0, 1, 0] = False
    out = masks.mask_rgb(img, mask3, background=[255, 1, 2])
    expected = img.copy()
    expected[0, 1, 0] = 255
    assert np.array_equal(out, expected)


def test_mask_rgb_mask3_background_does_not_write_input(rgb_and_mask):
    img, mask = rgb_and_mask
    before = img.copy()
    img.setflags(write=False)
    out = masks.mask_rgb(img, np.dstack([mask] * 3), background=[255, 0, 0])
    assert np.array_equal(img, before)
    assert out is not img


def test_mask_percent_debug_logs_and_matches(caplog):
    img = np.zeros((4, 4), np.uint8)
    img[:2] = 1
    expected = masks.mask_percent(img)
    with caplog.at_level(logging.DEBUG, logger="he_preprocessing.masks.core"):
        got = masks.mask_percent(img, debug=True)
    assert got == expected == 50.0
    assert any(
        r.levelno == logging.DEBUG and "Mask Percentage" in r.getMessage()
        for r in caplog.records
    )


def test_mask_percent_uint8_sum_does_not_wrap():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:3, :] = (128, 128, 0)  # sum 256 wrapped to 0 in uint8
    img[3:5, :] = (255, 255, 255)
    assert masks.mask_percent(img) == pytest.approx(50.0)


def test_mask_percent_all_zero_uint8_is_100():
    assert masks.mask_percent(np.zeros((4, 5, 3), dtype=np.uint8)) == 100.0


def test_mask_percent_2d_bool_mask_unchanged():
    m = np.zeros((4, 4), dtype=bool)
    m[:1] = True
    assert masks.mask_percent(m) == 75.0


def test_mask_percent_does_not_modify_input():
    img = np.zeros((6, 6, 3), dtype=np.uint8)
    img[:2] = (128, 128, 0)
    img = _readonly(img)
    before = img.copy()
    masks.mask_percent(img)
    assert np.array_equal(img, before)
    assert img.dtype == np.uint8


# --- colour mask filters (S22) ---


def _px(*pixels):
    return np.array([pixels], dtype=np.uint8)  # shape (1, n, 3)


def test_filter_grays_tolerance_edge():
    # True = keep. Differences of 15 are gray (masked out), 16 are not.
    img = _px((100, 115, 100), (100, 116, 100), (100, 100, 100), (0, 15, 30))
    out = masks.filter_grays(img)
    assert out.tolist() == [[False, True, False, True]]


def test_filter_grays_pair_difference_matters():
    # r-g and g-b within tolerance, r-b is 20 -> not gray.
    assert masks.filter_grays(_px((100, 110, 120))).tolist() == [[True]]
    # all pair differences within tolerance -> gray.
    assert masks.filter_grays(_px((100, 107, 114))).tolist() == [[False]]


def test_filter_grays_custom_tolerance():
    img = _px((100, 120, 100), (100, 130, 100))
    assert masks.filter_grays(img, tolerance=20).tolist() == [[False, True]]
    assert masks.filter_grays(img, tolerance=30).tolist() == [[False, False]]
    assert masks.filter_grays(img, tolerance=0).tolist() == [[True, True]]


def test_filter_grays_uint8_difference_does_not_wrap():
    # 10 - 250 would wrap to 16 in uint8 (<= 15 would wrongly call it gray).
    out = masks.filter_grays(_px((10, 250, 10)))
    assert out.tolist() == [[True]]


def test_filter_grays_output_types_and_shape():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    b = masks.filter_grays(img)
    f = masks.filter_grays(img, output_type="float")
    u = masks.filter_grays(img, output_type="uint8")
    assert b.shape == f.shape == u.shape == (5, 7)
    assert b.dtype == bool and f.dtype == np.float64 and u.dtype == np.uint8
    assert np.array_equal(f, b.astype(float))
    assert np.array_equal(u, b.astype(np.uint8) * 255)


def test_filter_grays_float_input():
    img = np.array([[[100.0, 115.0, 100.0], [100.0, 116.0, 100.0]]])
    assert masks.filter_grays(img).tolist() == [[False, True]]


_COLOR_CALLS = {
    "Filter Green Channel": lambda img, **kw: masks.filter_green_channel(img, **kw),
    "Filter Red": lambda img, **kw: masks.filter_red(img, 150, 80, 90, **kw),
    "Filter Green": lambda img, **kw: masks.filter_green(img, 150, 160, 140, **kw),
    "Filter Blue": lambda img, **kw: masks.filter_blue(img, 60, 120, 190, **kw),
    "Filter Grays": lambda img, **kw: masks.filter_grays(img, **kw),
}


@pytest.fixture
def color_img():
    rng = np.random.default_rng(2)
    return _readonly(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8))


@pytest.mark.parametrize("label", list(_COLOR_CALLS))
@pytest.mark.parametrize("output_type", ["bool", "float", "uint8"])
def test_color_filters_do_not_modify_input(color_img, label, output_type):
    before = color_img.copy()
    out = _COLOR_CALLS[label](color_img, output_type=output_type)
    assert np.array_equal(color_img, before)
    assert out.shape == (8, 8)


@pytest.mark.parametrize("label", list(_COLOR_CALLS))
def test_color_filters_debug_logs_and_matches(color_img, label, caplog):
    with caplog.at_level(logging.DEBUG, logger="he_preprocessing.masks.color"):
        got = _COLOR_CALLS[label](color_img, debug=True)
    assert any(
        r.levelno == logging.DEBUG
        and r.name == "he_preprocessing.masks.color"
        and label in r.getMessage()
        for r in caplog.records
    )
    assert np.array_equal(got, _COLOR_CALLS[label](color_img, debug=False))


def test_filter_green_channel_overmask_debug_message(caplog):
    img = np.full((4, 4, 3), 50, np.uint8)
    img[..., 1] = 0  # green 0 -> 100 % masked -> overmask recursion
    with caplog.at_level(logging.DEBUG, logger="he_preprocessing.masks.color"):
        masks.filter_green_channel(img, debug=True)
    assert any("overmask threshold" in r.getMessage() for r in caplog.records)


def _recursing_near_white_tile():
    img = np.full((10, 10, 3), 230, np.uint8)
    img[..., 1] = 245  # masked out until the third retry (thresh 249)
    img[:1, :5, 1] = 100  # 5 darker pixels kept: first pass masks 95 %
    return img


def test_filter_green_channel_output_converted_once():
    img = _recursing_near_white_tile()
    as_bool = masks.filter_green_channel(img)
    # the overmask retry ran: the first pass alone would give a different mask
    assert not np.array_equal(
        as_bool, masks.filter_green_channel(img, avoid_overmask=False)
    )
    as_uint8 = masks.filter_green_channel(img, output_type="uint8")
    as_float = masks.filter_green_channel(img, output_type="float")
    assert as_bool.dtype == bool
    assert set(np.unique(as_uint8)) <= {0, 255}
    assert np.array_equal(as_uint8, as_bool.astype(np.uint8) * 255)
    assert np.array_equal(as_float, as_bool.astype(float))


# --- pen mask filters (S23) ---

_PEN_CALLS = {
    "Filter Red Pen": masks.filter_red_pen,
    "Filter Green Pen": masks.filter_green_pen,
    "Filter Blue Pen": masks.filter_blue_pen,
}


@pytest.mark.parametrize("label", list(_PEN_CALLS))
@pytest.mark.parametrize("output_type", ["bool", "float", "uint8"])
def test_pen_filters_do_not_modify_input(color_img, label, output_type):
    before = color_img.copy()
    out = _PEN_CALLS[label](color_img, output_type=output_type)
    assert np.array_equal(color_img, before)
    assert out.shape == (8, 8)


@pytest.mark.parametrize("label", list(_PEN_CALLS))
def test_pen_filters_debug_logs_and_matches(color_img, label, caplog):
    with caplog.at_level(logging.DEBUG, logger="he_preprocessing.masks.pens"):
        got = _PEN_CALLS[label](color_img, debug=True)
    assert any(
        r.levelno == logging.DEBUG
        and r.name == "he_preprocessing.masks.pens"
        and label in r.getMessage()
        for r in caplog.records
    )
    assert np.array_equal(got, _PEN_CALLS[label](color_img, debug=False))


# One pixel inside a threshold triple of each pen filter (False = masked out),
# and H&E pink, which no pen filter masks (True = kept).
_PEN_PIXELS = {
    "Filter Red Pen": (200, 10, 10),  # r > 150, g < 80, b < 90
    "Filter Green Pen": (100, 200, 200),  # r < 150, g > 160, b > 140
    "Filter Blue Pen": (30, 50, 200),  # r < 60, g < 120, b > 190
}
_HE_PINK = (220, 160, 200)


@pytest.mark.parametrize("label", list(_PEN_CALLS))
def test_pen_filters_mask_pen_pixel_and_keep_he_pink(label):
    img = _px(_PEN_PIXELS[label], _HE_PINK)
    assert _PEN_CALLS[label](img).tolist() == [[False, True]]


@pytest.mark.parametrize("label", list(_PEN_CALLS))
def test_pen_filters_output_types_and_shape(label):
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    fn = _PEN_CALLS[label]
    b = fn(img)
    f = fn(img, output_type="float")
    u = fn(img, output_type="uint8")
    assert b.shape == f.shape == u.shape == (5, 7)
    assert b.dtype == bool and f.dtype == np.float64 and u.dtype == np.uint8
    assert set(np.unique(u)) <= {0, 255}
    assert np.array_equal(f, b.astype(float))
    assert np.array_equal(u, b.astype(np.uint8) * 255)


# --- pen thresholds equal upstream deep-histopath (S23b) ---

_PEN_FILTERS_BY_COLOR = {
    "red": masks.filter_red_pen,
    "green": masks.filter_green_pen,
    "blue": masks.filter_blue_pen,
}


@pytest.mark.parametrize("color", list(UPSTREAM))
def test_pen_filter_matches_upstream_thresholds_on_boundary_grid(color):
    grid = boundary_grid(color)
    assert len(grid) > 1000
    out = _PEN_FILTERS_BY_COLOR[color](grid)
    assert np.array_equal(out, ~pen_mask(grid, color))
    assert (~out).any() and out.any()


def test_filter_green_pen_keeps_pixel_only_the_removed_threshold_caught():
    # (5, 20, 50) satisfies only the removed (10, 10, 0) triple: r < 10, g > 10,
    # b > 0; every upstream green triple needs g > 30.
    img = _px((5, 20, 50))
    assert not pen_mask(img, "green").any()
    assert masks.filter_green_pen(img).tolist() == [[True]]


# --- threshold, morphology and segmentation filters (S24) ---

_MORPH_CALLS = {
    "Threshold": lambda img, **kw: masks.filter_threshold(img, 100, **kw),
    "Remove Small Objs": lambda img, **kw: masks.filter_remove_small_objects(
        img > 100, min_size=4, **kw
    ),
    "Remove Small Holes": lambda img, **kw: masks.filter_remove_small_holes(
        img > 100, min_size=4, **kw
    ),
    "Hysteresis Threshold": lambda img, **kw: masks.filter_hysteresis_threshold(
        img, **kw
    ),
    "Otsu Threshold": lambda img, **kw: masks.filter_otsu_threshold(img, **kw),
    "Otsu Local Threshold": lambda img, **kw: masks.filter_local_otsu_threshold(
        img, **kw
    ),
    "Entropy": lambda img, **kw: masks.filter_entropy(img, **kw),
    "Canny Edges": lambda img, **kw: masks.filter_canny(img, **kw),
}


@pytest.fixture
def gray_img():
    # writable: skimage rank filters (entropy, local Otsu) reject read-only input
    rng = np.random.default_rng(3)
    return rng.integers(0, 256, (16, 16), dtype=np.uint8)


@pytest.mark.parametrize("label", list(_MORPH_CALLS))
@pytest.mark.parametrize("output_type", ["bool", "float", "uint8"])
def test_morphology_filters_do_not_modify_input(gray_img, label, output_type):
    before = gray_img.copy()
    out = _MORPH_CALLS[label](gray_img, output_type=output_type)
    assert np.array_equal(gray_img, before)
    assert out.shape == gray_img.shape


def test_kmeans_and_microtome_do_not_modify_input():
    rng = np.random.default_rng(4)
    img = _readonly(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    before = img.copy()
    masks.filter_kmeans_segmentation(img, n_segments=10)
    masks.get_microtome_artifact(img)
    assert np.array_equal(img, before)


_DEBUG_CALLS = {
    **_MORPH_CALLS,
    "K-Means Segmentation": lambda img, **kw: masks.filter_kmeans_segmentation(
        np.dstack([img] * 3), n_segments=10, **kw
    ),
    "Mask RGB": lambda img, **kw: masks.get_microtome_artifact(
        np.dstack([img] * 3), **kw
    ),
}


@pytest.mark.parametrize("label", list(_DEBUG_CALLS))
def test_morphology_filters_debug_logs_and_matches(gray_img, label, caplog):
    with caplog.at_level(logging.DEBUG, logger="he_preprocessing.masks.morphology"):
        got = _DEBUG_CALLS[label](gray_img, debug=True)
    assert any(
        r.levelno == logging.DEBUG
        and r.name == "he_preprocessing.masks.morphology"
        and label in r.getMessage()
        for r in caplog.records
    )
    assert np.array_equal(got, _DEBUG_CALLS[label](gray_img, debug=False))


@pytest.mark.parametrize(
    "label",
    [
        "Threshold",
        "Remove Small Holes",
        "Hysteresis Threshold",
        "Otsu Threshold",
        "Entropy",
        "Canny Edges",
    ],
)
def test_binary_filters_output_types(gray_img, label):
    call = _MORPH_CALLS[label]
    as_bool = call(gray_img, output_type="bool")
    as_float = call(gray_img, output_type="float")
    as_uint8 = call(gray_img, output_type="uint8")
    assert as_bool.dtype == bool
    assert as_float.dtype == np.float64
    assert as_uint8.dtype == np.uint8
    assert np.array_equal(as_float, as_bool.astype(float))
    assert np.array_equal(as_uint8, as_bool.astype(np.uint8) * 255)


def test_remove_small_objects_output_types_without_retry():
    mask = np.zeros((20, 20), bool)
    mask[:3, :3] = True
    out = {
        ot: masks.filter_remove_small_objects(
            mask, min_size=4, avoid_overmask=False, output_type=ot
        )
        for ot in ("bool", "float", "uint8")
    }
    assert out["bool"].dtype == bool
    assert out["float"].dtype == np.float64
    assert out["uint8"].dtype == np.uint8
    assert np.array_equal(out["uint8"], out["bool"].astype(np.uint8) * 255)


def _retry_mask(levels):
    if levels == 1:
        # two objects (4 + 3 px) removed at min_size 5 (100 % masked); the first
        # retry (min_size 2.5) keeps both: 93 % masked
        mask = np.zeros((10, 10), bool)
        mask[:2, :2] = True
        mask[5, 5:8] = True
        return mask, 5, 7
    # one 6 px object kept at every level, 98.5 % masked: retries run to the end
    mask = np.zeros((20, 20), bool)
    mask[:2, :3] = True
    return mask, 5, 6


@pytest.mark.parametrize("levels", [1, 2])
def test_remove_small_objects_retry_converts_output_once(levels):
    mask, min_size, kept = _retry_mask(levels)
    out = {
        ot: masks.filter_remove_small_objects(mask, min_size=min_size, output_type=ot)
        for ot in ("bool", "float", "uint8")
    }
    assert out["bool"].sum() == kept
    assert out["uint8"].dtype == np.uint8
    assert set(np.unique(out["uint8"])) <= {0, 255}
    assert np.array_equal(out["uint8"], out["bool"].astype(np.uint8) * 255)
    assert out["float"].dtype == np.float64
    assert np.array_equal(out["float"], out["bool"].astype(float))


def test_local_otsu_returns_threshold_values_quirk():
    # Old quirk, ported as is: the local Otsu threshold values are returned and
    # never compared with the image; "uint8" multiplies uint8 values by 255.
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (16, 16), dtype=np.uint8)
    as_bool = masks.filter_local_otsu_threshold(img, output_type="bool")
    as_float = masks.filter_local_otsu_threshold(img, output_type="float")
    as_uint8 = masks.filter_local_otsu_threshold(img, output_type="uint8")
    assert as_bool.dtype == np.uint8  # not bool
    assert as_bool.max() > 1
    assert as_float.dtype == np.float64
    assert np.array_equal(as_float, as_bool.astype(float))
    assert np.array_equal(as_uint8, as_bool * np.uint8(255))  # wraps


def _square_mask(size):
    mask = np.zeros((30, 30), bool)
    mask.flat[:size] = True  # one connected object of `size` px (row 0 and 1)
    return mask


@pytest.mark.parametrize(
    ("size", "min_size", "kept"),
    [(50, 50, True), (49, 50, False), (188, 187.5, True), (187, 187.5, False)],
)
def test_remove_small_objects_boundary(size, min_size, kept):
    out = masks.filter_remove_small_objects(
        _square_mask(size), min_size=min_size, avoid_overmask=False, output_type="bool"
    )
    assert out.sum() == (size if kept else 0)


@pytest.mark.parametrize(
    ("size", "min_size", "filled"),
    [(50, 50, False), (49, 50, True), (188, 187.5, False), (187, 187.5, True)],
)
def test_remove_small_holes_boundary(size, min_size, filled):
    mask = np.ones((30, 30), bool)
    mask.flat[30 * 5 : 30 * 5 + size] = False  # a hole of `size` px
    out = masks.filter_remove_small_holes(mask, min_size=min_size, output_type="bool")
    assert out.all() == filled


def test_small_object_and_hole_filters_raise_no_deprecation_warning():
    mask = _square_mask(60)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        masks.filter_remove_small_objects(mask, avoid_overmask=False)
        masks.filter_remove_small_holes(mask)
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]


def test_get_microtome_artifact_returns_uint8_mask():
    rng = np.random.default_rng(6)
    img = rng.integers(0, 256, (24, 40, 3), dtype=np.uint8)
    out = masks.get_microtome_artifact(img)
    assert out.dtype == np.uint8
    assert out.shape == (24, 40)
