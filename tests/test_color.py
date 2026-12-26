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
    color.contrast_stretch,
    color.filter_histogram_equalization,
    color.filter_adaptive_equalization,
    color.filter_local_equalization,
]


def _filter_img():
    return np.random.default_rng(5).integers(0, 256, (40, 40, 3), dtype=np.uint8)


@pytest.mark.filterwarnings("ignore:This might be a color image")
@pytest.mark.parametrize("func", _FILTERS, ids=lambda f: f.__name__)
def test_filter_does_not_write_input(func):
    img = _filter_img()
    ro = _readonly(img)
    func(ro)
    assert np.array_equal(ro, img)


def _gray_img():
    return np.random.default_rng(6).integers(0, 256, (30, 30), dtype=np.uint8)


def test_hist_equalization_uint8_output_multiplied_once():
    from skimage import exposure

    img = _gray_img()
    out = color.filter_histogram_equalization(img)
    assert out.dtype == np.uint8
    expected = (exposure.equalize_hist(img, nbins=256) * 255).astype("uint8")
    assert np.array_equal(out, expected)


def test_hist_equalization_uint8_input_float_output():
    from skimage import exposure

    img = _gray_img()
    out = color.filter_histogram_equalization(img, output_type="float")
    assert out.dtype == np.float64
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.array_equal(out, exposure.equalize_hist(img, nbins=256))


def test_hist_equalization_output_dtype_follows_output_type_not_input():
    from skimage import exposure

    img = _gray_img()
    as_float = img / 255
    u8 = color.filter_histogram_equalization(as_float)
    fl = color.filter_histogram_equalization(as_float, output_type="float")
    assert u8.dtype == np.uint8
    assert fl.dtype == np.float64
    assert np.array_equal(fl, exposure.equalize_hist(as_float, nbins=256))
    assert np.array_equal(u8, (fl * 255).astype("uint8"))
    # skimage bins uint8 and float input differently, so values are close
    # (not identical) to the uint8-input result.
    u8_in = color.filter_histogram_equalization(img, output_type="float")
    assert np.allclose(fl, u8_in, atol=0.01)


def test_hist_equalization_nbins64_uint8_divided_by_255_first():
    from skimage import exposure

    img = _gray_img()
    out = color.filter_histogram_equalization(img, nbins=64)
    expected = (exposure.equalize_hist(img / 255, nbins=64) * 255).astype("uint8")
    assert out.dtype == np.uint8
    assert np.array_equal(out, expected)


_STAGE_LABELS = {
    "filter_rgb_to_hed": "RGB to HED",
    "rgb2hsd": "RGB to HSD",
    "hsd2rgb": "HSD to RGB",
    "rgb2hsv": "RGB to HSV",
    "filter_hsv_to_h": "HSV to H",
    "filter_hsv_to_s": "HSV to S",
    "filter_hsv_to_v": "HSV to S",  # old label kept verbatim
    "filter_hed_to_hematoxylin": "HED to Hematoxylin",
    "filter_hed_to_eosin": "HED to Eosin",
}


def _stage_input(name):
    rng = np.random.default_rng(7)
    rgb = rng.integers(1, 256, (12, 14, 3), dtype=np.uint8)
    if name in ("filter_rgb_to_hed", "rgb2hsd", "rgb2hsv"):
        return rgb
    if name == "hsd2rgb":
        return color.rgb2hsd(rgb)
    if name.startswith("filter_hsv_to_"):
        return color.rgb2hsv(rgb)
    return color.rgb2hed(rgb)


_STAGE_FILTERS = list(_STAGE_LABELS)


@pytest.mark.parametrize("name", _STAGE_FILTERS)
def test_stage_filter_does_not_write_input(name):
    x = _stage_input(name)
    ro = _readonly(x)
    getattr(color, name)(ro)
    assert np.array_equal(ro, x)


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("output_type", ["int", "float"])
def test_hsv_to_h_does_not_write_input(flatten, output_type):
    hsv = _stage_input("filter_hsv_to_h")
    ro = _readonly(hsv)
    out = color.filter_hsv_to_h(ro, flatten=flatten, output_type=output_type)
    assert np.array_equal(ro, hsv)
    if output_type == "int":
        assert np.array_equal(
            out, (hsv[:, :, 0] * 360).astype("int").reshape(out.shape)
        )


def test_rgb_to_hues_pure_colours():
    pixels = [
        (255, 0, 0),
        (255, 255, 0),
        (0, 255, 0),
        (0, 255, 255),
        (0, 0, 255),
        (255, 0, 255),
    ]
    rgb = np.array([pixels, pixels[::-1]], dtype=np.uint8)
    hues = color.rgb_to_hues(rgb)
    assert hues.shape == rgb.shape[:2]
    assert np.issubdtype(hues.dtype, np.integer)
    expected = [0, 60, 120, 180, 240, 300]
    assert hues.tolist() == [expected, expected[::-1]]


def test_rgb_to_hues_equals_hsv_filters():
    tile = _stage_input("rgb2hsv")
    expected = color.filter_hsv_to_h(color.rgb2hsv(tile))
    assert np.array_equal(color.rgb_to_hues(tile), expected)


def test_rgb_to_hues_leaves_input_unchanged():
    tile = _stage_input("rgb2hsv")
    tile.setflags(write=False)
    before = tile.copy()
    color.rgb_to_hues(tile)
    assert np.array_equal(tile, before)


@pytest.mark.parametrize("batch_shape", [(2,), (3, 2)])
def test_hsd2rgb_converts_batches_like_single_images(batch_shape):
    rng = np.random.default_rng(9)
    hsd = color.rgb2hsd(rng.integers(0, 256, (*batch_shape, 5, 3, 3), np.uint8))
    out = color.hsd2rgb(hsd)
    assert out.shape == hsd.shape
    for i in np.ndindex(batch_shape):
        assert np.array_equal(out[i], color.hsd2rgb(hsd[i]))


@pytest.mark.parametrize(
    "dtype",
    [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64],
)
def test_invert_integer_dtypes(dtype):
    values = np.array([0, 1, 100, 127], dtype=dtype)
    out = color.invert(values)
    assert out.tolist() == [255, 254, 155, 128]
    assert out.dtype == (np.int16 if dtype is np.int8 else dtype)


def test_invert_bool_and_float():
    for values in (np.array([False, True]), np.array([0.0, 1.0], np.float32)):
        out = color.invert(values)
        assert out.dtype == np.uint8
        assert out.tolist() == [255, 0]


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64])
def test_invert_signed_values_outside_the_image_range(dtype):
    out = color.invert(np.array([-10, 0, 255, 300], dtype=dtype))
    assert out.dtype == dtype
    assert out.tolist() == [265, 255, 0, -45]
