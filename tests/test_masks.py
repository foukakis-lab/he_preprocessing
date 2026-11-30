import logging

import numpy as np
import pytest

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
