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
def test_mask_rgb_mask3_with_background_raises(rgb_and_mask, background):
    img, mask = rgb_and_mask
    mask3 = np.dstack([mask] * 3)
    with pytest.raises(ValueError):
        masks.mask_rgb(img, mask3, background=background)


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
