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


def test_rgb2hsd_uint8_hwc_raises_until_s12():
    img = _readonly(np.full((4, 4, 3), 128, np.uint8))
    with pytest.raises(np.exceptions.AxisError):
        color.rgb2hsd(img)
