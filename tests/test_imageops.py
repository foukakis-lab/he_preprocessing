import numpy as np
import pytest

from he_preprocessing.imageops import create_mosaic, pad_image, replace_pixels


def test_create_mosaic_indivisible_columns_asserts():
    with pytest.raises(AssertionError):
        create_mosaic(np.zeros((4, 8, 8, 3), np.uint8), ncols=3)


def test_pad_image_larger_than_size_asserts():
    with pytest.raises(AssertionError):
        pad_image(np.zeros((200, 300, 3), np.uint8), 256)


def test_replace_pixels_writes_into_and_returns_its_input():
    # Documents the in-place write kept until S26.
    img = np.full((4, 4, 3), 255, np.uint8)
    out = replace_pixels(img, [255, 255, 255], [0, 0, 0])
    assert out is img
    assert not img.any()
