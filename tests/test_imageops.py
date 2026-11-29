import numpy as np
import pytest
from PIL import Image

from he_preprocessing.imageops import (
    create_mosaic,
    pad_image,
    replace_pixels,
    resize_img,
    resize_pil,
)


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


def test_resize_img_pil_in_pil_out():
    arr = np.random.default_rng(0).integers(0, 256, (32, 32, 3), np.uint8)
    pil = Image.fromarray(arr)
    out = resize_img(pil, (16, 8))
    assert isinstance(out, Image.Image)
    assert out.size == (16, 8)
    assert np.array_equal(np.array(out), np.array(resize_pil(pil, (16, 8))))


def test_resize_img_ndarray_in_ndarray_out():
    arr = np.random.default_rng(0).integers(0, 256, (32, 32, 3), np.uint8)
    out = resize_img(arr, (16, 8))
    assert isinstance(out, np.ndarray)
    assert out.shape == (8, 16, 3)
