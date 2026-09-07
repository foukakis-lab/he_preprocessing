"""Tests for he_preprocessing.validation."""

from __future__ import annotations

import numpy as np
import pytest

from he_preprocessing.exceptions import ImageFormatError
from he_preprocessing.validation import (
    as_bool_mask,
    as_rgb_uint8,
    require_gray,
    require_mask_matches,
    require_rgb_uint8,
    require_same_shape,
)


def test_require_rgb_uint8_accepts_valid() -> None:
    image = np.zeros((4, 4, 3), np.uint8)
    assert require_rgb_uint8(image) is image


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 4), np.uint8),  # wrong ndim
        np.zeros((4, 4, 4), np.uint8),  # wrong channel count
        np.zeros((4, 4, 3), np.float32),  # wrong dtype
    ],
)
def test_require_rgb_uint8_rejects_invalid(bad: np.ndarray) -> None:
    with pytest.raises(ImageFormatError):
        require_rgb_uint8(bad)


def test_require_rgb_uint8_rejects_non_array() -> None:
    with pytest.raises(ImageFormatError):
        require_rgb_uint8([[1, 2, 3]])


def test_require_gray_rejects_3d() -> None:
    with pytest.raises(ImageFormatError):
        require_gray(np.zeros((4, 4, 3), np.uint8))


def test_require_same_shape_mismatch() -> None:
    with pytest.raises(ImageFormatError):
        require_same_shape(np.zeros((4, 4)), np.zeros((5, 5)))


def test_require_mask_matches_coerces_dtype() -> None:
    image = np.zeros((4, 4, 3), np.uint8)
    mask = np.zeros((4, 4), np.uint8)
    mask[0, 0] = 255
    result = require_mask_matches(image, mask)
    assert result.dtype == np.bool_
    assert result[0, 0]
    assert not result[1, 1]


def test_as_bool_mask_float_threshold() -> None:
    mask = np.array([0.0, 0.4, 0.6, 1.0])
    assert list(as_bool_mask(mask)) == [False, False, True, True]


def test_as_bool_mask_passthrough_bool() -> None:
    mask = np.array([True, False])
    assert as_bool_mask(mask) is mask


def test_as_rgb_uint8_scales_unit_float() -> None:
    image = np.full((2, 2, 3), 0.5)
    result = as_rgb_uint8(image)
    assert result.dtype == np.uint8
    assert (result == 128).all()


def test_as_rgb_uint8_passthrough_uint8() -> None:
    image = np.zeros((2, 2, 3), np.uint8)
    assert as_rgb_uint8(image) is image
