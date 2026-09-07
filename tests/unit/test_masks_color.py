"""Tests for he_preprocessing.masks.color -- pen detection thresholds."""

from __future__ import annotations

import numpy as np
import pytest

from he_preprocessing._enums import PenColor
from he_preprocessing.exceptions import ImageFormatError
from he_preprocessing.masks.color import (
    PEN_COLOR_THRESHOLDS,
    gray_mask,
    green_channel_mask,
    pen_mask,
    pen_percent,
)


@pytest.mark.parametrize("color", list(PenColor))
def test_every_reference_swatch_pushed_further_is_detected(color: PenColor) -> None:
    """A pixel strictly more extreme than each reference swatch should match."""
    for r, g, b in PEN_COLOR_THRESHOLDS[color]:
        if color is PenColor.RED:
            pixel = (min(r + 20, 255), max(g - 20, 0), max(b - 20, 0))
        elif color is PenColor.GREEN:
            pixel = (max(r - 20, 0), min(g + 20, 255), min(b + 20, 255))
        else:
            pixel = (max(r - 20, 0), max(g - 20, 0), min(b + 20, 255))
        tile = np.full((2, 2, 3), pixel, np.uint8)
        assert pen_mask(tile, color).all(), (
            f"swatch {(r, g, b)} not detected for {color}"
        )


def test_pen_percent_matches_mask_mean() -> None:
    tile = np.full((4, 4, 3), (10, 10, 80), np.uint8)  # strongly blue
    assert pen_percent(tile, "blue") == pytest.approx(pen_mask(tile, "blue").mean())


def test_pen_mask_rejects_unknown_color() -> None:
    with pytest.raises(ValueError, match="purple"):
        pen_mask(np.zeros((2, 2, 3), np.uint8), "purple")


def test_pen_mask_rejects_non_rgb() -> None:
    with pytest.raises(ImageFormatError):
        pen_mask(np.zeros((2, 2), np.uint8), "red")


def test_gray_mask_flags_saturated_color_not_gray() -> None:
    gray_tile = np.full((4, 4, 3), 128, np.uint8)
    color_tile = np.zeros((4, 4, 3), np.uint8)
    color_tile[..., 0] = 255  # pure red, not gray
    assert not gray_mask(gray_tile).any()
    assert gray_mask(color_tile).all()


def test_green_channel_mask_relaxes_under_overmask() -> None:
    # A tile whose green channel is uniformly at the default threshold would
    # mask 100% of pixels; the overmask guard must relax the threshold.
    tile = np.zeros((16, 16, 3), np.uint8)
    tile[..., 1] = 210  # above default green_threshold=200
    mask = green_channel_mask(tile, green_threshold=200, overmask_threshold=50)
    from he_preprocessing.masks.coverage import mask_percent

    assert mask_percent(mask) < 100  # not fully masked out
