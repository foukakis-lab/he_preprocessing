"""Mask filters, and helpers to apply and measure masks.

In the color and pen filters, True means keep the pixel and False means filtered
out. The other functions say in their own text what True means.
"""

from he_preprocessing.masks.color import (
    filter_blue,
    filter_grays,
    filter_green,
    filter_green_channel,
    filter_red,
)
from he_preprocessing.masks.core import (
    mask_gray,
    mask_percent,
    mask_rgb,
    uint8_to_bool,
)
from he_preprocessing.masks.morphology import (
    filter_canny,
    filter_entropy,
    filter_hysteresis_threshold,
    filter_kmeans_segmentation,
    filter_otsu_threshold,
    filter_remove_small_holes,
    filter_remove_small_objects,
    filter_threshold,
    get_microtome_artifact,
)
from he_preprocessing.masks.pens import (
    filter_blue_pen,
    filter_green_pen,
    filter_red_pen,
)

__all__ = [
    "filter_blue",
    "filter_blue_pen",
    "filter_canny",
    "filter_entropy",
    "filter_green",
    "filter_green_channel",
    "filter_green_pen",
    "filter_grays",
    "filter_hysteresis_threshold",
    "filter_kmeans_segmentation",
    "filter_otsu_threshold",
    "filter_red",
    "filter_red_pen",
    "filter_remove_small_holes",
    "filter_remove_small_objects",
    "filter_threshold",
    "get_microtome_artifact",
    "mask_gray",
    "mask_percent",
    "mask_rgb",
    "uint8_to_bool",
]
