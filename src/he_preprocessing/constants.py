"""Domain constants and tunable defaults.

Every value here is a *default*, exposed so callers can see and override it.
The pre-1.0 ``constants`` module also carried a ``bcolors`` class of raw ANSI
escape codes used to colour ``print`` output; diagnostics now go through
:mod:`logging`, so it has been removed.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "CELL_CLASS_COLORS",
    "DEFAULT_LIGHT_INTENSITY",
    "DEFAULT_SCALE_FACTOR",
    "DEFAULT_THUMBNAIL_SIZE",
    "TISSUE_HIGH_THRESHOLD",
    "TISSUE_LOW_THRESHOLD",
]

TISSUE_HIGH_THRESHOLD: Final = 80.0
"""Tissue percentage at or above which a tile is considered mostly tissue."""

TISSUE_LOW_THRESHOLD: Final = 10.0
"""Tissue percentage below which a tile is considered essentially background."""

DEFAULT_SCALE_FACTOR: Final = 32
"""Default downsample factor for slide overviews and thumbnails."""

DEFAULT_THUMBNAIL_SIZE: Final = 300
"""Default longest-edge size, in pixels, for generated thumbnails."""

DEFAULT_LIGHT_INTENSITY: Final = 240.0
"""Transmitted-light intensity :math:`I_0` used for RGB-to-optical-density conversion.

The Macenko paper uses ``240``; a value of ``255`` corresponds to assuming the
brightest representable pixel is pure background.
"""

CELL_CLASS_COLORS: Final[dict[str, tuple[int, int, int]]] = {
    "Tumor": (255, 0, 0),
    "Stroma": (0, 128, 0),
    "Immune cells": (128, 0, 128),
    "Other": (255, 255, 0),
}
"""RGB colours used when rendering per-class cell masks.

The pre-1.0 form was a nested dict of ``{"cname", "r_channel", "g_channel",
"b_channel"}`` per class; a plain ``(r, g, b)`` tuple carries the same
information and indexes directly into NumPy.
"""
