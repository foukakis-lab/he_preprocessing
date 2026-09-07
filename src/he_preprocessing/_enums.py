"""Enumerations replacing the pre-1.0 magic strings.

Functions previously selected behaviour with free-form strings such as
``output_type="uint8"``, ``method="od"`` and ``pen_color="red"``, where a typo
silently fell through to a default or raised a bare ``Exception``. These enums
are ``str``-valued, so ``TissueDetectionMethod.OTSU == "otsu"`` holds and old
call sites that pass a plain string keep working, while a typo now raises
:class:`ValueError` naming the valid options.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ["PenColor", "StainMethod", "TissueDetectionMethod"]


class TissueDetectionMethod(StrEnum):
    """How to separate tissue from background."""

    OD = "od"
    """Threshold the mean optical density; robust to staining intensity."""

    OTSU = "otsu"
    """Otsu's method on the grayscale image; assumes a bimodal histogram."""

    TISSUELOC = "tissueloc"
    """Delegate to :mod:`tissueloc`; whole-slide oriented, needs the ``slide`` extra."""


class StainMethod(StrEnum):
    """Stain-normalisation algorithm."""

    MACENKO = "macenko"
    """SVD of the optical-density point cloud (Macenko et al., 2009)."""

    VAHADANE = "vahadane"
    """Sparse non-negative matrix factorisation (Vahadane et al., 2016)."""

    REINHARD = "reinhard"
    """Per-channel LAB mean/std matching (Reinhard et al., 2001)."""


class PenColor(StrEnum):
    """Marker-pen colour to detect."""

    RED = "red"
    GREEN = "green"
    BLUE = "blue"
