"""Array type aliases and shape/dtype contracts used across the package.

NumPy's static type system cannot express "``(H, W, 3)`` ``uint8`` in ``[0, 255]``",
so these aliases carry the contract in their *name and docstring* while
:mod:`he_preprocessing.validation` enforces it at runtime. Every public function
documents which alias it accepts and returns.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "BoolMask",
    "ConcentrationMatrix",
    "FloatImage",
    "GrayImage",
    "LabelImage",
    "OutputDtype",
    "RGBImage",
    "StainMatrix",
    "UInt8Image",
]

RGBImage: TypeAlias = NDArray[np.uint8]
"""An ``(H, W, 3)`` ``uint8`` RGB image with values in ``[0, 255]``."""

GrayImage: TypeAlias = NDArray[np.uint8]
"""An ``(H, W)`` ``uint8`` single-channel image with values in ``[0, 255]``."""

UInt8Image: TypeAlias = NDArray[np.uint8]
"""An ``(H, W)`` or ``(H, W, C)`` ``uint8`` image with values in ``[0, 255]``."""

FloatImage: TypeAlias = NDArray[np.float64]
"""An ``(H, W)`` or ``(H, W, C)`` ``float64`` image, normally in ``[0.0, 1.0]``."""

BoolMask: TypeAlias = NDArray[np.bool_]
"""An ``(H, W)`` boolean mask; ``True`` marks the selected (foreground) pixels."""

LabelImage: TypeAlias = NDArray[np.intp]
"""An ``(H, W)`` integer label image; ``0`` is conventionally background."""

StainMatrix: TypeAlias = NDArray[np.float64]
"""A ``(2, 3)`` row-normalised stain matrix in optical-density space.

Row ``0`` is haematoxylin, row ``1`` is eosin. Each row is a unit vector.
"""

ConcentrationMatrix: TypeAlias = NDArray[np.float64]
"""An ``(H * W, 2)`` non-negative matrix of per-pixel stain concentrations.

Column ``0`` is haematoxylin, column ``1`` is eosin.
"""

OutputDtype: TypeAlias = Literal["uint8", "float", "bool"]
"""Legacy string dtype selector.

.. deprecated:: 1.0
   Prefer the explicitly typed function variants; see :doc:`MIGRATION`.
"""
