"""Preprocessing toolkit for H&E-stained whole-slide image analysis.

The package is organised by concern:

- :mod:`he_preprocessing.color` -- colour-space conversion and enhancement
- :mod:`he_preprocessing.masks` -- thresholding, morphology and mask algebra
- :mod:`he_preprocessing.tissue` -- tissue detection and artefact rejection
- :mod:`he_preprocessing.normalization` -- stain normalisation (Macenko,
  Vahadane, Reinhard)
- :mod:`he_preprocessing.slide` -- whole-slide reading and tiling
- :mod:`he_preprocessing.io` -- plain image loading and saving
- :mod:`he_preprocessing.qc` -- quality control (pen marks, cell geometry)
- :mod:`he_preprocessing.pipeline` -- batch execution over slides and tiles
- :mod:`he_preprocessing.transform` -- padding, resizing, masking and tiling

Only the most commonly used names are re-exported here; everything else is
reached through its submodule. See ``MIGRATION.md`` for the mapping from the
pre-1.0 API.
"""

from __future__ import annotations

from he_preprocessing._logging import enable_logging
from he_preprocessing.exceptions import (
    HEPreprocessingError,
    ImageFormatError,
    MissingDependencyError,
    SlideReadError,
    StainEstimationError,
    StainReferenceError,
)

__version__ = "1.0.0"

__all__ = [
    "HEPreprocessingError",
    "ImageFormatError",
    "MissingDependencyError",
    "SlideReadError",
    "StainEstimationError",
    "StainReferenceError",
    "__version__",
    "enable_logging",
]
