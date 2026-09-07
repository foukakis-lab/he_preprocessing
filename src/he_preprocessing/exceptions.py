"""Exception hierarchy for :mod:`he_preprocessing`.

Every error the package raises deliberately derives from
:class:`HEPreprocessingError`, so callers can catch the whole package with a
single ``except`` without also swallowing an unrelated built-in exception
such as ``ValueError``.
"""

from __future__ import annotations

__all__ = [
    "HEPreprocessingError",
    "ImageFormatError",
    "MissingDependencyError",
    "SlideReadError",
    "StainEstimationError",
    "StainReferenceError",
]


class HEPreprocessingError(Exception):
    """Base class for every error raised by :mod:`he_preprocessing`."""


class ImageFormatError(HEPreprocessingError, ValueError):
    """An image does not satisfy the documented shape, dtype or range contract.

    Also a :class:`ValueError`, since that is what callers of an
    image-processing function conventionally expect for a bad array.
    """


class MissingDependencyError(HEPreprocessingError, ImportError):
    """An optional dependency required by the requested feature is not installed."""

    def __init__(self, package: str, extra: str, feature: str) -> None:
        """Build the error.

        Args:
            package: Import name of the missing distribution, e.g. ``"openslide"``.
            extra: The packaging extra that provides it, e.g. ``"slide"``.
            feature: Human-readable name of the feature that needs it.
        """
        self.package = package
        self.extra = extra
        self.feature = feature
        super().__init__(
            f"{feature} requires the optional dependency {package!r}, which is not "
            f"installed. Install it with: pip install 'he-preprocessing[{extra}]'"
        )


class SlideReadError(HEPreprocessingError, OSError):
    """A whole-slide image could not be opened or read."""


class StainEstimationError(HEPreprocessingError, RuntimeError):
    """Stain-vector estimation failed, e.g. on a tile with too little tissue."""


class StainReferenceError(HEPreprocessingError, ValueError):
    """A stain-reference table is missing, malformed, or lacks the requested slide."""
