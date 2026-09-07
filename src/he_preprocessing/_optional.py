"""Lazy, explicit access to optional third-party dependencies.

The original code imported ``openslide``, ``tissueloc``, ``pandas``,
``matplotlib``, ``shapely``, ``spams`` and ``dill`` at module scope, so a
missing optional dependency broke ``import he_preprocessing`` entirely and the
resulting :class:`ImportError` never said which extra to install. Feature
modules now call these helpers at the point of use.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from he_preprocessing.exceptions import MissingDependencyError

if TYPE_CHECKING:  # pragma: no cover
    from types import ModuleType

__all__ = ["require_module", "warn_if_missing"]

# import name -> (packaging extra, human-readable feature description)
_EXTRAS: dict[str, tuple[str, str]] = {
    "matplotlib": ("viz", "Plotting and histogram rendering"),
    "openslide": ("slide", "Reading whole-slide images"),
    "pandas": ("tables", "Reading stain-reference tables"),
    "shapely": ("geometry", "Polygon-based cell and annotation geometry"),
    "tissueloc": ("slide", "Whole-slide tissue localisation"),
}


def require_module(name: str) -> ModuleType:
    """Import an optional dependency, or raise an actionable error.

    Args:
        name: Import name, e.g. ``"openslide"`` or ``"matplotlib.pyplot"``.

    Returns:
        The imported module.

    Raises:
        MissingDependencyError: If the module cannot be imported. The message
            names the packaging extra that provides it.

    Example:
        >>> require_module("numpy").__name__
        'numpy'
    """
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        root = name.split(".", maxsplit=1)[0]
        extra, feature = _EXTRAS.get(root, ("all", f"The {root} integration"))
        raise MissingDependencyError(root, extra, feature) from exc


def warn_if_missing(name: str) -> ModuleType | None:
    """Import an optional dependency, returning ``None`` instead of raising.

    Args:
        name: Import name.

    Returns:
        The module, or ``None`` if it is not installed.
    """
    try:
        return importlib.import_module(name)
    except ImportError:
        return None
