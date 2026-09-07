"""Shared fixtures for he_preprocessing tests."""

from __future__ import annotations

import numpy as np
import pytest

# Reference haematoxylin/eosin optical-density vectors (Ruifrok & Johnston 2001).
_HAEMATOXYLIN = np.array([0.65, 0.70, 0.29])
_EOSIN = np.array([0.07, 0.99, 0.11])


def _synthetic_he_tile(
    generator: np.random.Generator,
    *,
    size: int = 96,
    concentration_scale: tuple[float, float] = (1.1, 0.9),
) -> np.ndarray:
    """Simulate an H&E tile via real Beer-Lambert two-stain mixing.

    Unlike i.i.d. Gaussian RGB noise, this actually lies on the same
    low-rank optical-density manifold real stained tissue does, which is what
    the Macenko/Vahadane stain estimators assume -- so it is a fair target
    for round-trip tests of those algorithms, not just of colour arithmetic.

    Args:
        generator: Seeded random generator.
        size: Tile side length, in pixels.
        concentration_scale: Per-stain concentration scale, roughly
            controlling how haematoxylin- vs eosin-dominant the tile looks.

    Returns:
        An ``(size, size, 3)`` ``uint8`` RGB tile.
    """
    from he_preprocessing.normalization.od import od_to_rgb

    concentrations = generator.random((size * size, 2)) * np.asarray(
        concentration_scale
    )
    optical_density = concentrations @ np.stack([_HAEMATOXYLIN, _EOSIN])
    return od_to_rgb(optical_density.reshape(size, size, 3))


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded random generator, for reproducible synthetic images."""
    return np.random.default_rng(20260907)


@pytest.fixture
def he_tile(rng: np.random.Generator) -> np.ndarray:
    """A synthetic tile with real Beer-Lambert H&E stain-mixing statistics."""
    return _synthetic_he_tile(rng, concentration_scale=(1.1, 0.9))


@pytest.fixture
def he_tile_2(rng: np.random.Generator) -> np.ndarray:
    """A second synthetic H&E tile with different stain balance.

    Used together with ``he_tile`` as a source/target pair.
    """
    return _synthetic_he_tile(rng, concentration_scale=(0.8, 1.2))
