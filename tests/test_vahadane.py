import logging
import sys

import numpy as np
import pytest

from he_preprocessing.normalization import utils, vahadane

RUIFROK_HE = utils.normalize_rows(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]]))


def _two_stain_tile() -> np.ndarray:
    """A 40x40 tile: pure H, pure E and mixed pixels over a white background."""
    rng = np.random.default_rng(1)
    concentrations = np.zeros((40, 40, 2))
    concentrations[:, :10, 0] = rng.uniform(0.4, 1.2, (40, 10))  # H only
    concentrations[:, 12:22, 1] = rng.uniform(0.4, 1.2, (40, 10))  # E only
    concentrations[:, 24:34] = rng.uniform(0.3, 1.0, (40, 10, 2))  # mixed
    return (255 * np.exp(-concentrations @ RUIFROK_HE)).astype(np.uint8)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.sum(a * b), -1, 1))))


@pytest.mark.parametrize(
    ("intensity", "threshold"), [(255, 0.8), (250, 0.9), (245, 0.8)]
)
def test_vahadane_rejects_tiles_without_nonwhite_pixels(
    intensity: int, threshold: float
) -> None:
    image = np.full((2, 2, 3), intensity, dtype=np.uint8)

    with pytest.raises(ValueError, match="needs at least one non-white pixel"):
        vahadane.get_stain_matrix(image, threshold=threshold)


def test_vahadane_does_not_need_spams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "spams", None)
    stains = vahadane.get_stain_matrix(_two_stain_tile())
    assert stains.shape == (2, 3)


def test_vahadane_recovers_known_stains_hematoxylin_first() -> None:
    stains = vahadane.get_stain_matrix(_two_stain_tile())

    # within 3 degrees of the stains the tile was built from (measured: 1.8; the
    # L1 penalty and uint8 rounding shift the atoms slightly)
    assert _angle(stains[0], RUIFROK_HE[0]) < 3.0
    assert _angle(stains[1], RUIFROK_HE[1]) < 3.0
    assert stains[0, 0] > stains[1, 0]
    assert np.all(stains >= 0)
    np.testing.assert_allclose(np.linalg.norm(stains, axis=1), 1.0)


def test_vahadane_recovers_stains_with_other_parameters() -> None:
    stains = vahadane.get_stain_matrix(
        _two_stain_tile(), threshold=0.9, lamda=0.05, numThreads=4
    )

    assert _angle(stains[0], RUIFROK_HE[0]) < 3.0
    assert _angle(stains[1], RUIFROK_HE[1]) < 3.0


def test_vahadane_is_deterministic_and_ignores_threads() -> None:
    image = _two_stain_tile()
    first = vahadane.get_stain_matrix(image)

    np.testing.assert_array_equal(vahadane.get_stain_matrix(image), first)
    np.testing.assert_array_equal(vahadane.get_stain_matrix(image, numThreads=8), first)


def test_vahadane_subsamples_large_tiles_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vahadane, "MAX_TRAIN_PIXELS", 500)
    image = _two_stain_tile()
    first = vahadane.get_stain_matrix(image)

    np.testing.assert_array_equal(vahadane.get_stain_matrix(image), first)
    assert _angle(first[0], RUIFROK_HE[0]) < 2.0
    assert _angle(first[1], RUIFROK_HE[1]) < 2.0


def test_vahadane_single_colour_tile_gives_finite_unit_rows() -> None:
    stains = vahadane.get_stain_matrix(np.zeros((8, 8, 3), dtype=np.uint8))

    assert np.all(np.isfinite(stains))
    np.testing.assert_allclose(np.linalg.norm(stains, axis=1), 1.0)


def test_vahadane_one_nonwhite_pixel() -> None:
    image = np.full((4, 4, 3), 255, dtype=np.uint8)
    image[1, 1] = (120, 60, 140)
    stains = vahadane.get_stain_matrix(image)

    assert np.all(np.isfinite(stains))
    np.testing.assert_allclose(np.linalg.norm(stains, axis=1), 1.0)


@pytest.mark.parametrize(
    ("intensity", "luminosity"),
    [(255, True), (245, False), (180, True)],
)
def test_vahadane_tissue_free_fallbacks_with_fixed_stains(
    intensity: int, luminosity: bool, caplog: pytest.LogCaptureFixture
) -> None:
    image = np.full((20, 20, 3), intensity, dtype=np.uint8)
    stains = np.eye(2, 3)
    normalizer = vahadane.VahadaneNormalizer(
        luminosity=luminosity,
        dataset_stain_matrix_reference=stains,
    )

    with pytest.raises(ValueError, match="1% tissue"):
        normalizer.fit(image)
    assert normalizer.stain_vectors is stains

    assert normalizer.transform(image, slide_stain_matrix_reference=stains) is image
    np.testing.assert_array_equal(
        normalizer.hematoxylin(image), np.ones((20, 20)), strict=True
    )
    assert [record.levelno for record in caplog.records] == [logging.WARNING] * 2
    assert all("less than 1% tissue" in record.message for record in caplog.records)


def test_vahadane_skips_estimation_below_one_percent_tissue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_image: np.ndarray) -> np.ndarray:
        pytest.fail("A tissue-free tile reached Vahadane stain estimation")

    monkeypatch.setattr(vahadane, "get_stain_matrix", fail)
    image = np.full((10, 20, 3), 255, dtype=np.uint8)
    image[0, 0] = 50
    normalizer = vahadane.VahadaneNormalizer()

    with pytest.raises(ValueError, match="1% tissue"):
        normalizer.fit(image)
    with pytest.raises(RuntimeError, match=r"^call fit\(\) first$"):
        normalizer.transform(image)
    np.testing.assert_array_equal(
        normalizer.hematoxylin(image), np.ones((10, 20)), strict=True
    )
