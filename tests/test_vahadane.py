import logging
import sys
from types import ModuleType

import numpy as np
import pytest

from he_preprocessing.normalization import utils, vahadane


@pytest.mark.parametrize(
    ("intensity", "threshold"), [(255, 0.8), (250, 0.9), (245, 0.8)]
)
def test_vahadane_rejects_tiles_without_nonwhite_pixels(
    monkeypatch: pytest.MonkeyPatch, intensity: int, threshold: float
) -> None:
    monkeypatch.setitem(sys.modules, "spams", None)
    image = np.full((2, 2, 3), intensity, dtype=np.uint8)

    with pytest.raises(ValueError, match="needs at least one non-white pixel"):
        vahadane.get_stain_matrix(image, threshold=threshold)


def test_vahadane_reports_missing_spams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "spams", None)
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    with pytest.raises(
        ImportError, match="spams is not installed; it is replaced in step S55"
    ):
        vahadane.get_stain_matrix(image)


def test_vahadane_trains_on_nonwhite_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.array([[[255, 255, 255], [0, 64, 128], [32, 96, 128]]], dtype=np.uint8)
    image.setflags(write=False)
    dictionary = np.array([[0, 3], [2, 0], [0, 4]], dtype=float)

    def train_dl(pixels: np.ndarray, **kwargs: object) -> np.ndarray:
        np.testing.assert_array_equal(pixels, utils.RGB_to_OD(image[0, 1:]).T)
        assert kwargs == {
            "K": 2,
            "lambda1": 0.05,
            "mode": 2,
            "modeD": 0,
            "posAlpha": True,
            "posD": True,
            "verbose": False,
            "numThreads": 3,
        }
        return dictionary

    spams = ModuleType("spams")
    monkeypatch.setattr(spams, "trainDL", train_dl, raising=False)
    monkeypatch.setitem(sys.modules, "spams", spams)

    stains = vahadane.get_stain_matrix(I=image, threshold=0.9, lamda=0.05, numThreads=3)

    np.testing.assert_allclose(stains, [[0.6, 0, 0.8], [0, 1, 0]])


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
