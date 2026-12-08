import logging

import numpy as np
import pytest

from he_preprocessing.normalization import macenko, utils


@pytest.mark.parametrize(
    "references",
    [
        {"dataset_stain_matrix_reference": np.eye(2, 3)},
        {"dataset_maxC_reference": np.ones((1, 2))},
    ],
)
def test_macenko_rejects_an_incomplete_dataset_reference(
    references: dict[str, np.ndarray],
) -> None:
    with pytest.raises(Exception, match="If dataset_maxC_reference is None"):
        macenko.MacenkoNormalizer(**references)


def test_macenko_logs_and_returns_the_image_if_transform_fails(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_image: np.ndarray, _stains: np.ndarray) -> np.ndarray:
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    image = np.full((2, 3, 3), 60, dtype=np.uint8)
    monkeypatch.setattr(utils, "get_concentrations", fail)
    normalizer = macenko.MacenkoNormalizer(
        luminosity=False,
        dataset_stain_matrix_reference=np.eye(2, 3),
        dataset_maxC_reference=np.ones((1, 2)),
    )

    transformed = normalizer.transform(
        tile=image, slide_stain_matrix_reference=np.eye(2, 3)
    )

    np.testing.assert_array_equal(transformed, image, strict=True)
    assert not np.shares_memory(transformed, image)
    assert caplog.record_tuples == [
        (
            macenko.__name__,
            logging.WARNING,
            "Error: Eigenvalues did not converge. Returning input image.",
        )
    ]


@pytest.mark.parametrize(
    ("intensity", "luminosity"),
    [(255, True), (245, False), (180, True)],
)
def test_macenko_tissue_free_fallbacks_with_fixed_stains(
    intensity: int, luminosity: bool, caplog: pytest.LogCaptureFixture
) -> None:
    image = np.full((20, 20, 3), intensity, dtype=np.uint8)
    normalizer = macenko.MacenkoNormalizer(
        luminosity=luminosity,
        dataset_stain_matrix_reference=np.eye(2, 3),
        dataset_maxC_reference=np.ones((1, 2)),
    )

    with pytest.raises(ValueError, match="1% tissue"):
        normalizer.fit(image)
    assert normalizer.target_concentrations is None

    assert (
        normalizer.transform(image, slide_stain_matrix_reference=np.eye(2, 3)) is image
    )
    np.testing.assert_array_equal(normalizer.hematoxylin(image), np.ones((20, 20)))
    assert [record.levelno for record in caplog.records] == [logging.WARNING] * 2
    assert all("less than 1% tissue" in record.message for record in caplog.records)


@pytest.mark.parametrize("intensity", [255, 245])
def test_macenko_estimator_rejects_bright_constant_images(intensity: int) -> None:
    image = np.full((20, 20, 3), intensity, dtype=np.uint8)
    with pytest.raises(ValueError, match="1% tissue"):
        macenko.get_stain_matrix(image)


def test_macenko_estimator_rejects_an_insufficient_od_sample():
    image = np.full((10, 10, 3), 255, dtype=np.uint8)
    image[0, 0] = 50
    with pytest.raises(ValueError, match="at least two OD samples"):
        macenko.get_stain_matrix(image)


def test_tissue_threshold_includes_one_percent() -> None:
    image = np.full((10, 10, 3), 255, dtype=np.uint8)
    assert not utils.has_enough_tissue(image)
    image[0, 0] = 50
    assert utils.has_enough_tissue(image)


def test_macenko_still_estimates_and_normalizes_a_two_stain_tile() -> None:
    stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
    ramp = np.linspace(0.1, 2.0, 20)
    concentrations = np.stack(np.meshgrid(ramp, ramp), axis=-1)
    image = (255 * np.exp(-(concentrations @ stains))).astype(np.uint8)
    normalizer = macenko.MacenkoNormalizer(luminosity=False)

    normalizer.fit(image)
    transformed = normalizer.transform(image)
    hematoxylin = normalizer.hematoxylin(image)

    assert normalizer.stain_matrix_target.shape == (2, 3)
    assert transformed.shape == image.shape
    assert transformed.dtype == image.dtype
    assert hematoxylin.shape == image.shape[:2]
    assert np.isfinite(hematoxylin).all()
    assert (hematoxylin < 1).any()
