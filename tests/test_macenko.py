import logging
from pathlib import Path

import numpy as np
import pytest

from he_preprocessing.normalization import load_normalizer, macenko, utils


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


_STAINS = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
_OTHER_STAINS = np.array([[0.45, 0.80, 0.40], [0.20, 0.90, 0.35]])


def _two_stain_image(stains: np.ndarray) -> np.ndarray:
    ramp = np.linspace(0.1, 1.2, 24)
    concentrations = np.stack(np.meshgrid(ramp, ramp), axis=-1)
    return (255 * np.exp(-(concentrations @ stains))).astype(np.uint8)


def _through_checkpoint(
    normalizer: macenko.MacenkoNormalizer, path: Path
) -> macenko.MacenkoNormalizer:
    normalizer.save(path)
    restored = load_normalizer(path)
    assert isinstance(restored, macenko.MacenkoNormalizer)
    return restored


@pytest.mark.parametrize("reload", [False, True])
def test_macenko_second_fit_equals_a_fresh_fit(reload: bool, tmp_path: Path) -> None:
    first, second = _two_stain_image(_STAINS), _two_stain_image(_OTHER_STAINS)
    normalizer = macenko.MacenkoNormalizer().fit(first)
    if reload:
        normalizer = _through_checkpoint(normalizer, tmp_path / "fitted.npz")
    fresh = macenko.MacenkoNormalizer().fit(second)

    normalizer.fit(second)

    np.testing.assert_array_equal(normalizer.get_he_vector(), fresh.get_he_vector())
    np.testing.assert_array_equal(normalizer.transform(first), fresh.transform(first))


@pytest.mark.parametrize("reload", [False, True])
def test_macenko_fit_keeps_a_given_stain_matrix(reload: bool, tmp_path: Path) -> None:
    normalizer = macenko.MacenkoNormalizer(
        dataset_maxC_reference=np.array([[1.2, 0.8]]),
        dataset_stain_matrix_reference=_STAINS,
    )
    if reload:
        normalizer = _through_checkpoint(normalizer, tmp_path / "given.npz")

    normalizer.fit(_two_stain_image(_STAINS)).fit(_two_stain_image(_OTHER_STAINS))

    np.testing.assert_array_equal(normalizer.get_he_vector(), _STAINS)


def _assert_skipped(
    normalizer: macenko.MacenkoNormalizer,
    tile: np.ndarray,
    caplog: pytest.LogCaptureFixture,
    slide_matrix: np.ndarray | None = None,
) -> None:
    before = tile.copy()
    caplog.clear()
    assert normalizer.transform(tile, slide_matrix) is tile
    np.testing.assert_array_equal(tile, before)
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "99th percentile" in caplog.records[0].message


@pytest.mark.parametrize(
    "color", [(150, 90, 160), (120, 120, 120), (200, 40, 90), (10, 20, 30)]
)
def test_macenko_returns_a_one_color_tile_unchanged(
    color: tuple[int, int, int], caplog: pytest.LogCaptureFixture
) -> None:
    normalizer = macenko.MacenkoNormalizer(luminosity=False)
    normalizer.fit(_two_stain_image(_STAINS))
    _assert_skipped(normalizer, np.full((32, 32, 3), color, dtype=np.uint8), caplog)


def test_macenko_zero_percentile_with_a_given_slide_matrix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    normalizer = macenko.MacenkoNormalizer(
        luminosity=False,
        dataset_maxC_reference=np.array([[1.2, 0.8]]),
        dataset_stain_matrix_reference=_STAINS,
    )
    tile = np.full((32, 32, 3), 255, dtype=np.uint8)
    tile[:16] = 255 * np.exp(-_STAINS[0])  # only the first stain
    _assert_skipped(normalizer, tile, caplog, _STAINS)

    caplog.clear()
    tile[16:] = 255 * np.exp(-_STAINS[1])  # now both stains
    assert normalizer.transform(tile, _STAINS) is not tile
    assert not caplog.records


def test_macenko_zero_percentile_returns_the_tile_before_brightness_adjustment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    normalizer = macenko.MacenkoNormalizer(
        dataset_maxC_reference=np.array([[1.2, 0.8]]),
        dataset_stain_matrix_reference=_STAINS,
    )
    tile = np.full((32, 32, 3), 230, dtype=np.uint8)
    tile[:16] = 230 * np.exp(-_STAINS[0])
    assert (utils.standardize_brightness(tile)[0] != tile).any()
    _assert_skipped(normalizer, tile, caplog, _STAINS)
