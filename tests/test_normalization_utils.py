import numpy as np
import pytest

from he_preprocessing.normalization import utils


def test_standardize_brightness_uses_lab_lightness() -> None:
    image = np.full((2, 2, 3), 255, dtype=np.uint8)
    image[0, 0] = 0
    image.setflags(write=False)

    scaled, lightness = utils.standardize_brightness(I=image)
    np.testing.assert_array_equal(scaled, image, strict=True)
    assert lightness == 255.0

    scaled, lightness = utils.standardize_brightness(I=image, percentile=200)
    np.testing.assert_array_equal(scaled, image, strict=True)
    assert lightness == 200
    assert type(lightness) is int


@pytest.mark.parametrize("values", [[0, 4, 0], [1, 4, 1]])
def test_remove_zeros_returns_a_copy(values: list[int]) -> None:
    original = np.array(values, dtype=np.uint8)
    original.setflags(write=False)

    result = utils.remove_zeros(I=original)

    np.testing.assert_array_equal(
        result, np.array([1, 4, 1], dtype=np.uint8), strict=True
    )
    np.testing.assert_array_equal(original, values)
    assert not np.shares_memory(result, original)


def test_rgb_to_od_preserves_rgb_input() -> None:
    image = np.array([[[0, 1, 255]]], dtype=np.uint8)
    image.setflags(write=False)

    density = utils.RGB_to_OD(I=image)

    np.testing.assert_allclose(density, [[[-np.log(1 / 255), -np.log(1 / 255), 0]]])
    np.testing.assert_array_equal(image, [[[0, 1, 255]]])


def test_od_to_rgb_casts_to_uint8() -> None:
    optical_density = np.array([[[0, np.log(2), np.log(4)]]])
    optical_density.setflags(write=False)
    expected = np.array([[[255, 127, 63]]], dtype=np.uint8)

    np.testing.assert_array_equal(
        utils.OD_to_RGB(OD=optical_density), expected, strict=True
    )


def test_normalize_rows() -> None:
    rows = np.array([[3, 4, 0], [0, 0, 0]])
    rows.setflags(write=False)

    with pytest.warns(RuntimeWarning, match="invalid value"):
        normalized = utils.normalize_rows(A=rows)

    np.testing.assert_allclose(normalized, [[0.6, 0.8, 0], [np.nan] * 3])


def test_notwhite_mask_uses_strict_threshold() -> None:
    image = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    image.setflags(write=False)

    np.testing.assert_array_equal(
        utils.notwhite_mask(I=image, thresh=1.0), [[True, False]], strict=True
    )


@pytest.mark.parametrize(
    ("value", "expected"), [(3, 1), (-2.5, -1), (0, 0), (np.nan, None)]
)
def test_sign(value: float, expected: int | None) -> None:
    assert utils.sign(x=value) is expected


@pytest.mark.parametrize("lamda", [0.0, 0.01, 0.1])
@pytest.mark.parametrize(
    "stains",
    [
        [[0.65, 0.7, 0.29], [0.07, 0.99, 0.11]],
        [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]],
        [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]],
        [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ],
)
def test_get_concentrations_satisfies_kkt(
    stains: list[list[float]], lamda: float
) -> None:
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    matrix = np.array(stains)
    image.setflags(write=False)
    matrix.setflags(write=False)

    concentrations = utils.get_concentrations(I=image, stain_matrix=matrix, lamda=lamda)
    optical_density = utils.RGB_to_OD(image).reshape(-1, 3)
    gradient = (concentrations @ matrix - optical_density) @ matrix.T + lamda

    assert concentrations.shape == (256, 2)
    assert np.all(concentrations >= 0)
    assert np.all(gradient >= -1e-12)
    np.testing.assert_allclose(gradient * concentrations, 0, atol=1e-12)


def test_get_concentrations_selects_all_four_active_sets() -> None:
    image = np.array([[[255, 255, 255], [64, 255, 255], [255, 64, 255], [64, 64, 255]]])
    stains = np.eye(2, 3)

    concentrations = utils.get_concentrations(image, stains, lamda=0.1, numThreads=8)

    active = -np.log(64 / 255) - 0.1
    np.testing.assert_allclose(
        concentrations, [[0, 0], [active, 0], [0, active], [active, active]]
    )


@pytest.mark.parametrize("shape", [(3, 2), (3,), (3, 3)])
def test_get_concentrations_rejects_bad_stain_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"shape \(2, 3\)"):
        utils.get_concentrations(np.ones((1, 1, 3), dtype=np.uint8), np.ones(shape))


def test_get_concentrations_uses_second_of_identical_stains() -> None:
    image = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    stain = np.full(3, 1 / np.sqrt(3))
    stains = np.stack((stain, stain))

    concentrations = utils.get_concentrations(image, stains)

    expected = utils.RGB_to_OD(image)[0, 0] @ stain - 0.01
    np.testing.assert_allclose(concentrations, [[0, expected], [0, 0]])
