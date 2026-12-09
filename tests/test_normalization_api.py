import numpy as np
import pytest

from he_preprocessing.normalization import (
    MacenkoNormalizer,
    ReinhardNormalizer,
    StainNormalizerBase,
    VahadaneNormalizer,
    create_normalizer,
    vahadane,
)


@pytest.mark.parametrize(
    ("method", "expected_class"),
    [
        ("macenko", MacenkoNormalizer),
        ("reinhard", ReinhardNormalizer),
        ("vahadane", VahadaneNormalizer),
    ],
)
def test_factory_fit_and_transform(method, expected_class, monkeypatch) -> None:
    stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
    ramp = np.linspace(0.1, 2.0, 20)
    concentrations = np.stack(np.meshgrid(ramp, ramp), axis=-1)
    reference = (255 * np.exp(-(concentrations @ stains))).astype(np.uint8)
    monkeypatch.setattr(vahadane, "get_stain_matrix", lambda _image: stains)

    normalizer = create_normalizer(method, luminosity=False)
    assert isinstance(normalizer, StainNormalizerBase)
    assert type(normalizer) is expected_class
    assert normalizer.luminosity is False

    for tile in (reference, np.full_like(reference, 255)):
        with pytest.raises(RuntimeError, match=r"^call fit\(\) first$"):
            normalizer.transform(tile=tile)

    assert normalizer.fit(reference=reference) is normalizer
    transformed = normalizer.transform(tile=reference)
    assert transformed.shape == reference.shape
    assert transformed.dtype == reference.dtype


def test_factory_rejects_an_unknown_method() -> None:
    with pytest.raises(ValueError, match="unknown-method"):
        create_normalizer("unknown-method")


def test_macenko_exposes_precomputed_reference_without_fit() -> None:
    saturation = np.array([[1.2, 0.8]])
    stains = np.eye(2, 3)
    normalizer = create_normalizer(
        "macenko",
        dataset_maxC_reference=saturation,
        dataset_stain_matrix_reference=stains,
    )

    actual_saturation, actual_stains = normalizer.stain_vectors
    assert actual_saturation is saturation
    assert actual_stains is stains


def test_reinhard_accepts_complete_precomputed_statistics() -> None:
    image = np.array(
        [[[120, 55, 75], [160, 70, 130]], [[80, 65, 110], [190, 130, 170]]],
        dtype=np.uint8,
    )
    fitted = ReinhardNormalizer(luminosity=False).fit(image)
    means, stds = fitted.stain_vectors
    constructor_fitted = create_normalizer(
        "reinhard", luminosity=False, dataset_means=means, dataset_stds=stds
    )

    np.testing.assert_array_equal(
        constructor_fitted.transform(image), fitted.transform(image), strict=True
    )

    incomplete = create_normalizer("reinhard", dataset_means=means)
    with pytest.raises(RuntimeError, match=r"^call fit\(\) first$"):
        incomplete.transform(image)
