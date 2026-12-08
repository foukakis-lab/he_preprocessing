import dill
import numpy as np
import pytest

from he_preprocessing.normalization import macenko, reinhard, stain_norm, vahadane
from he_preprocessing.normalization.stain_normalizer import StainNormalizer


def test_custom_macenko_is_removed() -> None:
    assert not hasattr(stain_norm, "custom_macenko")
    normalizer = stain_norm.StainNormalizer(method="custom_macenko")
    with pytest.raises(AttributeError):
        normalizer.transform(np.zeros((2, 2, 3), dtype=np.uint8))


def test_legacy_wrapper_path_and_call_signature() -> None:
    assert stain_norm.StainNormalizer is StainNormalizer
    image = np.array(
        [[[120, 55, 75], [160, 70, 130]], [[80, 65, 110], [190, 130, 170]]],
        dtype=np.uint8,
    )
    normalizer = StainNormalizer(image, False, "macenko", None, None)
    expected = normalizer.transform(to_transform=image, slide="slide_1")
    actual = normalizer.transform(image, "ignored", "slide_1")
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_reinhard_transform_without_csv_uses_tile_statistics() -> None:
    target = np.array(
        [[[120, 55, 75], [160, 70, 130]], [[80, 65, 110], [190, 130, 170]]],
        dtype=np.uint8,
    )
    tile = np.array(
        [[[165, 100, 145], [125, 45, 70]], [[100, 75, 110], [160, 95, 140]]],
        dtype=np.uint8,
    )
    wrapper = StainNormalizer(target, luminosity=False, method="reinhard")
    direct = reinhard.ReinhardNormalizer(luminosity=False)
    direct.fit(target)

    actual = wrapper.transform(tile)

    np.testing.assert_array_equal(actual, direct.transform(tile), strict=True)
    assert np.any(actual != tile)


@pytest.mark.parametrize(
    ("method", "module", "expected_class"),
    [
        ("macenko", macenko, macenko.MacenkoNormalizer),
        ("reinhard", reinhard, reinhard.ReinhardNormalizer),
        ("vahadane", vahadane, vahadane.VahadaneNormalizer),
    ],
)
def test_dill_loads_fitted_wrapper_with_pre_s51_class_and_state(
    method, module, expected_class, monkeypatch
) -> None:
    image = np.array(
        [[[120, 55, 75], [160, 70, 130]], [[80, 65, 110], [190, 130, 170]]],
        dtype=np.uint8,
    )
    stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
    monkeypatch.setattr(vahadane, "get_stain_matrix", lambda _image: stains)
    wrapper = StainNormalizer(image, luminosity=False, method=method)
    expected = wrapper.transform(image)
    legacy_class = type("Normalizer", (), {"__module__": module.__name__})
    legacy_state = vars(wrapper.normalizer).copy()
    legacy_state["standardize_brightness"] = legacy_state.pop("luminosity")
    legacy_normalizer = legacy_class()
    vars(legacy_normalizer).update(legacy_state)
    wrapper.normalizer = legacy_normalizer

    with monkeypatch.context() as legacy:
        legacy.setattr(module, "Normalizer", legacy_class)
        serialized = dill.dumps(wrapper)

    restored = dill.loads(serialized)
    assert type(restored.normalizer) is expected_class
    assert restored.normalizer.luminosity is False
    np.testing.assert_array_equal(restored.transform(image), expected, strict=True)
