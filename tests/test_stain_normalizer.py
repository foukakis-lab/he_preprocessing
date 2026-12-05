import numpy as np
import pytest

from he_preprocessing.normalization import stain_norm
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
