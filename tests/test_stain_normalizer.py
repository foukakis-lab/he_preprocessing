import numpy as np
import pytest

from he_preprocessing.normalization import stain_norm


def test_custom_macenko_is_removed() -> None:
    assert not hasattr(stain_norm, "custom_macenko")
    normalizer = stain_norm.StainNormalizer(method="custom_macenko")
    with pytest.raises(AttributeError):
        normalizer.transform(np.zeros((2, 2, 3), dtype=np.uint8))
