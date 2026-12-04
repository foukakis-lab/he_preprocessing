import logging

import numpy as np
import pytest

from he_preprocessing.normalization import macenko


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
        macenko.Normalizer(**references)


def test_macenko_logs_and_returns_the_image_if_transform_fails(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_image: np.ndarray) -> np.ndarray:
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    image = np.full((2, 3, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(macenko, "get_stain_matrix", fail)
    normalizer = macenko.Normalizer(standardize_brightness=False)

    transformed = normalizer.transform(I=image)

    np.testing.assert_array_equal(transformed, image, strict=True)
    assert not np.shares_memory(transformed, image)
    assert caplog.record_tuples == [
        (
            macenko.__name__,
            logging.WARNING,
            "Error: Eigenvalues did not converge. Returning input image.",
        )
    ]
