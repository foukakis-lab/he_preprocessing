import csv

import numpy as np
import pytest

from he_preprocessing.normalization.references import (
    load_dataset_reference,
    load_slide_reference,
)


@pytest.mark.parametrize(
    ("method", "dataset_fields", "slide_fields"),
    [
        (
            "macenko",
            {
                "dataset_stain_matrix_reference": ("he_matrix", (2, 3)),
                "dataset_maxC_reference": ("saturation_vector", (1, 2)),
            },
            {"slide_stain_matrix_reference": ("he_matrix", (2, 3))},
        ),
        (
            "vahadane",
            {"dataset_stain_matrix_reference": ("stain_matrix", (2, 3))},
            {"slide_stain_matrix_reference": ("stain_matrix", (2, 3))},
        ),
        (
            "reinhard",
            {"dataset_means": ("mean", (3,)), "dataset_stds": ("std", (3,))},
            {"slide_means": ("mean", (3,)), "slide_stds": ("std", (3,))},
        ),
    ],
)
def test_csv_loaders_return_role_specific_keywords(
    method, dataset_fields, slide_fields, tmp_path
):
    path = tmp_path / "reference.csv"
    first = {
        f"{prefix}_{i}": i + 1
        for prefix, shape in dataset_fields.values()
        for i in range(np.prod(shape))
    }
    second = {key: value + 10 for key, value in first.items()}
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, ["slide", *first])
        writer.writeheader()
        writer.writerow(dict(first, slide="001"))
        writer.writerow(dict(second, slide="2"))

    for actual, fields, offset in (
        (load_dataset_reference(path, method), dataset_fields, 0),
        (load_slide_reference(path, method), slide_fields, 0),
        (load_slide_reference(path, method, 1), slide_fields, 0),
        (load_slide_reference(path, method, 2), slide_fields, 10),
    ):
        assert actual.keys() == fields.keys()
        for key, (_, shape) in fields.items():
            expected = (np.arange(np.prod(shape)) + 1 + offset).reshape(shape)
            np.testing.assert_array_equal(actual[key], expected)

    with pytest.raises(ValueError, match="No stain reference for slide"):
        load_slide_reference(path, method, "missing")
