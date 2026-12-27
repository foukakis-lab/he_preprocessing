import csv
from pathlib import Path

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


def _slide_csv(tmp_path: Path, ids: list[str], mean_1: str = "2") -> Path:
    """One row per ID; ``mean_0`` is the row number."""
    path = tmp_path / "slides.csv"
    rows = [f"{slide},{row},{mean_1},3,4,5,6" for row, slide in enumerate(ids)]
    header = "slide,mean_0,mean_1,mean_2,std_0,std_1,std_2"
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


@pytest.mark.parametrize(
    ("ids", "slide", "row"),
    [
        (["2", "001"], "001", 1),
        (["1", "001"], "001", 1),
        (["001", "1"], "1", 1),
        (["001", "1"], 1, 1),
        (["2", "", "1"], 1, 2),
        (["x", "NA"], "NA", 1),
    ],
)
def test_slide_id_is_matched_as_text(
    ids: list[str], slide: object, row: int, tmp_path: Path
) -> None:
    reference = load_slide_reference(_slide_csv(tmp_path, ids), "reinhard", slide)
    assert reference["slide_means"][0] == row


@pytest.mark.parametrize("slide", [1, "1"])
def test_slide_id_without_an_exact_match_is_compared_as_a_number(
    slide: object, tmp_path: Path
) -> None:
    path = _slide_csv(tmp_path, ["2", "001"])
    assert load_slide_reference(path, "reinhard", slide)["slide_means"][0] == 1


@pytest.mark.parametrize("slide", ["9", "", "1"])
def test_unknown_or_empty_slide_id_is_an_error(slide: str, tmp_path: Path) -> None:
    path = _slide_csv(tmp_path, ["a", "", "001"])
    with pytest.raises(ValueError, match="No stain reference for slide"):
        load_slide_reference(path, "reinhard", slide)


def test_slide_reference_without_slide_column_or_id(tmp_path: Path) -> None:
    path = tmp_path / "one.csv"
    path.write_text("mean_0,mean_1,mean_2,std_0,std_1,std_2\n1,2,3,4,5,6\n")
    assert load_slide_reference(path, "reinhard")["slide_means"][0] == 1
    with pytest.raises(KeyError, match="slide"):
        load_slide_reference(path, "reinhard", "a")


def test_empty_number_is_nan(tmp_path: Path) -> None:
    path = _slide_csv(tmp_path, ["a"], mean_1="")
    means = load_slide_reference(path, "reinhard", "a")["slide_means"]
    np.testing.assert_array_equal(means, [0, np.nan, 3])
