"""Read dataset and slide stain references from CSV files."""

from math import prod
from os import PathLike

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

_MATRIX_PREFIX = {"macenko": "he_matrix", "vahadane": "stain_matrix"}


def _load(
    csv: str | PathLike[str], method: str, level: str, slide: object = None
) -> dict[str, np.ndarray]:
    fields: dict[str, tuple[str, tuple[int, ...]]]
    if method == "reinhard":
        fields = {f"{level}_means": ("mean", (3,)), f"{level}_stds": ("std", (3,))}
    elif method in _MATRIX_PREFIX:
        fields = {f"{level}_stain_matrix_reference": (_MATRIX_PREFIX[method], (2, 3))}
        if method == "macenko" and level == "dataset":
            fields["dataset_maxC_reference"] = ("saturation_vector", (1, 2))
    else:
        raise ValueError(f"Unknown stain normalisation method: {method!r}")

    frame = pd.read_csv(csv)
    if slide is not None:
        wanted = str(slide)
        # The callable keeps the KeyError for a file without a slide column.
        ids = pd.read_csv(
            csv, usecols=lambda c: c == "slide", dtype=str, keep_default_na=False
        )
        match = (ids["slide"] == wanted).to_numpy()
        if not wanted or not match.any():
            match = (frame["slide"].astype(str) == wanted).to_numpy()
        frame = frame.loc[match]
        if frame.empty:
            raise ValueError(f"No stain reference for slide {slide!r} in {csv}")
    row = frame.iloc[0]
    return {
        key: row[[f"{prefix}_{i}" for i in range(prod(shape))]]
        .to_numpy(dtype=float)
        .reshape(shape)
        for key, (prefix, shape) in fields.items()
    }


def load_dataset_reference(
    csv: str | PathLike[str], method: str
) -> dict[str, np.ndarray]:
    """Read the reference of a dataset from the first row of a CSV file.

    Pass the result as keyword arguments (`**result`) to the constructor of the
    normalizer of `method`.

    The CSV columns are named with a prefix and an index from 0, in row-major
    order. For `"reinhard"`: `mean_0` to `mean_2` and `std_0` to `std_2`. For
    `"macenko"`: `he_matrix_0` to `he_matrix_5`, and `saturation_vector_0` and
    `saturation_vector_1`. For `"vahadane"`: `stain_matrix_0` to `stain_matrix_5`.
    An empty cell gives NaN and no error.

    Args:
      csv: Path of the CSV file.
      method: `"macenko"`, `"reinhard"` or `"vahadane"`.
    Returns:
      Dictionary of float arrays. For `"reinhard"`: `dataset_means` and
      `dataset_stds`, shape (3,). For the other two methods:
      `dataset_stain_matrix_reference`, shape (2, 3), and for `"macenko"` also
      `dataset_maxC_reference`, shape (1, 2).
    Raises:
      ValueError: When `method` is unknown, the file is empty, or a value is text
        that is not a number.
      KeyError: When a needed column is missing.
      IndexError: When the file has a header but no data row.
      FileNotFoundError: When the file does not exist.
    """
    return _load(csv, method, "dataset")


def load_slide_reference(
    csv: str | PathLike[str], method: str, slide: object = None
) -> dict[str, np.ndarray]:
    """Read the reference of one slide from a CSV file.

    Pass the result as keyword arguments (`**result`) to `transform` of the
    normalizer of `method`.

    The CSV columns are named with a prefix and an index from 0, in row-major
    order. For `"reinhard"`: `mean_0` to `mean_2` and `std_0` to `std_2`. For
    `"macenko"`: `he_matrix_0` to `he_matrix_5`. For `"vahadane"`:
    `stain_matrix_0` to `stain_matrix_5`. An empty cell gives NaN and no error.

    Args:
      csv: Path of the CSV file.
      method: `"macenko"`, `"reinhard"` or `"vahadane"`.
      slide: Value looked up in the `slide` column; the first matching row is
        used. The text of the ID is compared with the text in the file, so `"001"`
        finds `001` and not `1`. If there is no such row, it is compared with the
        values as pandas reads them, converted to text. In a column of whole numbers,
        `1` or `"1"` then finds `001`.
        If None, the first row is used and no `slide` column is needed.
    Returns:
      Dictionary of float arrays. For `"reinhard"`: `slide_means` and
      `slide_stds`, shape (3,). For the other two methods:
      `slide_stain_matrix_reference`, shape (2, 3).
    Raises:
      ValueError: When `method` is unknown, the file is empty, no row has the
        given `slide`, or a value is text that is not a number.
      KeyError: When a needed column is missing.
      IndexError: When `slide` is None and the file has a header but no data row.
      FileNotFoundError: When the file does not exist.
    """
    return _load(csv, method, "slide", slide)
