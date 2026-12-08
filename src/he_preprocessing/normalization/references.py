"""Load dataset target and slide source statistics from stain reference CSVs."""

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
        frame = frame.loc[frame["slide"].astype(str) == str(slide)]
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
    """Return constructor keywords from the first row of a dataset reference."""
    return _load(csv, method, "dataset")


def load_slide_reference(
    csv: str | PathLike[str], method: str, slide: object = None
) -> dict[str, np.ndarray]:
    """Return transform keywords from the requested slide, or the first row."""
    return _load(csv, method, "slide", slide)
