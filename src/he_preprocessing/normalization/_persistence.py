"""Versioned NumPy checkpoints for fitted stain normalisers."""

from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from .base import StainNormalizerBase
from .macenko import MacenkoNormalizer
from .reinhard import ReinhardNormalizer
from .vahadane import VahadaneNormalizer


def _npz_path(path: str | PathLike[str]) -> Path:
    checkpoint = Path(path)
    if checkpoint.suffix.lower() == ".pickle":
        raise ValueError(
            "Convert legacy checkpoints with docs/rewrite/reference/convert_pickles.py"
        )
    if checkpoint.suffix != ".npz":
        raise ValueError("Stain normaliser checkpoints require a .npz path")
    return checkpoint


_SHAPES = {
    "stain_matrix_target": (2, 3),
    "dataset_maxC_reference": (1, 2),
    "target_means": (3,),
    "target_stds": (3,),
}


def _reference_array(key: str, value: object) -> np.ndarray:
    array = np.asarray(value)
    shape_ok = (
        array.ndim == 2 and array.shape[0] > 0 and array.shape[1] == 2
        if key == "target_concentrations"
        else array.shape == _SHAPES[key]
    )
    if not shape_ok or array.dtype.kind not in "iuf":
        raise ValueError(f"Invalid numeric array for stain normaliser checkpoint {key}")
    return array


def save_normalizer(normalizer: StainNormalizerBase, path: str | PathLike[str]) -> None:
    checkpoint = _npz_path(path)
    state: dict[str, object]
    if isinstance(normalizer, MacenkoNormalizer):
        method = "macenko"
        state = {"stain_matrix_target": normalizer.stain_matrix_target}
        if normalizer.dataset_maxC_reference is not None:
            state["dataset_maxC_reference"] = np.atleast_2d(
                normalizer.dataset_maxC_reference
            )
        if normalizer.target_concentrations is not None:
            state["target_concentrations"] = normalizer.target_concentrations
        if len(state) == 1:
            raise RuntimeError("call fit() first")
    elif isinstance(normalizer, VahadaneNormalizer):
        method = "vahadane"
        state = {"stain_matrix_target": normalizer.stain_matrix_target}
    elif isinstance(normalizer, ReinhardNormalizer):
        method = "reinhard"
        state = {
            "target_means": normalizer.target_means,
            "target_stds": normalizer.target_stds,
        }
    else:
        raise ValueError("Unsupported stain normaliser type")
    if any(value is None for value in state.values()):
        raise RuntimeError("call fit() first")
    if method == "reinhard":
        for key, value in state.items():
            array = np.asarray(value)
            if array.shape in ((3, 1), (3, 1, 1)):
                state[key] = array.reshape(3)
    arrays: dict[str, Any] = {
        key: _reference_array(key, value) for key, value in state.items()
    }
    file = NamedTemporaryFile(dir=checkpoint.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            np.savez(
                file,
                format_version=1,
                method=method,
                luminosity=bool(normalizer.luminosity),
                **arrays,
            )
        temporary.replace(checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


def _restore(state: NpzFile) -> StainNormalizerBase:
    def reference(key: str) -> np.ndarray:
        return _reference_array(key, state[key])

    version, method, luminosity = (
        state[key] for key in ("format_version", "method", "luminosity")
    )
    if version.shape != () or version.dtype.kind not in "iu" or version.item() != 1:
        raise ValueError("Unsupported stain normaliser checkpoint version")
    if method.shape != () or method.dtype.kind != "U":
        raise ValueError("Invalid stain normaliser checkpoint method")
    if luminosity.shape != () or luminosity.dtype.kind != "b":
        raise ValueError("Invalid stain normaliser checkpoint luminosity")
    use_luminosity = bool(luminosity.item())

    if method.item() == "macenko":
        normalizer = MacenkoNormalizer(luminosity=use_luminosity)
        normalizer.stain_matrix_target = reference("stain_matrix_target")
        if "dataset_maxC_reference" in state:
            normalizer.dataset_maxC_reference = reference("dataset_maxC_reference")
        if "target_concentrations" in state:
            normalizer.target_concentrations = reference("target_concentrations")
        if (
            normalizer.dataset_maxC_reference is None
            and normalizer.target_concentrations is None
        ):
            raise ValueError(
                "Macenko checkpoint requires a target saturation reference"
            )
        return normalizer
    if method.item() == "vahadane":
        return VahadaneNormalizer(use_luminosity, reference("stain_matrix_target"))
    if method.item() == "reinhard":
        return ReinhardNormalizer(
            use_luminosity, reference("target_means"), reference("target_stds")
        )
    raise ValueError(f"Unknown stain normalisation method: {method.item()!r}")


def load_normalizer(path: str | PathLike[str]) -> StainNormalizerBase:
    """Load a fitted stain normaliser from a version-1 .npz checkpoint."""
    checkpoint = _npz_path(path)
    try:
        archive = np.load(checkpoint, allow_pickle=False)
        if not isinstance(archive, NpzFile):
            raise ValueError("Stain normaliser checkpoint must be an .npz archive")
        with archive:
            return _restore(archive)
    except (BadZipFile, EOFError, KeyError) as error:
        raise ValueError(f"Invalid stain normaliser checkpoint: {error}") from error
