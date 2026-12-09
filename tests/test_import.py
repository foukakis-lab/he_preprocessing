"""Import every package module and guard the retired import paths."""

import importlib
import importlib.util
import pkgutil

import pytest

import he_preprocessing

PACKAGE = he_preprocessing.__name__


@pytest.mark.parametrize(
    "name",
    [
        info.name
        for info in pkgutil.walk_packages(he_preprocessing.__path__, f"{PACKAGE}.")
    ],
)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


@pytest.mark.parametrize(
    "name",
    [
        "filter",
        "utils",
        "quality_control",
        "normalization.stain_utils",
        "normalization.stainNorm_Macenko",
        "normalization.stainNorm_Reinhard",
        "normalization.stainNorm_Vahadane",
    ],
)
def test_removed_legacy_module_has_no_import_spec(name: str) -> None:
    assert importlib.util.find_spec(f"{PACKAGE}.{name}") is None
