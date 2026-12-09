"""Every new module imports, and none of them imports an old module."""

import ast
import importlib
import importlib.util
import pkgutil
from pathlib import Path

import pytest

import he_preprocessing

PACKAGE = "he_preprocessing"
OLD_PREFIXES = (
    f"{PACKAGE}.utils",
    f"{PACKAGE}.filter",
    f"{PACKAGE}.normalization.stainNorm_",
    f"{PACKAGE}.normalization.stain_utils",
    f"{PACKAGE}.quality_control",
)
# Shared by old and new code; not new modules.
SHARED = (f"{PACKAGE}.normalization",)


def is_old_path(name: str) -> bool:
    """True if a dotted module name is an old module path."""
    return name.startswith(OLD_PREFIXES)


def old_imports(source: str, module: str, is_package: bool = False) -> list[str]:
    """Return the old-path modules imported by `source` (absolute or relative)."""
    pkg = module.split(".") if is_package else module.split(".")[:-1]
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                keep = pkg[: len(pkg) - (node.level - 1)]
                base = ".".join(keep + ([node.module] if node.module else []))
            targets = [base] + [f"{base}.{a.name}" for a in node.names]
        else:
            continue
        found += [t for t in targets if is_old_path(t)]
    return found


def new_modules() -> list[tuple[str, Path, bool]]:
    out = []
    for info in pkgutil.walk_packages(he_preprocessing.__path__, PACKAGE + "."):
        name = info.name
        if is_old_path(name) or name in SHARED:
            continue
        spec = importlib.util.find_spec(name)
        out.append((name, Path(spec.origin), info.ispkg))
    return out


def test_import_package():
    assert he_preprocessing is not None


@pytest.mark.parametrize(
    "name", [f"{PACKAGE}.filter", f"{PACKAGE}.utils", f"{PACKAGE}.utils.image"]
)
def test_removed_legacy_module_has_no_import_spec(name: str) -> None:
    parent = name.rsplit(".", 1)[0]
    assert (
        importlib.util.find_spec(parent) is None
        or importlib.util.find_spec(name) is None
    )


@pytest.mark.parametrize("name", [m[0] for m in new_modules()])
def test_new_module_imports(name):
    importlib.import_module(name)


@pytest.mark.parametrize("name,path,is_pkg", new_modules())
def test_new_module_has_no_old_imports(name, path, is_pkg):
    assert old_imports(path.read_text(), name, is_pkg) == []


def test_guard_catches_old_imports():
    mod = f"{PACKAGE}.color"
    bad = [
        "import he_preprocessing.utils.image",
        "from he_preprocessing.filter import filter",
        "from he_preprocessing.normalization import stain_utils",
        "from he_preprocessing.normalization.stainNorm_Macenko import X",
        "from .quality_control import pens",
        "from .utils.image import f",
    ]
    for src in bad:
        assert old_imports(src, mod), src


def test_guard_accepts_clean_source():
    mod = f"{PACKAGE}.color"
    clean = (
        "import numpy as np\n"
        "from he_preprocessing import constants\n"
        "from .masks import m\n"
    )
    assert old_imports(clean, mod) == []


def test_legacy_stain_utils_has_no_plotting() -> None:
    spec = importlib.util.find_spec(f"{PACKAGE}.normalization.stain_utils")
    module = ast.parse(Path(spec.origin).read_text())
    dropped = {"show_colors", "show", "patch_grid"}
    assert dropped.isdisjoint(
        node.name for node in module.body if isinstance(node, ast.FunctionDef)
    )

    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "matplotlib" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "matplotlib"
