import tomllib
from pathlib import Path


def test_pytest_has_no_global_warning_filters():
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with open(path, "rb") as f:
        options = tomllib.load(f)["tool"]["pytest"]["ini_options"]
    assert not options.get("filterwarnings")
