import tomllib
from pathlib import Path

ALLOWED = {
    "ignore:`binary_closing` is deprecated:FutureWarning",
    "ignore:`binary_dilation` is deprecated:FutureWarning",
}


def test_filterwarnings_only_allowed_skimage_entries():
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with open(path, "rb") as f:
        entries = tomllib.load(f)["tool"]["pytest"]["ini_options"]["filterwarnings"]
    assert set(entries) <= ALLOWED
