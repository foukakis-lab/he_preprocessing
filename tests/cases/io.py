"""Reference cases for he_preprocessing.io and he_preprocessing.constants."""

import importlib

from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import io

_I = "he_preprocessing.utils.image."


def _constants_values(images, name):
    c = importlib.import_module("he_preprocessing.constants")
    return {k: getattr(c, k) for k in dir(c) if k.isupper()}


def _read_image(images, name):
    with inputs.tempdir() as d:
        return io.read_image(inputs.write_png(d, images[name]))


SYNTHETIC = [
    RefCase(
        "constants_values",
        "default",
        None,
        _constants_values,
        project_expected=lambda captured: {
            key: value for key, value in captured.items() if key != "bcolors"
        },
    ),
    RefCase("read_image", "default", inputs.HEAVY, _read_image),
]
