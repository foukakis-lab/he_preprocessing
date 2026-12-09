"""Reference cases for he_preprocessing.io and he_preprocessing.constants."""

import importlib

import numpy as np
from PIL import Image
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import io

_I = "he_preprocessing.utils.image."


def _constants_values(images, name):
    c = importlib.import_module("he_preprocessing.constants")
    return {k: getattr(c, k) for k in dir(c) if k.isupper()}


def _open_image(images, name):
    with inputs.tempdir() as d:
        path = inputs.write_png(d, images[name])
        im = io.open_image(path)
        im.load()
        return im


def _open_image_np(images, name):
    with inputs.tempdir() as d:
        return io.open_image_np(inputs.write_png(d, images[name]))


def _open_image_missing(images, name):
    return io.open_image("no_such_image.png")


def _pil_to_np(images, name):
    return io.pil_to_np(Image.fromarray(images[name]))


def _np_to_pil_bool(images, name):
    return io.np_to_pil(inputs.gray_mask(images[name]))


def _np_to_pil_float(images, name):
    return io.np_to_pil(images[name].astype(np.float64) / 255.0)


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
    RefCase("open_image", "default", inputs.HEAVY, _open_image),
    RefCase("open_image_missing", "default", None, _open_image_missing),
    RefCase("open_image_np", "default", inputs.HEAVY, _open_image_np),
    RefCase("pil_to_np", "default", inputs.HEAVY, _pil_to_np),
    RefCase(
        _I + "np_to_pil",
        "default",
        inputs.HEAVY,
        lambda images, name: io.np_to_pil(images[name]),
    ),
    RefCase("np_to_pil_bool", "bool", inputs.ALL, _np_to_pil_bool),
    RefCase("np_to_pil_float", "float64", inputs.HEAVY, _np_to_pil_float),
    RefCase("read_image", "default", inputs.HEAVY, _read_image),
]
