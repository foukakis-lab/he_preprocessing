"""Reference cases for stain normalization."""

import numpy as np
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing.normalization import utils

_U = "he_preprocessing.normalization.stain_utils."
_RUIFROK_HE = utils.normalize_rows(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]]))


def _standardize_brightness(images, name, **kwargs):
    # A black tile has a default lightness divisor of zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        return utils.standardize_brightness(images[name], **kwargs)


def _normalize_rows(_images, _name):
    # The zero row is captured as NaNs.
    with np.errstate(invalid="ignore"):
        return utils.normalize_rows(
            np.array([[3.0, 4.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        )


SYNTHETIC = [
    RefCase(
        "get_concentrations",
        "ruifrok",
        inputs.HEAVY,
        lambda i, n: utils.get_concentrations(i[n], _RUIFROK_HE),
    ),
    RefCase(
        "get_concentrations",
        "ruifrok_lamda0.1",
        inputs.HEAVY,
        lambda i, n: utils.get_concentrations(i[n], _RUIFROK_HE, lamda=0.1),
    ),
    RefCase(
        _U + "standardize_brightness", "default", inputs.HEAVY, _standardize_brightness
    ),
    RefCase(
        _U + "standardize_brightness",
        "p200",
        inputs.HEAVY,
        lambda i, n: _standardize_brightness(i, n, percentile=200),
    ),
    RefCase(
        _U + "remove_zeros",
        "default",
        inputs.HEAVY,
        lambda i, n: utils.remove_zeros(i[n]),
    ),
    RefCase(
        _U + "RGB_to_OD", "default", inputs.HEAVY, lambda i, n: utils.RGB_to_OD(i[n])
    ),
    RefCase(
        "OD_to_RGB",
        "default",
        inputs.HEAVY,
        lambda i, n: utils.OD_to_RGB(utils.RGB_to_OD(i[n])),
    ),
    RefCase(_U + "normalize_rows", "default", None, _normalize_rows),
    RefCase(
        _U + "notwhite_mask",
        "default",
        inputs.ALL,
        lambda i, n: utils.notwhite_mask(i[n]),
    ),
    RefCase(
        _U + "notwhite_mask",
        "thresh0.9",
        inputs.ALL,
        lambda i, n: utils.notwhite_mask(i[n], thresh=0.9),
    ),
    RefCase(_U + "sign", "x3", None, lambda _i, _n: utils.sign(3)),
    RefCase(_U + "sign", "x-2.5", None, lambda _i, _n: utils.sign(-2.5)),
    RefCase(_U + "sign", "x0", None, lambda _i, _n: utils.sign(0)),
]
