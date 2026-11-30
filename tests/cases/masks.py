"""Reference cases for he_preprocessing.masks."""

import numpy as np
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import masks

_I = "he_preprocessing.utils.image."
_F = "he_preprocessing.filter.filter."

_MASK3_ERR = {
    n: "ValueError: boolean index assignment cannot assign 3 input values "
    "(fixed in S14); unit-tested"
    for n in inputs.HEAVY
}


def _mask_rgb(images, name, background=None, mask3=False):
    img = images[name]
    mask = inputs.gray_mask(img)
    if mask3:
        mask = np.dstack([mask] * 3)
    return masks.mask_rgb(img, mask, background=background)


def _mask_gray(images, name):
    img = images[name]
    return masks.mask_gray(img.mean(axis=2).astype(np.uint8), inputs.gray_mask(img))


SYNTHETIC = [
    RefCase("mask_rgb_default", "default", inputs.HEAVY, _mask_rgb),
    RefCase(
        "mask_rgb_bg255",
        "bg255",
        inputs.HEAVY,
        lambda images, name: _mask_rgb(images, name, background=255),
    ),
    RefCase(
        "mask_rgb_bg_list",
        "bg_list",
        inputs.HEAVY,
        lambda images, name: _mask_rgb(images, name, background=[255, 0, 0]),
    ),
    RefCase(
        "mask_rgb_mask3",
        "mask3",
        inputs.HEAVY,
        lambda images, name: _mask_rgb(images, name, mask3=True),
    ),
    RefCase(
        "mask_rgb_mask3_bg255",
        "mask3_bg255",
        inputs.HEAVY,
        lambda images, name: _mask_rgb(images, name, background=255, mask3=True),
        no_reference=_MASK3_ERR,
    ),
    RefCase(
        "mask_rgb_mask3_bg_list",
        "mask3_bg_list",
        inputs.HEAVY,
        lambda images, name: _mask_rgb(
            images, name, background=[255, 0, 0], mask3=True
        ),
        no_reference=_MASK3_ERR,
    ),
    RefCase("mask_gray", "default", inputs.HEAVY, _mask_gray),
    RefCase(
        _I + "uint8_to_bool",
        "default",
        inputs.ALL,
        lambda images, name: masks.uint8_to_bool(images[name]),
    ),
    RefCase(
        _F + "mask_percent",
        "default",
        inputs.ALL,
        lambda images, name: masks.mask_percent(images[name]),
    ),
    RefCase(
        "mask_percent_mask",
        "bool_mask",
        inputs.ALL,
        lambda images, name: masks.mask_percent(inputs.gray_mask(images[name])),
    ),
]
