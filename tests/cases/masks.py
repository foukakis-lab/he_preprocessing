"""Reference cases for he_preprocessing.masks."""

import numpy as np
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import masks

_I = "he_preprocessing.utils.image."
_F = "he_preprocessing.filter.filter."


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
    ),
    RefCase(
        "mask_rgb_mask3_bg_list",
        "mask3_bg_list",
        inputs.HEAVY,
        lambda images, name: _mask_rgb(
            images, name, background=[255, 0, 0], mask3=True
        ),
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
    # colour mask filters (S22)
    *[
        RefCase(
            _F + "filter_green_channel",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_green_channel(
                images[name], output_type=ot
            ),
        )
        for ot in ("bool", "float", "uint8")
    ],
    RefCase(
        _F + "filter_green_channel",
        "avoid_overmask0_bool",
        inputs.ALL,
        lambda images, name: masks.filter_green_channel(
            images[name], avoid_overmask=False
        ),
    ),
    RefCase(
        _F + "filter_green_channel",
        "g150_bool",
        inputs.ALL,
        lambda images, name: masks.filter_green_channel(images[name], green_thresh=150),
    ),
    *[
        RefCase(
            _F + "filter_red",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_red(
                images[name],
                red_lower_thresh=150,
                green_upper_thresh=80,
                blue_upper_thresh=90,
                output_type=ot,
            ),
        )
        for ot in ("bool", "float", "uint8")
    ],
    *[
        RefCase(
            _F + "filter_green",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_green(
                images[name],
                red_upper_thresh=150,
                green_lower_thresh=160,
                blue_lower_thresh=140,
                output_type=ot,
            ),
        )
        for ot in ("bool", "float", "uint8")
    ],
    *[
        RefCase(
            _F + "filter_blue",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_blue(
                images[name],
                red_upper_thresh=60,
                green_upper_thresh=120,
                blue_lower_thresh=190,
                output_type=ot,
            ),
        )
        for ot in ("bool", "float", "uint8")
    ],
    RefCase(
        _F + "filter_grays",
        "default",
        inputs.HEAVY,
        lambda images, name: masks.filter_grays(images[name]),
    ),
    # pen mask filters (S23)
    *[
        RefCase(
            _F + fn,
            ot,
            inputs.ALL,
            lambda images, name, ot=ot, fn=fn: getattr(masks, fn)(
                images[name], output_type=ot
            ),
        )
        for fn in ("filter_red_pen", "filter_green_pen", "filter_blue_pen")
        for ot in ("bool", "float", "uint8")
    ],
]
