"""Reference cases for he_preprocessing.masks."""

import numpy as np
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import masks

_I = "he_preprocessing.utils.image."
_F = "he_preprocessing.filter.filter."
_OT = ("bool", "float", "uint8")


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
    # threshold, morphology and segmentation filters (S24)
    *[
        RefCase(
            "filter_threshold",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_threshold(
                inputs.gray_u8(images[name]), 100, output_type=ot
            ),
        )
        for ot in _OT
    ],
    *[
        RefCase(
            "filter_remove_small_objects",
            "min3000_" + ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_remove_small_objects(
                inputs.gray_mask(images[name]), output_type=ot
            ),
        )
        for ot in _OT
    ],
    RefCase(
        "filter_remove_small_objects",
        "min100_uint8",
        inputs.ALL,
        lambda images, name: masks.filter_remove_small_objects(
            inputs.gray_mask(images[name]), min_size=100
        ),
    ),
    RefCase(
        "filter_remove_small_objects",
        "min3000_no_overmask_uint8",
        inputs.ALL,
        lambda images, name: masks.filter_remove_small_objects(
            inputs.gray_mask(images[name]), avoid_overmask=False
        ),
    ),
    *[
        RefCase(
            "filter_remove_small_holes",
            "min3000_" + ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_remove_small_holes(
                inputs.gray_mask(images[name]), output_type=ot
            ),
        )
        for ot in _OT
    ],
    RefCase(
        "filter_remove_small_holes",
        "min50_uint8",
        inputs.ALL,
        lambda images, name: masks.filter_remove_small_holes(
            inputs.gray_mask(images[name]), min_size=50
        ),
    ),
    *[
        RefCase(
            "filter_hysteresis_threshold",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_hysteresis_threshold(
                inputs.gray_u8(images[name]), output_type=ot
            ),
        )
        for ot in _OT
    ],
    *[
        RefCase(
            "filter_otsu_threshold",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_otsu_threshold(
                inputs.gray_u8(images[name]), output_type=ot
            ),
        )
        for ot in _OT
    ],
    *[
        RefCase(
            _F + "filter_local_otsu_threshold",
            ot,
            inputs.HEAVY,
            lambda images, name, ot=ot: masks.filter_local_otsu_threshold(
                images[name], output_type=ot
            ),
        )
        for ot in _OT
    ],
    *[
        RefCase(
            _F + "filter_entropy",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_entropy(
                images[name], output_type=ot
            ),
        )
        for ot in _OT
    ],
    *[
        RefCase(
            _F + "filter_canny",
            ot,
            inputs.ALL,
            lambda images, name, ot=ot: masks.filter_canny(
                images[name], output_type=ot
            ),
        )
        for ot in _OT
    ],
    RefCase(
        _F + "filter_canny",
        "s2_lo10_hi30_uint8",
        inputs.ALL,
        lambda images, name: masks.filter_canny(
            images[name], sigma=2, low_threshold=10, high_threshold=30
        ),
    ),
    RefCase(
        _F + "filter_kmeans_segmentation",
        "default",
        inputs.ALL,
        lambda images, name: masks.filter_kmeans_segmentation(images[name]),
    ),
    RefCase(
        _F + "filter_kmeans_segmentation",
        "c20_n100",
        inputs.ALL,
        lambda images, name: masks.filter_kmeans_segmentation(
            images[name], compactness=20, n_segments=100
        ),
    ),
    RefCase(
        _F + "get_microtome_artifact",
        "default",
        inputs.ALL,
        lambda images, name: masks.get_microtome_artifact(images[name]),
    ),
]
