"""Reference cases for he_preprocessing.tissue."""

import numpy as np
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import tissue

_I = "he_preprocessing.utils.image."
_F = "he_preprocessing.filter.filter."
_EXCLUDED = inputs.TINY_EXCLUDED


def _keep_tile(variant, tile_size, threshold, pad=None):
    kwargs = {"tile_size": tile_size, "tissue_threshold": threshold}
    if pad is not None:
        kwargs["pad"] = pad
    return RefCase(
        _I + "keep_tile",
        variant,
        inputs.ALL,
        lambda images, name: tissue.keep_tile(images[name], **kwargs),
    )


def _keep_tile_roi(images, name):
    img = images[name]
    roi = np.zeros(img.shape[:2], np.uint8)
    roi[:, : img.shape[1] // 2] = 255  # left half inside the ROI
    return tissue.keep_tile(img, 256, 0.5, roi_mask=roi)


def _filter_keep_tile(variant, tile_size, threshold, pad=None):
    kwargs = {"tile_size": tile_size, "tissue_threshold": threshold}
    if pad is not None:
        kwargs["pad"] = pad
    return RefCase(
        _F + "keep_tile",
        variant,
        inputs.ALL,
        lambda images, name: tissue.keep_tile(images[name], **kwargs),
    )


def _filter_bw_histogram(max_value):
    return RefCase(
        _F + "bw_histogram",
        f"max_{max_value}",
        inputs.ALL,
        lambda images, name: tissue.bw_histogram(images[name], max_value=max_value),
    )


def _is_blurry(norm, masked, verbose):
    return RefCase(
        _I + "is_blurry",
        f"thr100_norm{norm:d}_masked{masked:d}_verbose{verbose:d}",
        inputs.ALL,
        lambda images, name: tissue.is_blurry(
            images[name], threshold=100, normalize=norm, masked=masked, verbose=verbose
        ),
        no_reference=_EXCLUDED if (norm or masked) else {},
    )


def _bw_histogram(max_value):
    return RefCase(
        _I + "bw_histogram",
        f"max_{max_value}",
        inputs.ALL,
        lambda images, name: tissue.bw_histogram(images[name], max_value=max_value),
    )


SYNTHETIC = [
    RefCase(
        _I + "rgb2gray_1",
        "default",
        inputs.ALL,
        lambda images, name: tissue.rgb2gray_1(images[name]),
    ),
    RefCase(
        _I + "rgb2gray_2",
        "default",
        inputs.ALL,
        lambda images, name: tissue.rgb2gray_2(images[name]),
        no_reference=_EXCLUDED,
    ),
    RefCase(
        _I + "tissue_percent_1",
        "default",
        inputs.ALL,
        lambda images, name: tissue.tissue_percent_1(images[name]),
    ),
    RefCase(
        _I + "tissue_percent_2",
        "default",
        inputs.ALL,
        lambda images, name: tissue.tissue_percent_2(images[name]),
        no_reference=_EXCLUDED,
    ),
    RefCase(
        _I + "get_tissue_mask",
        "od",
        inputs.ALL,
        lambda images, name: tissue.get_tissue_mask(images[name], method="od"),
        no_reference=_EXCLUDED,
    ),
    RefCase(
        _I + "get_tissue_mask",
        "morph",
        inputs.ALL,
        lambda images, name: tissue.get_tissue_mask(images[name], method="morph"),
    ),
    RefCase(
        _I + "get_tissue_mask",
        "bad_method",
        ("he_01",),
        lambda images, name: tissue.get_tissue_mask(images[name], method="otsu"),
        no_reference={
            "he_01": "old code raises ValueError (intended); "
            "unit test in tests/test_tissue.py"
        },
    ),
    RefCase(
        _I + "normalize_per_tissue_area",
        "v1000",
        inputs.ALL,
        lambda images, name: tissue.normalize_per_tissue_area(
            images[name], value=1000.0
        ),
        no_reference=_EXCLUDED,
    ),
    *[
        _is_blurry(norm, masked, verbose)
        for norm in (True, False)
        for masked in (False, True)
        for verbose in (0, 1)
    ],
    _keep_tile("ts256_thr0.5", 256, 0.5),
    _keep_tile("ts256_thr0.9", 256, 0.9),
    _keep_tile("ts256_thr0.1", 256, 0.1),
    _keep_tile("ts300_thr0.5_pad", 300, 0.5, pad=True),
    _keep_tile("ts300_thr0.5_nopad", 300, 0.5),
    RefCase(
        "ut_keep_tile_roi", "ts256_thr0.5_roi_left_half", inputs.ALL, _keep_tile_roi
    ),
    _bw_histogram("auto"),
    _bw_histogram(255),
    _bw_histogram(1),
    RefCase(
        "ut_bw_histogram_gray",
        "gray_float",
        inputs.ALL,
        lambda images, name: tissue.bw_histogram(images[name].mean(axis=2) / 255.0),
    ),
    _filter_keep_tile("ts256_thr0.5", 256, 0.5),
    _filter_keep_tile("ts256_thr0.9", 256, 0.9),
    _filter_keep_tile("ts256_thr0.1", 256, 0.1),
    _filter_keep_tile("ts300_thr0.5_pad", 300, 0.5, pad=True),
    _filter_keep_tile("ts300_thr0.5_nopad", 300, 0.5),
    RefCase("keep_tile_roi", "ts256_thr0.5_roi_left_half", inputs.ALL, _keep_tile_roi),
    _filter_bw_histogram("auto"),
    _filter_bw_histogram(255),
    _filter_bw_histogram(1),
    RefCase(
        _F + "tissue_percent_otsu",
        "default",
        inputs.ALL,
        lambda images, name: tissue.tissue_percent_otsu(images[name]),
    ),
    RefCase(
        _F + "tissue_percent_otsu",
        "t200",
        inputs.ALL,
        lambda images, name: tissue.tissue_percent_otsu(images[name], threshold=200),
    ),
    RefCase(
        _F + "background_percent_otsu",
        "default",
        inputs.ALL,
        lambda images, name: tissue.background_percent_otsu(images[name]),
    ),
    RefCase(
        _F + "background_percent_otsu",
        "t200",
        inputs.ALL,
        lambda images, name: tissue.background_percent_otsu(
            images[name], threshold=200
        ),
    ),
    RefCase(
        _F + "otsu_threshold",
        "default",
        inputs.ALL,
        lambda images, name: tissue.otsu_threshold(images[name]),
    ),
]
