"""Synthetic reference cases for the image filter recipes."""

from pathlib import Path

import numpy as np
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing.normalization import create_normalizer
from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.pipeline.filters import (
    apply_filters_to_image,
    apply_image_filters,
    apply_image_original_filters,
)

_F = "he_preprocessing.filter.filter."
_FILTERS = _F + "apply_image_filters"
_FILTER_WRAPPER = _F + "apply_filters_to_image"


def _config(**changes):
    return {
        "green": True,
        "grays": False,
        "redPen": True,
        "greenPen": True,
        "bluePen": True,
        "remove_microtome_artifacts": True,
        "stain_norm": False,
        "stain_norm_mask": False,
        "stain_norm_luminosity": True,
        "stain_norm_method": "macenko",
        "stain_norm_reference": {"dataset_level": None, "slide_level": None},
        "remove_small_objects": True,
        "apply_mask": True,
        "mask_background": 255,
        "constant_pad_value": 230,
        "tileSize": None,
        **changes,
    }


def _both(func, **kwargs):
    """Run with a dict and with a FilterConfig; both must give the same pixels."""
    config = _config(**kwargs.pop("changes", {}))
    result = func(filters2apply=config, **kwargs)
    from_config = func(filters2apply=FilterConfig.from_dict(config), **kwargs)
    np.testing.assert_array_equal(result, from_config)
    return result


def _apply(images, name, **changes):
    return _both(lambda **kw: apply_image_filters(images[name], **kw), changes=changes)


def _apply_wrapper(images, name):
    return _both(lambda **kw: apply_filters_to_image(images[name], **kw))


def _apply_wrapper_with_roi(images, name):
    img = images[name]
    with inputs.tempdir() as directory:
        roi = inputs.write_png(directory, inputs.roi_left_half(img), "roi.png")
        return _both(lambda **kw: apply_filters_to_image(img, roi_f=roi, **kw))


def _wrapper_pixels(expected):
    """Project legacy records onto the pixel output retained in S45."""
    if isinstance(expected, tuple):
        return expected[0]
    if isinstance(expected, dict):
        return expected["result"]
    return expected


def _stain(images, name, *, mask=False, as_npz=False):
    normalizer = create_normalizer("macenko").fit(images[inputs.FIT_IMAGE])
    with inputs.tempdir() as directory:
        if as_npz:
            path = Path(directory) / "normalizer.npz"
            normalizer.save(path)
        return _apply(
            images,
            name,
            stain_norm=True,
            stain_norm_mask=mask,
            stain_normalizer=str(path) if as_npz else normalizer,
        )


def _without_masks(images, name, *, remove_small_objects):
    return _apply(
        images,
        name,
        green=False,
        redPen=False,
        greenPen=False,
        bluePen=False,
        remove_microtome_artifacts=False,
        remove_small_objects=remove_small_objects,
    )


SYNTHETIC = [
    RefCase(
        _FILTER_WRAPPER,
        "masks_nosave",
        inputs.HEAVY,
        _apply_wrapper,
        project_expected=_wrapper_pixels,
    ),
    RefCase(
        _FILTER_WRAPPER,
        "masks_nosave_named",
        inputs.HE,
        _apply_wrapper,
        project_expected=_wrapper_pixels,
    ),
    RefCase(
        "apply_filters_to_image_files",
        "roi_nosave",
        inputs.HE,
        _apply_wrapper_with_roi,
        project_expected=_wrapper_pixels,
    ),
    RefCase(
        "apply_filters_to_image_files",
        "save",
        inputs.HE,
        _apply_wrapper,
        project_expected=_wrapper_pixels,
    ),
    RefCase(_FILTERS, "masks", inputs.HEAVY, _apply),
    RefCase(
        _FILTERS,
        "masks_bg_none",
        inputs.HEAVY,
        lambda i, n: _apply(i, n, mask_background=None),
    ),
    RefCase(
        _FILTERS,
        "no_masks_binarize",
        inputs.HEAVY,
        lambda i, n: _without_masks(i, n, remove_small_objects=True),
    ),
    RefCase(
        _FILTERS,
        "nothing",
        inputs.HEAVY,
        lambda i, n: _without_masks(i, n, remove_small_objects=False),
    ),
    RefCase(
        _FILTERS,
        "pens_only_keep_small",
        inputs.HEAVY,
        lambda i, n: _apply(
            i,
            n,
            green=False,
            remove_microtome_artifacts=False,
            remove_small_objects=False,
        ),
    ),
    RefCase(
        _FILTERS,
        "stain_norm_unfitted",
        inputs.HEAVY,
        lambda i, n: _apply(i, n, stain_norm=True),
        no_reference=dict.fromkeys(
            inputs.HEAVY, "S51 requires a fitted or precomputed stain reference"
        ),
    ),
    RefCase(
        _FILTERS,
        "with_grays",
        inputs.HEAVY,
        lambda i, n: _apply(i, n, grays=True),
    ),
    RefCase(
        _FILTERS,
        "pad300",
        inputs.HEAVY,
        lambda i, n: _apply(i, n, tileSize=300),
    ),
    RefCase(
        _F + "apply_image_original_filters",
        "default",
        inputs.HEAVY,
        lambda i, n: apply_image_original_filters(i[n]),
    ),
    RefCase(
        "apply_image_filters_stain",
        "macenko",
        inputs.HEAVY,
        _stain,
    ),
    RefCase(
        "apply_image_filters_stain",
        "macenko_mask",
        inputs.HEAVY,
        lambda i, n: _stain(i, n, mask=True),
        no_reference={
            "tiny_16": "Legacy tissue-mask native crash (guarded by S15)",
        },
    ),
    RefCase(
        "apply_image_filters_stain",
        "macenko_pickle",
        inputs.HEAVY,
        lambda i, n: _stain(i, n, as_npz=True),
    ),
    RefCase(
        "apply_image_filters_roi",
        "masks_roi_left_half",
        inputs.HEAVY,
        lambda i, n: _both(
            lambda **kw: apply_image_filters(
                i[n], roi_mask=inputs.roi_left_half(i[n]), **kw
            )
        ),
    ),
]


NOT_COMPARED = {
    "apply_filters_to_image_list": "infrastructure: replaced by filter_images",
    "apply_function_to_image_list": (
        "infrastructure: replaced by run_batch; cell-mask dispatch dropped in S27"
    ),
    "singleprocess_apply_function": (
        "infrastructure: batch execution redesigned; cell-mask dispatch dropped in S27"
    ),
}
