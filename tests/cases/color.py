"""Reference cases for he_preprocessing.color."""

import warnings

from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import color

_I = "he_preprocessing.utils.image."
_F = "he_preprocessing.filter.filter."


def _hed2rgb(images, name):
    return color.hed2rgb(color.rgb2hed(images[name]))


def _rgb2hsd_batch(images, name):
    return color.rgb2hsd(images[name][None].astype("float64") / 255.0)


def _hsd2rgb(images, name):
    hsd = color.rgb2hsd(images[name][None].astype("float64") / 255.0)
    return color.hsd2rgb(hsd[0])


def _hsv2rgb(images, name):
    return color.hsv2rgb(color.rgb2hsv(images[name]))


def _od2rgb(images, name):
    return color.od2rgb(color.rgb2od(images[name]))


def _hist_equ(**kwargs):
    # skimage warns that an RGB image is histogrammed as one flattened channel;
    # that is the behaviour being reproduced.
    def call(images, name):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "This might be a color image")
            return color.filter_histogram_equalization(images[name], **kwargs)

    return call


SYNTHETIC = [
    RefCase(_I + "rgb2hed", "default", inputs.HEAVY, lambda i, n: color.rgb2hed(i[n])),
    RefCase("hed2rgb", "default", inputs.HEAVY, _hed2rgb),
    RefCase(
        _I + "rgb2hsd",
        "uint8_hwc",
        inputs.HEAVY,
        lambda i, n: color.rgb2hsd(i[n]),
    ),
    RefCase("rgb2hsd_batch", "float_nhwc", inputs.HEAVY, _rgb2hsd_batch),
    RefCase("hsd2rgb", "default", inputs.HEAVY, _hsd2rgb),
    RefCase(_I + "rgb2hsv", "default", inputs.HEAVY, lambda i, n: color.rgb2hsv(i[n])),
    RefCase("hsv2rgb", "default", inputs.HEAVY, _hsv2rgb),
    RefCase(
        _I + "rgb2gray", "default", inputs.HEAVY, lambda i, n: color.rgb2gray(i[n])
    ),
    RefCase(_I + "rgb2od", "default", inputs.HEAVY, lambda i, n: color.rgb2od(i[n])),
    RefCase("od2rgb", "default", inputs.HEAVY, _od2rgb),
    RefCase(_I + "invert", "default", inputs.HEAVY, lambda i, n: color.invert(i[n])),
    RefCase(
        "invert_float",
        "float",
        inputs.HEAVY,
        lambda i, n: color.invert(i[n] / 255.0),
    ),
    RefCase(
        _I + "contrast_stretch",
        "default",
        inputs.HEAVY,
        lambda i, n: color.contrast_stretch(i[n]),
    ),
    RefCase(
        _I + "contrast_stretch",
        "low10_high200",
        inputs.HEAVY,
        lambda i, n: color.contrast_stretch(i[n], low=10, high=200),
    ),
    RefCase(
        _F + "filter_rgb_to_grayscale",
        "uint8",
        inputs.HEAVY,
        lambda i, n: color.filter_rgb_to_grayscale(i[n], output_type="uint8"),
    ),
    RefCase(
        _F + "filter_rgb_to_grayscale",
        "float",
        inputs.HEAVY,
        lambda i, n: color.filter_rgb_to_grayscale(i[n], output_type="float"),
    ),
    RefCase(
        _F + "filter_invert",
        "uint8",
        inputs.HEAVY,
        lambda i, n: color.filter_invert(i[n], output_type="uint8"),
    ),
    RefCase(
        _F + "filter_invert",
        "float",
        inputs.HEAVY,
        lambda i, n: color.filter_invert(i[n], output_type="float"),
    ),
    RefCase(
        _F + "filter_contrast_stretch",
        "default",
        inputs.HEAVY,
        lambda i, n: color.filter_contrast_stretch(i[n]),
    ),
    RefCase(
        _F + "filter_histogram_equalization",
        "uint8",
        inputs.HEAVY,
        _hist_equ(output_type="uint8"),
    ),
    RefCase(
        _F + "filter_histogram_equalization",
        "float",
        inputs.HEAVY,
        _hist_equ(output_type="float"),
    ),
    RefCase(
        _F + "filter_histogram_equalization",
        "nbins64_uint8",
        inputs.HEAVY,
        _hist_equ(nbins=64),
    ),
    RefCase(
        _F + "filter_adaptive_equalization",
        "uint8",
        inputs.HEAVY,
        lambda i, n: color.filter_adaptive_equalization(i[n], output_type="uint8"),
    ),
    RefCase(
        _F + "filter_adaptive_equalization",
        "float",
        inputs.HEAVY,
        lambda i, n: color.filter_adaptive_equalization(i[n], output_type="float"),
    ),
    RefCase(
        _F + "filter_local_equalization",
        "default",
        inputs.HEAVY,
        lambda i, n: color.filter_local_equalization(i[n]),
    ),
]
