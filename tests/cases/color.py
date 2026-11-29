"""Reference cases for he_preprocessing.color."""

from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import color

_I = "he_preprocessing.utils.image."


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


SYNTHETIC = [
    RefCase(_I + "rgb2hed", "default", inputs.HEAVY, lambda i, n: color.rgb2hed(i[n])),
    RefCase("hed2rgb", "default", inputs.HEAVY, _hed2rgb),
    RefCase(
        _I + "rgb2hsd",
        "uint8_hwc",
        inputs.HEAVY,
        lambda i, n: color.rgb2hsd(i[n]),
        no_reference={
            n: "AxisError: expects NHWC floats, axis 3 is out of bounds "
            "(unit-tested; fixed in S12)"
            for n in inputs.HEAVY
        },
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
]
