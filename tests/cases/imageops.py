"""Reference cases for he_preprocessing.imageops."""

import numpy as np
from PIL import Image
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing import imageops

_I = "he_preprocessing.utils.image."
_F = "he_preprocessing.filter.filter."


def _resize_pil(images, name):
    return imageops.resize_pil(Image.fromarray(images[name]), (100, 50))


def _replace_pixels_2ch(images, name):
    img = np.ascontiguousarray(images[name][:, :, :2])
    img[:4, :4] = [7, 9]
    return imageops.replace_pixels(img, [7, 9], [1, 2])


def _pad_image_channels(images, name, kind):
    img = images[name].mean(axis=2).astype(np.uint8)
    if kind == "gray1":
        img = img[:, :, None]
    return imageops.pad_image(img, 300)


def _tile_image_mask(images, name):
    img = images[name]
    return imageops.tile_image(
        img, mask=inputs.gray_mask(img), tile_size=128, offset=128
    )


def _create_mosaic(images, name, ncols):
    img = images[name][:128, :128]
    stack = np.stack([np.rot90(img, k) for k in range(4)])
    return imageops.create_mosaic(stack, ncols=ncols)


def _is_image_misc(images, name):
    probes = {
        "list": [1, 2, 3],
        "gray2d": np.zeros((4, 4), np.uint8),
        "float3d": np.zeros((4, 4, 3)),
        "uint8_3d": np.zeros((4, 4, 3), np.uint8),
    }
    return {
        k: (imageops.is_image(v), imageops.is_uint8_image(v)) for k, v in probes.items()
    }


def _build_stack(images, name, gray=False):
    tiles = [images[n][:16, :16] for n in ("he_01", "he_02", "tiny_16")]
    if gray:
        tiles = [t.mean(axis=2) for t in tiles]
    return imageops.build_stack(tuple(tiles))


_ALL_HEAVY_ERR = {
    n: "AssertionError: 4 images are not divisible into 3 columns "
    "(becomes ValueError in S54); unit-tested"
    for n in inputs.HEAVY
}

SYNTHETIC = [
    RefCase(
        _I + "resize_img",
        "128x128",
        inputs.HEAVY,
        lambda images, name: imageops.resize_img(images[name], (128, 128)),
    ),
    RefCase(
        _I + "resize_img",
        "100x50",
        inputs.ALL,
        lambda images, name: imageops.resize_img(images[name], (100, 50)),
    ),
    RefCase(
        _I + "resize_np",
        "128x128",
        inputs.HEAVY,
        lambda images, name: imageops.resize_np(images[name], (128, 128)),
    ),
    RefCase(
        _I + "resize_np",
        "100x50",
        inputs.ALL,
        lambda images, name: imageops.resize_np(images[name], (100, 50)),
    ),
    RefCase("resize_pil", "100x50", inputs.ALL, _resize_pil),
    RefCase(
        _I + "resize_max_size",
        "max100",
        inputs.ALL,
        lambda images, name: imageops.resize_max_size(images[name], 100),
    ),
    RefCase(
        _I + "resize_max_size",
        "max512",
        inputs.HEAVY,
        lambda images, name: imageops.resize_max_size(images[name], 512),
    ),
    RefCase(
        _I + "pad_image",
        "s300",
        inputs.HEAVY,
        lambda images, name: imageops.pad_image(images[name], 300),
    ),
    RefCase(
        _I + "pad_image",
        "s300_v255",
        inputs.HEAVY,
        lambda images, name: imageops.pad_image(images[name], 300, 255),
    ),
    RefCase(
        _I + "pad_image",
        "s256",
        inputs.HEAVY,
        lambda images, name: imageops.pad_image(images[name], 256),
        no_reference={
            "nonsquare_200x300": "AssertionError: 300 > 256 "
            "(becomes ValueError in S54); unit-tested"
        },
    ),
    RefCase(
        "pad_image_gray",
        "gray2d",
        inputs.HEAVY,
        lambda images, name: _pad_image_channels(images, name, "gray"),
    ),
    RefCase(
        "pad_image_gray1",
        "gray_hw1",
        inputs.HEAVY,
        lambda images, name: _pad_image_channels(images, name, "gray1"),
    ),
    RefCase(
        _I + "replace_pixels",
        "white_to_black",
        inputs.HEAVY,
        lambda images, name: imageops.replace_pixels(
            images[name], [255, 255, 255], [0, 0, 0]
        ),
        writable_input=True,
    ),
    RefCase(
        _I + "replace_pixels",
        "black_to_230",
        inputs.HEAVY,
        lambda images, name: imageops.replace_pixels(
            images[name], [0, 0, 0], [230, 230, 230]
        ),
        writable_input=True,
    ),
    RefCase(
        "replace_pixels_2ch",
        "two_channel",
        inputs.HE,
        _replace_pixels_2ch,
        writable_input=True,
    ),
    RefCase(
        _I + "tile_image",
        "t128_o128",
        inputs.HEAVY,
        lambda images, name: imageops.tile_image(
            images[name], tile_size=128, offset=128
        ),
    ),
    RefCase(
        _I + "tile_image",
        "t100_o64",
        inputs.HEAVY,
        lambda images, name: imageops.tile_image(
            images[name], tile_size=100, offset=64
        ),
    ),
    RefCase("tile_image_mask", "t128_o128_mask", inputs.HEAVY, _tile_image_mask),
    RefCase(
        "create_mosaic",
        "n4_c2",
        inputs.HEAVY,
        lambda images, name: _create_mosaic(images, name, 2),
    ),
    RefCase(
        "create_mosaic",
        "n4_c3",
        inputs.HEAVY,
        lambda images, name: _create_mosaic(images, name, 3),
        no_reference=_ALL_HEAVY_ERR,
    ),
    RefCase(
        _I + "is_image",
        "default",
        inputs.ALL,
        lambda images, name: imageops.is_image(images[name]),
    ),
    RefCase(
        _I + "is_uint8_image",
        "default",
        inputs.ALL,
        lambda images, name: imageops.is_uint8_image(images[name]),
    ),
    RefCase("is_image_misc", "default", None, _is_image_misc),
    RefCase("build_stack", "rgb", None, _build_stack),
    RefCase(
        "build_stack",
        "gray",
        None,
        lambda images, name: _build_stack(images, name, True),
    ),
    RefCase(
        _F + "draw_tiles",
        "default",
        inputs.HEAVY,
        lambda images, name: imageops.draw_tiles(images[name]),
        writable_input=True,
    ),
    RefCase(
        _F + "draw_tiles",
        "t64_thr0.3_th1_green",
        inputs.HEAVY,
        lambda images, name: imageops.draw_tiles(
            images[name],
            tile_size=64,
            tissue_threshold=0.3,
            thickness=1,
            color=(0, 255, 0),
        ),
        writable_input=True,
    ),
]
