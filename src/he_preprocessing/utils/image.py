# ------------------------------------------------------------------------
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ------------------------------------------------------------------------
"""
Tile image utilities: array statistics (`np_info`), a single-image viewer
(`display_img`), and re-exports of functions that moved to other modules.
Originally adapted from
https://github.com/CODAIT/deep-histopath/blob/master/deephistopath/preprocessing.py
"""

from typing import List, Union
import numpy as np
import skimage.exposure as sk_exposure
import skimage.feature as sk_feature
import skimage.morphology as sk_morphology
import skimage.color as sk_color
from PIL import ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes

from he_preprocessing.color import (  # noqa: F401
    contrast_stretch,
    hed2rgb,
    hsd2rgb,
    hsv2rgb,
    invert,
    od2rgb,
    rgb2gray,
    rgb2hed,
    rgb2hsd,
    rgb2hsv,
    rgb2od,
    rgb_to_hues,
)
from he_preprocessing.imageops import (  # noqa: F401
    create_mosaic,
    is_image,
    is_uint8_image,
    pad_image,
    replace_pixels,
    resize_img,
    resize_max_size,
    resize_np,
    resize_pil,
    tile_image,
)
from he_preprocessing.io import (  # noqa: F401
    np_to_pil,
    open_image,
    open_image_np,
    pil_to_np,
    save_img,
    save_thumbnail,
)
from he_preprocessing.masks import (  # noqa: F401
    mask_gray,
    mask_rgb,
    uint8_to_bool,
)
from he_preprocessing.tissue import (  # noqa: F401
    bw_histogram,
    get_tissue_mask,
    is_blurry,
    keep_tile,
    normalize_per_tissue_area,
    rgb2gray_1,
    rgb2gray_2,
    tissue_percent_1,
    tissue_percent_2,
)


def np_info(np_arr, name=None, elapsed=None, additional_np_stats=False, debug=False):
    """
    Display information (shape, type, max, min, etc) about a NumPy array.

    Args:
        np_arr: The NumPy array.
        name: The (optional) name of the array.
        elapsed: The (optional) time elapsed to perform a filtering operation.
        additional_np_stats: Print additional np stats.
        debug: show np_stats
    """

    if debug:
        if name is None:
            name = "NumPy Array"
        if elapsed is None:
            elapsed = "---"

        try:
            if np_arr is None:
                print("%-20s | Time: %-14s" % (name, str(elapsed)))
            elif additional_np_stats is False:
                if type(np_arr) is not np.ndarray:
                    np_arr = np.asarray(np_arr)
                print(
                    "%-20s | Time: %-14s  Type: %-7s Shape: %s"
                    % (name, str(elapsed), np_arr.dtype, np_arr.shape)
                )
            else:
                if type(np_arr) is not np.ndarray:
                    np_arr = np.asarray(np_arr)
                max = np_arr.max()
                min = np_arr.min()
                mean = np_arr.mean()
                is_binary = "T" if (np.unique(np_arr).size == 2) else "F"
                print(
                    "%-20s | Time: %-14s Min: %6.2f  Max: %6.2f  Mean: %6.2f  Binary: %s  Type: %-7s Shape: %s"
                    % (
                        name,
                        str(elapsed),
                        min,
                        max,
                        mean,
                        is_binary,
                        np_arr.dtype,
                        np_arr.shape,
                    )
                )
        except Exception as e:
            print("An error occurred at np_info:\n{}".format(e))


def display_img(
    np_img,
    text=None,
    font_path="../../assets/fonts/Arial-Bold.ttf",
    size=48,
    color=(255, 0, 0),
    background=(255, 255, 255),
    border=(0, 0, 0),
    bg=False,
):
    """
    Convert a NumPy array to a PIL image, add text to the image, and display the image.

    Args:
        np_img: Image as a NumPy array.
        text: The text to add to the image.
        font_path: The path to the font to use.
        size: The font size
        color: The font color
        background: The background color
        border: The border color
        bg: If True, add rectangle background behind text
    """
    if type(np_img == np.ndarray):
        result = np_to_pil(np_img)
    # if gray, convert to RGB for display
    if result.mode == "L":
        result = result.convert("RGB")
    draw = ImageDraw.Draw(result)
    if text is not None:
        font = ImageFont.truetype(font_path, size)
        if bg:
            (x, y) = draw.textsize(text, font)
            draw.rectangle([(0, 0), (x + 5, y + 4)], fill=background, outline=border)
        draw.text((2, 0), text, color, font=font)
    result.show()
