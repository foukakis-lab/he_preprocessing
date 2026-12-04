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
This module contains functions for wsi image manipulation from
https://github.com/CODAIT/deep-histopath/blob/master/deephistopath/preprocessing.py
"""
import os
from typing import List, Union
import openslide
import numpy as np
import tissueloc as tl
import skimage.exposure as sk_exposure
import skimage.feature as sk_feature
import skimage.morphology as sk_morphology
import skimage.color as sk_color
from PIL import ImageDraw, ImageFont
from openslide import OpenSlideError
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

# References for used modules and libraries
"""
@article{chen2019tissueloc,
  author    = {Pingjun Chen and Lin Yang},
  title     = {tissueloc: Whole slide digital pathology image tissue localization},
  journal   = {J. Open Source Software},
  volume    = {4},
  number    = {33},
  pages     = {1148},
  year      = {2019},
  url       = {https://doi.org/10.21105/joss.01148},
  doi       = {10.21105/joss.01148}
}
"""
"""
@article{goode2013openslide,
  title     = {OpenSlide: A vendor-neutral software foundation for digital pathology},
  author    = {Goode, Adam and Gilbert, Benjamin and Harkes, Jan and Jukic, Drazen and Satyanarayanan, Mahadev},
  journal   = {Journal of pathology informatics},
  volume    = {4},
  year      = {2013},
  publisher = {Wolters Kluwer--Medknow Publications}
}
"""


# Open Whole-Slide Image
def open_slide(slide_f, folder=None):
    """
    Open a whole-slide image, given an image filepath.
    Args:
      slide_f: Slide filename.
      folder: Directory in which the slides folder is stored, as a string.
    Returns:
      An OpenSlide object representing a whole-slide image.
    """
    if folder is None:
        filename = slide_f
    else:
        filename = os.path.join(folder, slide_f)
    try:
        slide = openslide.open_slide(filename)
    except OpenSlideError:
        slide = None
    except FileNotFoundError:
        slide = None
    return slide
    # return None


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


def get_thumbnail(
    slide_path,
    downsample=10,
    segmentation=False,
    return_contours=False,
    level=None,
    min_tissue_size=10000,
):
    """
    Get image thumbnail with segmented tissue contours
    Args:
        slide_path:
        downsample:
        segmentation:
        return_contours:
        level:
        min_tissue_size:
    Returns:
        thumb(, contours, d_factor)
    """
    import cv2 as cv

    slide = open_slide(os.path.basename(slide_path), os.path.dirname(slide_path))
    assert slide is not None

    # max_img_size = max(slide.level_dimensions[slide.get_best_level_for_downsample(downsample=downsample)])
    max_img_size = max(np.array(slide.dimensions) // downsample) + 1

    contours, d_factor = tl.locate_tissue_cnts(
        slide_path,
        max_img_size=max_img_size,
        smooth_sigma=13,
        thresh_val=0.80,
        min_tissue_size=min_tissue_size,
    )
    thumb = pil_to_np(
        slide.get_thumbnail(size=tuple(map(lambda xx: xx / d_factor, slide.dimensions)))
    )
    if segmentation:
        for contour in contours:
            cv.drawContours(thumb, contour, -1, (0, 255, 0), 3)

    if return_contours:
        return thumb, contours, d_factor

    return thumb


# TODO check if contours have tissue, else discard
def get_slide_tissue_mask(
    slide_path,
    downsample=10,
    segmentation=False,
    return_contours=False,
    return_thumbnail=False,
    min_tissue_size=10000,
):
    """
    Get image thumbnail with tissue masks
    Args:
        slide_path:
        downsample:
        segmentation:
        return_contours:
        min_tissue_size:
        return_thumbnail:
    Returns:
        mask(, contours, thumb, d_factor)
    """
    import cv2 as cv

    thumb, contours, d_factor = get_thumbnail(
        slide_path,
        downsample=downsample,
        segmentation=segmentation,
        return_contours=True,
        min_tissue_size=min_tissue_size,
    )
    mask = np.zeros(shape=thumb.shape[:2])

    cv.drawContours(mask, contours, -1, 1, thickness=-1)

    if return_contours and return_thumbnail:
        return mask, contours, thumb, d_factor
    elif return_contours:
        return mask, contours, d_factor
    elif return_thumbnail:
        return mask, thumb, d_factor
    else:
        return mask, d_factor


def get_tissue_centered(slide_path, downsample=10, offset=50):
    """
    Get each detected tissue with mask
    Args:
        slide_path:
        downsample:
        offset:
    Returns:
        List[(tissue, mask)]
    """
    mask, contours, thumb, d_factor = get_slide_tissue_mask(
        slide_path, downsample, return_contours=True, return_thumbnail=True
    )

    tissues = []

    for contour in contours:
        y, x = contour.min(axis=0)[0]
        h, w = contour.max(axis=0)[0]
        w = w - x
        h = h - y

        y1 = max(0, y - offset)
        y2 = min(thumb.shape[1], y + h + offset)

        x1 = max(0, x - offset)
        x2 = min(thumb.shape[0], x + w + offset)

        tissue = thumb[x1:x2, y1:y2, :]
        tissue_mask = mask[x1:x2, y1:y2]
        tissues.append((tissue, tissue_mask))

    return tissues
