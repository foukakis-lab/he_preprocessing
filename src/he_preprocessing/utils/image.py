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
import math
import os
from typing import List, Union
import PIL
import openslide
import numpy as np
import tissueloc as tl
import skimage.exposure as sk_exposure
import skimage.feature as sk_feature
import skimage.morphology as sk_morphology
import skimage.color as sk_color
from PIL import Image, ImageDraw, ImageFont
from openslide import OpenSlideError
from openslide.deepzoom import DeepZoomGenerator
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
)
from he_preprocessing.constants import SCALE_FACTOR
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


def select_slide_level(slide_path, downsample=32):
    """Find the slide level to perform tissue localization
    Parameters
    ----------
    slide_path : valid slide path
        The slide to process.
    downsample : int
        Desired downsample. MAY BE DIFFERENT
    Returns
    -------
    level : int
        Selected level.
    d_factor: int
        Downsampling factor of selected level compared to level 0
    Notes
    -----
    The slide should have hierarchical storage structure.
    -----
    Calls tissueloc.select_slide_level
    """
    slide = open_slide(slide_path)
    assert downsample > 0
    max_img_size = max(np.array(slide.dimensions) // downsample) + 1
    return tl.select_slide_level(slide_path, max_img_size)


# Open Whole-Slide Image
def open_slide_np(slide_f, folder=None, downsample=32):
    """
    Open a whole-slide image, given an image filepath as numpy array.
    Args:
      slide_f: Slide filename.
      folder: Directory in which the slides are stored, as a string.
      downsample: Downsample level to work on. MAY BE DIFFERENT at the end.
    Returns:
      A NumPy object representing a whole-slide image.
    """
    level, d_factor = select_slide_level(slide_f, downsample)
    slide = open_slide(slide_f, folder)
    if level > 1:
        slide_img = slide.read_region((0, 0), level, slide.level_dimensions[level])
    if isinstance(slide_img, Image.Image):
        slide_img = np.asarray(slide_img)
    if slide_img.shape[2] == 4:
        slide_img = slide_img[:, :, :-1]
    return slide_img, d_factor


def rgb_to_hues(rgb):
    """
    Convert RGB NumPy array to 1-dimensional array of hue values (HSV H values in degrees).

    Args:
      rgb: RGB image as a NumPy array

    Returns:
      1-dimensional array of hue values in degrees
    """
    hsv = filter.filter_rgb_to_hsv(rgb, debug=False)
    h = filter.filter_hsv_to_h(hsv, debug=False)
    return h


# Create Tile Generator
def create_tile_generator(slide, tile_size, overlap):
    """
    Create a tile generator for the given slide.
    This generator is able to extract tiles from the overall
    whole-slide image.
    Args:
      slide: An OpenSlide object representing a whole-slide image.
      tile_size: The width and height of a square tile to be generated.
      overlap: Number of pixels by which to overlap the tiles.
    Returns:
      A DeepZoomGenerator object representing the tile generator. Each
      extracted tile is a PIL Image with shape
      (tile_size, tile_size, channels).
      Note: This generator is not a true "Python generator function", but
      rather is an object that is capable of extracting individual tiles.
    """
    generator = DeepZoomGenerator(
        slide, tile_size=tile_size, overlap=overlap, limit_bounds=True
    )
    return generator
    # return None


# Determine 20x,40x,...x Magnification Zoom Level
def get_x_zoom_level(slide, generator, zoom):
    """
    Return the zoom level that corresponds to a 20x magnification.
    The generator can extract tiles from multiple zoom levels,
    downsampling by a factor of 2 per level from highest to lowest
    resolution.
    Args:
      slide: An OpenSlide object representing a whole-slide image.
      generator: A DeepZoomGenerator object representing a tile generator.
        Note: This generator is not a true "Python generator function",
        but rather is an object that is capable of extracting individual
        tiles.
      zoom: Magnification level (e.g. zoom=20 for 20x)
    Returns:
      Zoom level corresponding to a ZOOMx magnification, or as close as
      possible.
    """
    highest_zoom_level = generator.level_count - 1  # 0-based indexing
    try:
        mag = int(slide.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER])
        # `mag / zoom` gives the downsampling factor between the slide's
        # magnification and the desired 20x magnification.
        # `(mag / zoom) / 2` gives the zoom level offset from the highest
        # resolution level, based on a 2x downsampling factor in the
        # generator.
        offset = math.floor((mag / zoom) / 2)
        level = highest_zoom_level - offset
    except (ValueError, KeyError) as e:
        # In case the slide magnification level is unknown, just
        # use the highest resolution.
        level = highest_zoom_level
    return level
    # return 0


def slide_to_scaled_pil_image(slide_f, scale_factor=SCALE_FACTOR, folder=None):
    """
    Convert a WSI training slide to a scaled-down PIL image.
    Args:
      slide_f: The slide filename.
      folder: The folder containing slide.
    Returns:
      Tuple consisting of scaled-down PIL image, original width, original height, new width, and new height.
    """
    print("Opening Slide %s" % slide_f)
    slide = open_slide(slide_f, folder)

    large_w, large_h = slide.dimensions
    new_w = math.floor(large_w / scale_factor)
    new_h = math.floor(large_h / scale_factor)
    level = slide.get_best_level_for_downsample(scale_factor)
    whole_slide_image = slide.read_region((0, 0), level, slide.level_dimensions[level])
    whole_slide_image = whole_slide_image.convert("RGB")
    img = whole_slide_image.resize((new_w, new_h), PIL.Image.BILINEAR)
    return img, large_w, large_h, new_w, new_h


def slide_to_scaled_np_image(slide_f, folder=None):
    """
    Convert a WSI training slide to a scaled-down NumPy image.
    Args:
      slide_f: The slide filename.
      folder: The folder containing slide.
    Returns:
      Tuple consisting of scaled-down NumPy image, original width, original height, new width, and new height.
    """
    pil_img, large_w, large_h, new_w, new_h = slide_to_scaled_pil_image(slide_f, folder)
    np_img = pil_to_np(pil_img)
    return np_img, large_w, large_h, new_w, new_h


def small_to_large_mapping(small_pixel, large_dimensions, scale_factor=SCALE_FACTOR):
    """
    Map a scaled-down pixel width and height to the corresponding pixel of the original whole-slide image.
    Args:
      small_pixel: The scaled-down width and height.
      large_dimensions: The width and height of the original whole-slide image.
    Returns:
      Tuple consisting of the scaled-up width and height.
    """
    small_x, small_y = small_pixel
    large_w, large_h = large_dimensions
    large_x = round(
        (large_w / scale_factor)
        / math.floor(large_w / scale_factor)
        * (scale_factor * small_x)
    )
    large_y = round(
        (large_h / scale_factor)
        / math.floor(large_h / scale_factor)
        * (scale_factor * small_y)
    )
    return large_x, large_y


def show_slide(slide_f, scale_factor=SCALE_FACTOR):
    """
    Display a WSI slide on the screen, where the slide has been scaled down and converted to a PIL image.
    Args:
      slide_f: The slide file path.
      scale_factor: downsample factor
    """
    pil_img = slide_to_scaled_pil_image(slide_f, scale_factor=scale_factor)[0]
    pil_img.show()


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


def overlay_mask(
    img: Union[np.ndarray, Image.Image],
    mask: Union[np.ndarray, Image.Image],
    alpha=0.3,
    max_size=None,
):
    import cv2

    mask = np.array(mask)
    if mask.dtype == np.bool:
        mask = mask.astype(np.uint8) * 255
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = img * 255
        img = img.astype(np.uint8)
    if len(mask.shape) != len(img.shape):
        mask = np.dstack((mask,) * img.shape[-1])
    overlay = cv2.addWeighted(np.array(img), 1 - alpha, mask, alpha, 0)
    if max_size is not None:
        overlay = resize_max_size(overlay, max_size)
    return overlay
