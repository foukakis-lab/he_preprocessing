"""Image input/output helpers: open, convert and save images."""

import logging
import os
from typing import cast

import cv2 as cv
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def open_image(
    image_f: str | os.PathLike[str], folder: str | os.PathLike[str] | None = None
) -> Image.Image | None:
    """Open an image, given an image filepath.

    Args:
        image_f: Image filename.
        folder: Directory in which the images are stored.

    Returns:
        A PIL image, or None if the file cannot be opened.
    """
    if folder is None:
        filename = image_f
    else:
        filename = os.path.join(folder, image_f)
    try:
        img = Image.open(filename)
    except FileNotFoundError:
        img = None
    except Exception:
        img = None
    return img


def open_image_np(
    image_f: str | os.PathLike[str], folder: str | os.PathLike[str] | None = None
) -> np.ndarray:
    """Open an image, given an image filepath, as a NumPy array.

    Args:
        image_f: Image filename.
        folder: Directory in which the images are stored.

    Returns:
        The image as a NumPy array.
    """
    return pil_to_np(open_image(image_f, folder))


def read_image(path: str) -> np.ndarray:
    """Read an image to RGB uint8 (via OpenCV).

    Args:
        path: Path of the image file.

    Returns:
        The image as an (h, w, 3) RGB uint8 array.
    """
    im = cv.imread(path)
    # a missing file gives None here and cv.cvtColor raises, as before
    return cv.cvtColor(cast(np.ndarray, im), cv.COLOR_BGR2RGB)


def pil_to_np(pil_img: Image.Image | None) -> np.ndarray:
    """Convert a PIL Image to a NumPy array.

    Note that RGB PIL (w, h) -> NumPy (h, w, 1) or (h, w, 3).

    Args:
        pil_img: The PIL Image.

    Returns:
        The PIL image converted to a NumPy array.
    """
    return np.asarray(pil_img)


def np_to_pil(np_img: np.ndarray) -> Image.Image:
    """Convert a NumPy array to a PIL Image.

    Args:
        np_img: The image represented as a NumPy array. Boolean arrays become
            0/255 uint8, float64 arrays are scaled by 255 to uint8.

    Returns:
        The NumPy array converted to a PIL Image.
    """
    if np_img.dtype == "bool":
        np_img = np_img.astype("uint8") * 255
    elif np_img.dtype == "float64":
        np_img = (np_img * 255).astype("uint8")
    return Image.fromarray(np_img)


def save_img(
    img: np.ndarray | Image.Image,
    filepath: str,
    folder: str | None = None,
) -> None:
    """Save an image; errors are logged and swallowed.

    Args:
        img: The image, a NumPy array or a PIL image.
        filepath: The file path at which to save the image.
        folder: If given, the directory to save into (replaces any directory
            in `filepath`).
    """
    try:
        if folder is not None:
            if os.path.dirname(filepath) == "":
                filepath = os.path.join(folder, filepath)
            else:
                filepath = os.path.join(folder, os.path.basename(filepath))
        directory = os.path.dirname(filepath)
        os.makedirs(directory, exist_ok=True)
        if type(img) is np.ndarray:
            img = np_to_pil(img)
        cast(Image.Image, img).save(filepath)
    except Exception as e:
        logger.error("Error saving image.\n%s", e)


def save_thumbnail(
    pil_img: np.ndarray | Image.Image,
    size: int,
    path: str,
    display_path: bool = False,
) -> None:
    """Save a thumbnail, specifying the maximum width or height; errors are
    logged and swallowed.

    Args:
        pil_img: The image (PIL, or a NumPy array) to save as a thumbnail.
        size: The maximum width or height of the thumbnail.
        path: The path to the thumbnail.
        display_path: If True, log the thumbnail path at INFO level.
    """
    try:
        if type(pil_img) is np.ndarray:
            pil_img = np_to_pil(pil_img)
        pil = cast(Image.Image, pil_img)
        max_size = tuple(round(size * d / max(pil.size)) for d in pil.size)
        img = pil.resize((max_size[0], max_size[1]), Image.Resampling.BILINEAR)
        if display_path:
            logger.info("Saving thumbnail to: %s", path)
        directory = os.path.dirname(path)
        if directory != "" and not os.path.exists(directory):
            os.makedirs(directory)
        img.save(path)
    except Exception as e:
        logger.error("Error saving thumbnail.\n%s", e)
