"""Open, convert and save images and thumbnails."""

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
    """Open an image file with PIL.

    PIL reads the pixel data later, when it is first used. The color mode of the file
    is kept (for example RGB, RGBA or grayscale).

    Args:
      image_f: Path of the image file, or its file name if `folder` is given.
      folder: Directory of the image.
    Returns:
      A PIL image, or None if the file cannot be opened. No error is raised or logged.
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
    """Open an image file as a NumPy array.

    Args:
      image_f: Path of the image file, or its file name if `folder` is given.
      folder: Directory of the image.
    Returns:
      The image as a read-only array, in the color mode of the file. If the file
      cannot be opened, no error is raised: the result is a 0-dimensional object
      array that holds None. A file that opens but has damaged pixel data can raise
      an `OSError`.
    """
    return pil_to_np(open_image(image_f, folder))


def read_image(path: str) -> np.ndarray:
    """Read an image file as an RGB uint8 array with OpenCV.

    Grayscale images are returned with 3 equal channels, and an alpha channel is
    dropped. 16-bit images are reduced to 8 bits. The EXIF orientation is applied,
    unlike in `open_image_np`. A file that is missing or cannot be read raises a
    `cv2.error`.

    Args:
      path: Path of the image file.
    Returns:
      uint8 RGB array of shape (H, W, 3).
    """
    im = cv.imread(path)
    # a missing file gives None here and cv.cvtColor raises, as before
    return cv.cvtColor(cast(np.ndarray, im), cv.COLOR_BGR2RGB)


def pil_to_np(pil_img: Image.Image | None) -> np.ndarray:
    """Convert a PIL image to a NumPy array.

    Args:
      pil_img: PIL image. None is not rejected: it gives a 0-dimensional object array.
    Returns:
      Read-only array of shape (H, W) for one-channel images and (H, W, C) otherwise.
      The dtype follows the image mode (uint8 for RGB and grayscale, bool for
      1-bit images).
    """
    return np.asarray(pil_img)


def np_to_pil(np_img: np.ndarray) -> Image.Image:
    """Convert a NumPy array to a PIL image.

    Args:
      np_img: Image array. Boolean arrays become uint8 with 0 and 255. float64 arrays
        must be in [0, 1]; they are multiplied by 255 and converted to uint8. Other
        dtypes are passed to PIL as they are, and PIL rejects some of them, for
        example float32 color images.
    Returns:
      The PIL image.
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
    """Save an image to a file, and log errors instead of raising them.

    Missing directories are created. The file extension selects the file format. A
    `filepath` without a directory is not saved unless `folder` is given: an error is
    logged.

    Args:
      img: NumPy array (converted with `np_to_pil`) or PIL image.
      filepath: Path of the new file.
      folder: Directory to save into. It replaces any directory in `filepath`.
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
    """Save a resized copy of an image, and log errors instead of raising them.

    The aspect ratio is kept. Images smaller than `size` are enlarged. Missing
    directories are created.

    Args:
      pil_img: PIL image or NumPy array (converted with `np_to_pil`).
      size: Length of the longer side of the thumbnail, in pixels.
      path: Path of the new file. The file extension selects the file format.
      display_path: If True, log the path at INFO level.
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
