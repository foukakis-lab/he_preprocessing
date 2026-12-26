"""Read image files."""

from typing import cast

import cv2 as cv
import numpy as np


def read_image(path: str) -> np.ndarray:
    """Read an image file as an RGB uint8 array with OpenCV.

    Grayscale images are returned with 3 equal channels, and an alpha channel is
    dropped. 16-bit images are reduced to 8 bits. The EXIF orientation is applied,
    unlike with `PIL.Image.open`. A file that is missing or cannot be read raises a
    `cv2.error`.

    Args:
      path: Path of the image file.
    Returns:
      uint8 RGB array of shape (H, W, 3).
    """
    im = cv.imread(path)
    # a missing file gives None here and cv.cvtColor raises, as before
    return cv.cvtColor(cast(np.ndarray, im), cv.COLOR_BGR2RGB)
