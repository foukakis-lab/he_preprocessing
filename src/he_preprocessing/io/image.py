"""Loading, saving and PIL/NumPy conversion for ordinary (non-WSI) images.

Ports ``open_image``/``open_image_np``/``save_img``/``save_thumbnail``/
``pil_to_np``/``np_to_pil`` from ``utils.image``. The pre-1.0 loaders returned
``None`` on any failure (including a blanket ``except Exception``) and the
savers ``print``ed and swallowed errors; every function here raises instead,
so a caller's mistake surfaces immediately rather than as a silently missing
downstream file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image as PILImage

    from he_preprocessing._typing import RGBImage, UInt8Image

__all__ = ["load_image", "np_to_pil", "pil_to_np", "save_image", "save_thumbnail"]


def load_image(path: str | Path, mode: str | None = "RGB") -> UInt8Image:
    """Load an image file as a NumPy array.

    Args:
        path: Path to the image file.
        mode: A PIL image mode to convert to before returning, e.g. ``"RGB"``
            or ``"L"``. Pass ``None`` to keep the file's native mode.

    Returns:
        A ``uint8`` array: ``(H, W, 3)`` for ``"RGB"``, ``(H, W)`` for ``"L"``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        OSError: If the file cannot be decoded as an image.
    """
    from PIL import Image

    with Image.open(path) as opened:
        converted = opened.convert(mode) if mode is not None else opened
        return pil_to_np(converted)


def pil_to_np(image: PILImage.Image) -> UInt8Image:
    """Convert a PIL image to a NumPy array.

    Args:
        image: A PIL image, any mode.

    Returns:
        A ``uint8`` array: ``(H, W)`` for mode ``"L"``, ``(H, W, 3)`` for
        ``"RGB"``, ``(H, W, 4)`` for ``"RGBA"``, etc.
    """
    return np.asarray(image)


def np_to_pil(image: np.ndarray) -> PILImage.Image:
    """Convert a NumPy array to a PIL image.

    Args:
        image: A ``bool``, ``float64`` (in ``[0, 1]``) or ``uint8`` array.
            Boolean and float arrays are scaled to ``uint8`` first.

    Returns:
        A PIL image.
    """
    from PIL import Image

    if image.dtype == np.bool_:
        image = image.astype(np.uint8) * 255
    elif np.issubdtype(image.dtype, np.floating):
        image = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(image)


def save_image(image: np.ndarray | PILImage.Image, path: str | Path) -> None:
    """Save an image (NumPy array or PIL image) to disk, creating parent directories.

    Args:
        image: An array (see :func:`np_to_pil` for accepted dtypes) or a PIL image.
        path: Destination file path. Its format is inferred from the extension.

    Raises:
        OSError: If the file cannot be written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pil_image = np_to_pil(image) if isinstance(image, np.ndarray) else image
    pil_image.save(path)


def save_thumbnail(
    image: RGBImage | PILImage.Image, path: str | Path, max_size: int
) -> None:
    """Save a downscaled thumbnail, preserving aspect ratio.

    Args:
        image: An array or PIL image.
        path: Destination file path, with parent directories created as needed.
        max_size: The longer edge of the saved thumbnail, in pixels.

    Raises:
        OSError: If the file cannot be written.
        ValueError: If ``max_size`` is not positive.
    """
    from PIL import Image

    if max_size <= 0:
        msg = f"max_size must be positive, got {max_size}"
        raise ValueError(msg)
    pil_image = np_to_pil(image) if isinstance(image, np.ndarray) else image
    longest_side = max(pil_image.size)
    width, height = pil_image.size
    scaled = (
        round(max_size * width / longest_side),
        round(max_size * height / longest_side),
    )
    thumbnail = pil_image.resize(scaled, Image.Resampling.LANCZOS)
    save_image(thumbnail, path)
