"""Opening whole-slide images and reading downsampled regions.

Ports ``open_slide``/``select_slide_level``/``open_slide_np``/
``slide_to_scaled_np_image``/``get_thumbnail``/``get_slide_tissue_mask`` from
``utils.image``. Requires the ``slide`` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing.constants import DEFAULT_SCALE_FACTOR
from he_preprocessing.exceptions import SlideReadError

if TYPE_CHECKING:  # pragma: no cover
    from pathlib import Path

    import openslide

    from he_preprocessing._typing import RGBImage

__all__ = [
    "WholeSlideImage",
    "open_slide",
    "read_scaled_region",
    "select_pyramid_level",
]

WholeSlideImage = "openslide.OpenSlide"
"""Type alias name for :class:`openslide.OpenSlide`, exported for documentation."""


def open_slide(path: str | Path) -> openslide.OpenSlide:
    """Open a whole-slide image.

    Note:
        The pre-1.0 ``open_slide`` caught ``OpenSlideError`` and
        ``FileNotFoundError`` and returned ``None``, pushing an
        ``AttributeError`` a few calls downstream onto whichever function
        first dereferenced the result. This raises immediately at the point
        of failure instead.

    Args:
        path: Path to the slide file.

    Returns:
        An open :class:`openslide.OpenSlide` (or, for a plain image format
        OpenSlide also supports, an :class:`openslide.ImageSlide`).

    Raises:
        MissingDependencyError: If ``openslide-python`` is not installed.
        SlideReadError: If the file does not exist or cannot be opened as a slide.
    """
    from he_preprocessing._optional import require_module

    openslide_module = require_module("openslide")
    try:
        return openslide_module.open_slide(str(path))  # type: ignore[no-any-return]
    except openslide_module.OpenSlideError as exc:
        msg = f"Could not open {path} as a whole-slide image"
        raise SlideReadError(msg) from exc
    except FileNotFoundError as exc:
        msg = f"Slide file not found: {path}"
        raise SlideReadError(msg) from exc


def select_pyramid_level(
    slide: openslide.OpenSlide,
    path: str | Path,
    downsample: float = DEFAULT_SCALE_FACTOR,
) -> tuple[int, int]:
    """Pick the pyramid level closest to (but not coarser than) a requested downsample.

    Delegates to :mod:`tissueloc`, which selects the first level whose
    dimensions are both smaller than a size budget derived from ``downsample``.
    The realised downsample is therefore an actual pyramid factor of the
    slide, which need not equal the requested value exactly.

    Args:
        slide: An already-open slide (its dimensions are used to size the budget).
        path: Path to the same slide, needed because :mod:`tissueloc` re-reads
            the file by path rather than accepting an open handle.
        downsample: Desired downsample factor. Must be positive.

    Returns:
        A ``(level, actual_downsample)`` pair.

    Raises:
        MissingDependencyError: If ``tissueloc`` is not installed.
        ValueError: If ``downsample`` is not positive.
    """
    from he_preprocessing._optional import require_module

    tissueloc = require_module("tissueloc")
    if downsample <= 0:
        msg = f"downsample must be positive, got {downsample}"
        raise ValueError(msg)
    max_size = int(max(np.array(slide.dimensions) // downsample) + 1)
    level, actual_downsample = tissueloc.select_slide_level(str(path), max_size)
    return level, int(actual_downsample)


def read_scaled_region(
    path: str | Path, downsample: float = DEFAULT_SCALE_FACTOR
) -> tuple[RGBImage, int]:
    """Read an entire slide, downsampled, as an RGB array.

    Note:
        The pre-1.0 ``open_slide_np`` only read the region when the selected
        pyramid level was ``> 1``; for level 0 or 1 it referenced an array
        that was never assigned, raising ``UnboundLocalError``. It also
        dropped the alpha channel by slicing it off directly -- since
        OpenSlide returns ``(0, 0, 0, 0)`` for any area outside the slide's
        bounding box, that turned out-of-bounds padding into solid black
        rather than white, which downstream tissue detectors then read as
        dense tissue. Both are fixed here: the region is always read, and RGBA
        is composited onto a white background before dropping alpha.

    Args:
        path: Path to the slide file.
        downsample: Desired downsample factor; see :func:`select_pyramid_level`
            for how the actual level is chosen.

    Returns:
        An ``(image, actual_downsample)`` pair; ``image`` is ``(H, W, 3)`` ``uint8``.

    Raises:
        MissingDependencyError: If ``openslide-python`` or ``tissueloc`` is
            not installed.
        SlideReadError: If the slide cannot be opened.
    """
    from PIL import Image

    slide = open_slide(path)
    try:
        level, downsample_factor = select_pyramid_level(slide, path, downsample)
        region = slide.read_region((0, 0), level, slide.level_dimensions[level])
        if region.mode == "RGBA":
            background = Image.new("RGB", region.size, (255, 255, 255))
            background.paste(region, mask=region.split()[3])
            region = background
        else:
            region = region.convert("RGB")
        return np.asarray(region), downsample_factor
    finally:
        slide.close()
