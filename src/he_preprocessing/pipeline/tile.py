"""A single configurable tile preprocessing step.

Ports the ``filters2apply``-driven branch of ``filter.apply_image_filters``:
gray/green-channel rejection, pen removal, optional stain normalisation,
small-object clean-up, and optional padding. The pre-1.0 function took a
free-form ``dict`` of ~15 keys (which meant a missing key was a
:class:`KeyError` at the exact point of use, deep inside the function) and
threaded ``save``/``display``/``output_dir`` side-effect parameters through
every stage. Configuration is now a validated dataclass with defaults;
saving/displaying intermediate steps is the caller's responsibility (call
:func:`he_preprocessing.io.save_image` yourself on whichever stage you want),
which also makes this function pure and safely parallelisable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from he_preprocessing._enums import PenColor
from he_preprocessing._logging import get_logger
from he_preprocessing.masks.color import gray_mask, green_channel_mask, pen_mask
from he_preprocessing.masks.threshold import remove_small_objects
from he_preprocessing.tissue.detect import microtome_artifact_mask
from he_preprocessing.transform import apply_mask, pad_to_size
from he_preprocessing.validation import require_rgb_uint8

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import RGBImage
    from he_preprocessing.normalization.base import StainNormalizer

_LOG = get_logger(__name__)

__all__ = ["TilePipelineConfig", "preprocess_tile"]


@dataclass(slots=True)
class TilePipelineConfig:
    """Configuration for :func:`preprocess_tile`.

    Attributes:
        reject_gray: Mask out near-gray (background) pixels.
        reject_low_green: Mask out pixels with a high green channel (glass,
            or green pen).
        reject_pens: Which pen colours to mask out. Empty tuple disables pen
            rejection.
        remove_microtome_artifacts: Mask out likely cutting-artefact regions.
        stain_normalizer: A fitted normaliser to apply, or ``None`` to skip
            stain normalisation.
        remove_small_objects: Remove small connected foreground components
            from the combined rejection mask before applying it.
        min_object_size: Minimum component size, in pixels, for
            ``remove_small_objects``.
        mask_background: Fill colour for pixels masked out by rejection.
        pad_to: If given, pad the result up to ``(pad_to, pad_to)`` after masking.
    """

    reject_gray: bool = True
    reject_low_green: bool = True
    reject_pens: tuple[PenColor, ...] = (PenColor.RED, PenColor.GREEN, PenColor.BLUE)
    remove_microtome_artifacts: bool = False
    stain_normalizer: StainNormalizer | None = None
    remove_small_objects: bool = True
    min_object_size: int = 500
    mask_background: tuple[int, int, int] = (255, 255, 255)
    pad_to: int | None = None


def preprocess_tile(
    tile: RGBImage, config: TilePipelineConfig | None = None
) -> RGBImage:
    """Run the configured rejection/normalisation/clean-up pipeline on one tile.

    Stages run in this order: build a combined rejection mask (gray, green
    channel, pen colours, microtome artefacts -- whichever are enabled) and
    apply it; stain-normalise; remove small objects from the mask and
    re-apply; pad. Any stage with nothing enabled is skipped.

    Args:
        tile: An ``(H, W, 3)`` ``uint8`` RGB tile.
        config: Pipeline configuration. ``None`` uses all defaults.

    Returns:
        An ``(H, W, 3)`` ``uint8`` RGB tile (or ``(pad_to, pad_to, 3)`` if
        ``config.pad_to`` is set).

    Raises:
        ImageFormatError: If ``tile`` is not ``(H, W, 3)`` ``uint8``.
    """
    require_rgb_uint8(tile)
    config = config or TilePipelineConfig()
    result = tile

    masks: list[np.ndarray] = []
    if config.reject_gray:
        masks.append(gray_mask(result))
    if config.reject_low_green:
        masks.append(green_channel_mask(result))
    masks.extend(~pen_mask(result, color) for color in config.reject_pens)
    if config.remove_microtome_artifacts:
        masks.append(microtome_artifact_mask(result))

    combined_mask = np.logical_and.reduce(masks) if masks else None
    if combined_mask is not None:
        result = apply_mask(result, combined_mask, background=config.mask_background)

    if config.stain_normalizer is not None:
        result = config.stain_normalizer.transform(result)

    if config.remove_small_objects and combined_mask is not None:
        cleaned_mask = remove_small_objects(
            combined_mask, min_size=config.min_object_size
        )
        result = apply_mask(result, cleaned_mask, background=config.mask_background)

    if config.pad_to is not None and (
        result.shape[0] < config.pad_to or result.shape[1] < config.pad_to
    ):
        result = pad_to_size(result, config.pad_to, value=config.mask_background[0])

    return result
