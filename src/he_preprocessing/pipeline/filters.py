"""Filter recipes for RGB images."""

import logging
from collections.abc import Mapping
from functools import reduce
from os import PathLike
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.morphology import closing

from he_preprocessing.color import filter_invert, filter_rgb_to_grayscale
from he_preprocessing.imageops import pad_image
from he_preprocessing.masks import (
    filter_blue_pen,
    filter_grays,
    filter_green_channel,
    filter_green_pen,
    filter_red_pen,
    filter_remove_small_objects,
    filter_threshold,
    mask_rgb,
    uint8_to_bool,
)
from he_preprocessing.normalization import (
    MacenkoNormalizer,
    ReinhardNormalizer,
    StainNormalizerBase,
    VahadaneNormalizer,
    create_normalizer,
    load_normalizer,
)
from he_preprocessing.normalization.references import (
    load_dataset_reference,
    load_slide_reference,
)
from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.tissue import get_tissue_mask

logger = logging.getLogger(__name__)


def apply_image_original_filters(np_img: np.ndarray) -> np.ndarray:
    """Apply the fixed green, gray, pen and small-object filter recipe.

    A pixel is kept only if all of `filter_green_channel`, `filter_grays`,
    `filter_red_pen`, `filter_green_pen` and `filter_blue_pen` keep it, each with its
    default settings (no closing of the pen masks). Then connected regions of kept
    pixels smaller than 500 pixels are removed; this limit is halved, until it is
    below 1, as long as 95% or more of the image would be removed.
    There is no stain normalization and no padding.

    Args:
      np_img: RGB image of shape (H, W, 3) with values 0 to 255. It is not modified.
    Returns:
      New array with the same shape and dtype. Removed pixels are black.
    """
    mask_not_green = filter_green_channel(np_img)
    mask_not_gray = filter_grays(np_img)
    mask_no_red_pen = filter_red_pen(np_img)
    mask_no_green_pen = filter_green_pen(np_img)
    mask_no_blue_pen = filter_blue_pen(np_img)
    mask = (
        mask_not_gray
        & mask_not_green
        & mask_no_red_pen
        & mask_no_green_pen
        & mask_no_blue_pen
    )
    mask = filter_remove_small_objects(mask, min_size=500, output_type="bool")
    return mask_rgb(np_img, mask)


def _normalize_stains(
    tile: np.ndarray, config: FilterConfig, slide: object
) -> np.ndarray:
    normalizer = config.stain_normalizer
    if isinstance(normalizer, (str, PathLike)):
        normalizer = load_normalizer(normalizer)

    references = config.stain_norm_reference or {}
    if normalizer is None:
        method = config.stain_norm_method
        dataset_csv = references.get("dataset_level")
        options = (
            load_dataset_reference(dataset_csv, method)
            if dataset_csv is not None
            else {}
        )
        normalizer = create_normalizer(
            method, luminosity=config.stain_norm_luminosity, **options
        )
        if dataset_csv is None:
            raise RuntimeError(
                "stain_norm needs a reference: set stain_normalizer, or a "
                "dataset_level file in stain_norm_reference"
            )
    if not isinstance(normalizer, StainNormalizerBase):
        raise TypeError("stain_normalizer must be a fitted normaliser or a .npz path")

    slide_csv = references.get("slide_level")
    if slide_csv is None:
        return normalizer.transform(tile)
    if isinstance(normalizer, ReinhardNormalizer):
        return normalizer.transform(
            tile, **load_slide_reference(slide_csv, "reinhard", slide)
        )
    if isinstance(normalizer, (MacenkoNormalizer, VahadaneNormalizer)):
        method = "macenko" if isinstance(normalizer, MacenkoNormalizer) else "vahadane"
        return normalizer.transform(
            tile, **load_slide_reference(slide_csv, method, slide)
        )
    raise ValueError("Slide CSV references require a built-in stain normaliser")


def apply_image_filters(
    np_img: np.ndarray,
    roi_mask: np.ndarray | None = None,
    filters2apply: FilterConfig | Mapping[str, Any] | None = None,
    slide: object = None,
) -> np.ndarray:
    """Apply the configured filters and optional ROI mask to an RGB image.

    The steps, each only if it is turned on in the settings, are:

    1. Make the `green`, `grays`, `redPen`, `greenPen` and `bluePen` masks from the
       input image (before stain normalization).
    2. Normalize the stains of the whole image, then apply `stain_norm_mask`.
    3. If `remove_small_objects` is on and step 1 made no mask, make one from the gray
       levels of the current image.
    4. Keep only the pixels that all masks keep. The others get `mask_background`.
    5. Remove small objects. All removed pixels, also those from step 4, become black.
    6. Set the pixels outside the region of interest to `mask_background`.
    7. Pad a small image to `tileSize` with `constant_pad_value`.

    The details of each setting are described in `FilterConfig`.

    Args:
      np_img: RGB image of shape (H, W, 3), uint8 with values 0 to 255. It is not
        modified.
      roi_mask: Region of interest of shape (H, W), nonzero inside the region. Used
        only if `apply_mask` is on. None for no mask.
      filters2apply: A `FilterConfig`, or a mapping that is converted with
        `FilterConfig.from_dict`. Required.
      slide: Slide id, used to select the row of a slide-level stain reference.
    Returns:
      The filtered image, of shape (H, W, 3), or (`tileSize`, `tileSize`, 3) if it was
      padded. It has the dtype of `np_img`, or uint8 with `stain_norm`. If no filter,
      normalization, mask or padding is applied, it is `np_img` itself, not a copy.
    Raises:
      AssertionError: If `filters2apply` is None.
      TypeError: If `stain_normalizer` is not a stain normalizer or a path.
      RuntimeError: If `stain_norm` is on, and there is neither a `stain_normalizer`
        nor a `dataset_level` file, or `stain_normalizer` is not fitted.
      FileNotFoundError: If a stain checkpoint or reference file does not exist.
      KeyError: If a stain reference file has no `slide` column (when a slide id is
        given) or another needed column is missing.
      IndexError: If the `dataset_level` file has a header but no data row, or the
        `slide_level` file has none and `slide` is None.
      ValueError: If `filters2apply` has missing or unknown keys; the stain method is
        unknown; a checkpoint is invalid; the slide id is not in the slide reference;
        a stain reference file is empty; a slide reference is used
        with a normalizer that is not based on a built-in class; `stain_norm_mask`
        is on and the image is smaller than 21x21; or the image must be padded but is
        larger than `tileSize` in one side.
    """
    assert filters2apply is not None, "Please specify `filters2apply`"
    config = (
        filters2apply
        if isinstance(filters2apply, FilterConfig)
        else FilterConfig.from_dict(filters2apply)
    )

    rgb = np_img
    masks = []

    if config.green:
        masks.append(filter_green_channel(rgb))
    if config.grays:
        masks.append(filter_grays(rgb))
    if config.redPen:
        masks.append(closing(filter_red_pen(rgb), mode="ignore"))
    if config.greenPen:
        masks.append(closing(filter_green_pen(rgb), mode="ignore"))
    if config.bluePen:
        masks.append(closing(filter_blue_pen(rgb), mode="ignore"))

    if config.stain_norm:
        rgb = _normalize_stains(rgb.astype(np.uint8), config, slide)
        if config.stain_norm_mask:
            rgb = mask_rgb(
                rgb,
                get_tissue_mask(rgb),
                background=config.constant_pad_value,
            )

    if config.remove_small_objects and not masks:
        masks.append(
            filter_threshold(
                filter_invert(filter_rgb_to_grayscale(rgb)),
                30,
            )
        )

    if masks:
        all_masks = reduce(lambda x, y: x & y, masks)
        rgb = mask_rgb(rgb, all_masks, background=config.mask_background)

    if config.remove_small_objects:
        mask_remove_small = filter_remove_small_objects(
            all_masks, min_size=500, output_type="bool"
        )
        img = mask_rgb(rgb, mask_remove_small)
    else:
        img = rgb

    if roi_mask is not None and config.apply_mask:
        img = mask_rgb(img, uint8_to_bool(roi_mask), background=config.mask_background)

    tile_size = config.tileSize
    if tile_size is not None and (img.shape[0] < tile_size or img.shape[1] < tile_size):
        img = pad_image(img, tile_size, config.constant_pad_value)

    return img


def apply_filters_to_image(
    np_img: np.ndarray | Image.Image,
    roi_f: str | PathLike[str] | None = None,
    slide: object = None,
    filters2apply: FilterConfig | Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Filter an RGB image with an optional ROI mask loaded from a file.

    The mask file is read with Pillow before filtering, also when `apply_mask` is off.

    Args:
      np_img: RGB image, as a NumPy array or PIL image.
      roi_f: Path of the ROI mask image, nonzero inside the region. Use one
        channel and the height and width of `np_img`. None for no mask.
      slide: Slide id, used to select the row of a slide-level stain reference.
      filters2apply: Filter settings, see `apply_image_filters`. Required.
    Returns:
      The filtered RGB image, as returned by `apply_image_filters`.
    Raises:
      FileNotFoundError: If `roi_f`, a stain checkpoint or a stain reference file does
        not exist. The message names the file.
      PIL.UnidentifiedImageError: If `roi_f` is not an image. The message names the
        file.
      OSError: If `roi_f` is damaged. The message names the file.
      AssertionError: If `filters2apply` is None.
      ValueError: If `filters2apply` has missing or unknown keys, and in the other
        cases listed in `apply_image_filters`.
      TypeError: If `stain_normalizer` has a wrong type.
      RuntimeError: If stain normalization is on without a reference, or with a
        normalizer that is not fitted.
      KeyError: If a stain reference file has no `slide` column (when a slide id is
        given) or another needed column is missing.
      IndexError: If the `dataset_level` file has a header but no data row, or the
        `slide_level` file has none and `slide` is None.
    """
    img = np.asarray(np_img)
    roi = None
    if roi_f is not None:
        try:
            with Image.open(roi_f) as roi_image:
                roi = np.asarray(roi_image)
        except (FileNotFoundError, UnidentifiedImageError):
            raise  # these already name the file
        except (OSError, SyntaxError) as error:
            raise OSError(f"Cannot read ROI mask {roi_f}: {error}") from error
    return apply_image_filters(
        img, roi_mask=roi, filters2apply=filters2apply, slide=slide
    )
