"""Global and local thresholding, plus morphological mask clean-up.

Ports the ``filter_*_threshold``, ``filter_entropy``, ``filter_canny`` and
``filter_remove_small_*`` functions from the pre-1.0 ``filter.filter`` module.
Every function returns a plain boolean mask; callers convert to ``uint8``
themselves with ``mask.astype(np.uint8) * 255`` if a raster is wanted, rather
than every function branching on an ``output_type`` string.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from he_preprocessing._logging import get_logger
from he_preprocessing.validation import require_gray

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import BoolMask, GrayImage

_LOG = get_logger(__name__)

__all__ = [
    "canny_edges",
    "entropy_mask",
    "hysteresis_threshold",
    "local_otsu_threshold",
    "otsu_threshold",
    "remove_small_holes",
    "remove_small_objects",
    "threshold_above",
]


def threshold_above(image: GrayImage, threshold: float) -> BoolMask:
    """Mask pixels strictly above a threshold.

    Args:
        image: A grayscale image, any numeric dtype.
        threshold: The threshold value.

    Returns:
        A boolean mask, ``True`` where ``image > threshold``.
    """
    return image > threshold


def otsu_threshold(image: GrayImage) -> BoolMask:
    """Mask pixels above the image's Otsu threshold.

    Args:
        image: A grayscale image.

    Returns:
        A boolean mask, ``True`` for foreground pixels.
    """
    import skimage.filters as sk_filters

    return threshold_above(image, sk_filters.threshold_otsu(image))


def local_otsu_threshold(image: GrayImage, disk_size: int = 3) -> GrayImage:
    """Per-pixel Otsu threshold computed over a local disk neighbourhood.

    Args:
        image: An ``(H, W)`` grayscale ``uint8`` image. RGB input is first
            converted with :func:`he_preprocessing.color.convert.rgb_to_gray`.
        disk_size: Radius, in pixels, of the neighbourhood disk.

    Returns:
        An ``(H, W)`` ``uint8`` array of local threshold values (not a mask --
        threshold the result yourself with :func:`threshold_above` if needed).
    """
    import skimage.filters as sk_filters
    import skimage.morphology as sk_morphology

    if image.ndim == 3:  # noqa: PLR2004
        from he_preprocessing.color.convert import rgb_to_gray

        image = rgb_to_gray(image)
    require_gray(image)
    return sk_filters.rank.otsu(image, sk_morphology.disk(disk_size))  # type: ignore[no-any-return]


def hysteresis_threshold(
    image: GrayImage, low: float = 50, high: float = 100
) -> BoolMask:
    """Two-level (hysteresis) thresholding.

    Args:
        image: A grayscale image.
        low: Low threshold; a pixel above this is kept only if connected to a
            pixel above ``high``.
        high: High threshold; any pixel above this seeds a connected region.

    Returns:
        A boolean mask.

    Raises:
        ValueError: If ``low`` is not less than ``high``.
    """
    import skimage.filters as sk_filters

    if low >= high:
        msg = f"low ({low}) must be less than high ({high})"
        raise ValueError(msg)
    return sk_filters.apply_hysteresis_threshold(image, low, high)  # type: ignore[no-any-return]


def entropy_mask(
    image: GrayImage, neighborhood: int = 9, threshold: float = 5
) -> BoolMask:
    """Mask high-complexity (high local Shannon entropy) regions.

    Args:
        image: An ``(H, W)`` grayscale ``uint8`` image. RGB input is first
            converted with :func:`he_preprocessing.color.convert.rgb_to_gray`.
        neighborhood: Side length, in pixels, of the square entropy window.
        threshold: Entropy threshold, in bits.

    Returns:
        A boolean mask, ``True`` where local entropy exceeds ``threshold``.
    """
    import numpy as np
    import skimage.filters as sk_filters

    if image.ndim == 3:  # noqa: PLR2004
        from he_preprocessing.color.convert import rgb_to_gray

        image = rgb_to_gray(image)
    require_gray(image)
    entropy = sk_filters.rank.entropy(image, np.ones((neighborhood, neighborhood)))
    return threshold_above(entropy, threshold)


def canny_edges(
    image: GrayImage,
    sigma: float = 1,
    low_threshold: float | None = None,
    high_threshold: float | None = None,
) -> BoolMask:
    """Canny edge detection.

    Args:
        image: An ``(H, W)`` grayscale ``uint8`` image. RGB input is first
            converted with :func:`he_preprocessing.color.convert.rgb_to_gray`.
        sigma: Standard deviation of the Gaussian smoothing applied first.
        low_threshold: Low hysteresis threshold for edge linking. ``None``
            lets scikit-image pick it from the image statistics.
        high_threshold: High hysteresis threshold. ``None`` lets scikit-image
            pick it from the image statistics.

    Returns:
        A boolean edge mask.
    """
    import skimage.feature as sk_feature

    if image.ndim == 3:  # noqa: PLR2004
        from he_preprocessing.color.convert import rgb_to_gray

        image = rgb_to_gray(image)
    require_gray(image)
    edges: BoolMask = sk_feature.canny(
        image, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold
    )
    return edges


def remove_small_objects(
    mask: BoolMask,
    min_size: int = 3000,
    *,
    avoid_overmask: bool = True,
    overmask_threshold: float = 95,
) -> BoolMask:
    """Remove small connected foreground components.

    If removal would mask more than ``overmask_threshold`` percent of the
    image, ``min_size`` is halved and the removal retried, down to
    ``min_size < 1``.

    Note:
        The pre-1.0 ``filter_remove_small_objects`` implemented this halving
        retry through recursion, re-applying removal to the *original* mask
        at each smaller ``min_size`` (not to the previous, already-cleaned
        result). This is an explicit loop with the same "retry from the
        original mask" semantics, without the recursion.

    Args:
        mask: A boolean mask.
        min_size: Minimum connected-component size, in pixels, to keep.
        avoid_overmask: If ``True``, retry with a smaller ``min_size`` rather
            than removing more than ``overmask_threshold`` percent of the image.
        overmask_threshold: Percentage of the image above which a removal is
            considered excessive.

    Returns:
        A boolean mask with small objects removed.
    """
    import warnings

    import skimage.morphology as sk_morphology

    from he_preprocessing.masks.coverage import mask_percent

    size = min_size
    while True:
        with warnings.catch_warnings():
            # scikit-image >=0.26 renamed `min_size` to `max_size` (with a
            # slightly different <= vs < boundary) and warns on the old name;
            # `min_size` is kept here for compatibility with the >=0.23 floor
            # this package targets.
            warnings.filterwarnings(
                "ignore",
                message=r".*Parameter `min_size` is deprecated.*",
                category=FutureWarning,
            )
            cleaned = sk_morphology.remove_small_objects(mask, min_size=max(size, 1))
        removed_percent = mask_percent(cleaned)
        if not (avoid_overmask and removed_percent >= overmask_threshold and size >= 1):
            return cleaned  # type: ignore[no-any-return]
        _LOG.debug(
            "remove_small_objects: %.2f%% masked >= overmask threshold %.2f%% at "
            "min_size=%d, retrying at %d",
            removed_percent,
            overmask_threshold,
            size,
            size // 2,
        )
        size //= 2


def remove_small_holes(mask: BoolMask, min_size: int = 3000) -> BoolMask:
    """Fill background holes smaller than ``min_size``.

    Args:
        mask: A boolean mask.
        min_size: Holes with an area below this many pixels are filled.

    Returns:
        A boolean mask with small holes filled.
    """
    import warnings

    import skimage.morphology as sk_morphology

    with warnings.catch_warnings():
        # scikit-image >=0.26 renamed `area_threshold` to `max_size`; kept for
        # compatibility with the >=0.23 floor this package targets (see the
        # matching note in remove_small_objects above).
        warnings.filterwarnings(
            "ignore",
            message=r".*Parameter `area_threshold` is deprecated.*",
            category=FutureWarning,
        )
        return sk_morphology.remove_small_holes(mask, area_threshold=min_size)  # type: ignore[no-any-return]
