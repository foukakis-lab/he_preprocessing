"""Contrast enhancement and colour-based segmentation.

Ports the `equalize_*`/`kmeans`/`rag_threshold` functions from the pre-1.0
``filter.filter`` module. Every function here returns a single, unambiguous
dtype rather than switching on an ``output_type`` string.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from he_preprocessing.validation import _ensure_uint8_range, require_gray

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import GrayImage, RGBImage, UInt8Image

__all__ = [
    "adaptive_equalize",
    "equalize",
    "kmeans_segment",
    "local_equalize",
    "region_adjacency_merge",
]


def equalize(image: UInt8Image, nbins: int = 256) -> UInt8Image:
    """Global histogram equalisation.

    Note:
        ``skimage.exposure.equalize_hist`` has no ``channel_axis`` parameter
        (unlike ``equalize_adapthist``) and, for a 3-D array, flattens every
        channel into one combined histogram -- the pre-1.0
        ``filter_histogram_equalization`` did exactly this on RGB input,
        cross-contaminating each channel's equalisation with the others'
        statistics (scikit-image now warns about it). This instead equalises
        each channel of an RGB image independently.

    Args:
        image: A grayscale or RGB ``uint8`` image.
        nbins: Number of histogram bins.

    Returns:
        A ``uint8`` array of the same shape with contrast enhanced.
    """
    import numpy as np
    import skimage.exposure as sk_exposure

    if image.ndim == 2:  # noqa: PLR2004
        equalized = sk_exposure.equalize_hist(image, nbins=nbins)
        return _ensure_uint8_range(equalized * 255.0)
    channels = [
        sk_exposure.equalize_hist(image[..., c], nbins=nbins)
        for c in range(image.shape[-1])
    ]
    return _ensure_uint8_range(np.stack(channels, axis=-1) * 255.0)


def adaptive_equalize(
    image: UInt8Image, nbins: int = 256, clip_limit: float = 0.01
) -> UInt8Image:
    """Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Args:
        image: A grayscale or RGB ``uint8`` image.
        nbins: Number of histogram bins.
        clip_limit: Contrast limit; higher values allow more contrast.

    Returns:
        A ``uint8`` array of the same shape with local contrast enhanced.
    """
    import skimage.exposure as sk_exposure

    equalized = sk_exposure.equalize_adapthist(
        image, nbins=nbins, clip_limit=clip_limit
    )
    return _ensure_uint8_range(equalized * 255.0)


def local_equalize(image: GrayImage, disk_size: int = 50) -> GrayImage:
    """Local histogram equalisation over a disk-shaped neighbourhood.

    Args:
        image: An ``(H, W)`` grayscale ``uint8`` image. RGB input is first
            converted with :func:`he_preprocessing.color.convert.rgb_to_gray`.
        disk_size: Radius, in pixels, of the disk structuring element.

    Returns:
        An ``(H, W)`` ``uint8`` array with local contrast enhanced.
    """
    import skimage.filters as sk_filters
    import skimage.morphology as sk_morphology

    if image.ndim == 3:  # noqa: PLR2004
        from he_preprocessing.color.convert import rgb_to_gray

        image = rgb_to_gray(image)
    require_gray(image)
    return sk_filters.rank.equalize(image, footprint=sk_morphology.disk(disk_size))  # type: ignore[no-any-return]


def kmeans_segment(
    image: RGBImage, compactness: float = 10, n_segments: int = 800
) -> RGBImage:
    """Segment an image with SLIC superpixels, coloured by the segment mean.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        compactness: Colour proximity vs. spatial proximity trade-off passed
            to :func:`skimage.segmentation.slic`.
        n_segments: Approximate number of segments to produce.

    Returns:
        An ``(H, W, 3)`` ``uint8`` RGB image where each SLIC segment is filled
        with its mean colour.
    """
    import skimage.color as sk_color
    import skimage.segmentation as sk_segmentation

    labels = sk_segmentation.slic(image, compactness=compactness, n_segments=n_segments)
    return sk_color.label2rgb(labels, image, kind="avg")  # type: ignore[no-any-return]


def region_adjacency_merge(
    image: RGBImage,
    compactness: float = 10,
    n_segments: int = 800,
    threshold: float = 9,
) -> RGBImage:
    """SLIC superpixels merged by a mean-colour region-adjacency-graph cut.

    Note:
        The pre-1.0 ``filter_rag_threshold`` imported ``skimage.future``,
        which was removed in scikit-image 0.20; the equivalent API now lives
        at ``skimage.graph``, used here directly.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        compactness: Passed to :func:`skimage.segmentation.slic`.
        n_segments: Approximate number of initial SLIC segments.
        threshold: Region-adjacency-graph edge weight above which two regions
            are merged.

    Returns:
        An ``(H, W, 3)`` ``uint8`` RGB image where merged regions are filled
        with their mean colour.
    """
    import skimage.color as sk_color
    import skimage.graph as sk_graph
    import skimage.segmentation as sk_segmentation

    labels = sk_segmentation.slic(image, compactness=compactness, n_segments=n_segments)
    if labels.max() == labels.min():
        # skimage.graph.rag_mean_color raises an opaque networkx KeyError when
        # SLIC collapses to a single segment (e.g. on a spatially incoherent
        # image); there is nothing to merge, so return the flat-colour result.
        return sk_color.label2rgb(labels, image, kind="avg")  # type: ignore[no-any-return]
    graph = sk_graph.rag_mean_color(image, labels)
    merged_labels = sk_graph.cut_threshold(labels, graph, threshold)
    return sk_color.label2rgb(merged_labels, image, kind="avg")  # type: ignore[no-any-return]
