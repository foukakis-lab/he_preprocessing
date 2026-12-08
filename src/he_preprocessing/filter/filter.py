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
import math

import cv2 as cv
import numpy as np
import skimage.color as sk_color
import skimage.exposure as sk_exposure
import skimage.future as sk_future
import skimage.segmentation as sk_segmentation

from he_preprocessing.color import (  # noqa: F401
    filter_adaptive_equalization,
    filter_contrast_stretch,
    filter_hed_to_eosin,
    filter_hed_to_hematoxylin,
    filter_histogram_equalization,
    filter_hsd_to_rgb,
    filter_hsv_to_h,
    filter_hsv_to_s,
    filter_hsv_to_v,
    filter_invert,
    filter_local_equalization,
    filter_rgb_to_grayscale,
    filter_rgb_to_hed,
    filter_rgb_to_hsd,
    filter_rgb_to_hsv,
)
from he_preprocessing.masks import mask_percent  # noqa: F401
from he_preprocessing.masks.color import (  # noqa: F401
    filter_blue,
    filter_green,
    filter_green_channel,
    filter_grays,
    filter_red,
)
from he_preprocessing.masks.pens import (  # noqa: F401
    filter_blue_pen,
    filter_green_pen,
    filter_red_pen,
)
from he_preprocessing.masks.morphology import (  # noqa: F401
    filter_canny,
    filter_entropy,
    filter_hysteresis_threshold,
    filter_kmeans_segmentation,
    filter_otsu_threshold,
    filter_remove_small_holes,
    filter_remove_small_objects,
    filter_threshold,
    get_microtome_artifact,
)
from he_preprocessing.pipeline.filters import (
    apply_filters_to_image as _apply_filters_to_image,
)
from he_preprocessing.pipeline.filters import (  # noqa: F401
    apply_image_filters,
    apply_image_original_filters,
)
from he_preprocessing.tissue import (  # noqa: F401
    background_percent_otsu,
    bw_histogram,
    keep_tile,
    otsu_threshold,
    tissue_percent_otsu,
)
from he_preprocessing.utils.image import np_info
from he_preprocessing.utils.timer import Timer


def filter_rag_threshold(
    np_img, compactness=10, n_segments=800, threshold=9, debug=False
):
    """
    Use K-means segmentation to segment RGB image, build region adjacency graph based on the segments, combine similar regions based on threshold value, and then output these resulting region segments.
    Args:
      np_img: Binary image as a NumPy array.
      compactness: Color proximity versus space proximity factor.
      n_segments: The number of segments.
      threshold: Threshold value for combining regions.
      debug: Show debug info if True.
    Returns:
      NumPy array (uint8) representing 3-channel RGB image where each segment has been colored based on the average
      color for that segment (and similar segments have been combined).
    """
    if debug:
        t = Timer()
    labels = sk_segmentation.slic(
        np_img, compactness=compactness, n_segments=n_segments
    )
    g = sk_future.graph.rag_mean_color(np_img, labels)
    labels2 = sk_future.graph.cut_threshold(labels, g, threshold)
    result = sk_color.label2rgb(labels2, np_img, kind="avg")
    if debug:
        np_info(result, "RAG Threshold", t.elapsed(), debug=(debug))
    return result


def apply_filters_to_image(
    np_img,
    roi_f=None,
    slide=None,
    filters2apply=None,
    save=False,
    debug=False,
):
    """Return filtered pixels and the legacy empty info dictionary.

    ``save`` is an inert compatibility parameter for callers using ``save=False``.
    """
    pixels = _apply_filters_to_image(
        np_img, roi_f=roi_f, slide=slide, filters2apply=filters2apply, debug=debug
    )
    return pixels, {}
