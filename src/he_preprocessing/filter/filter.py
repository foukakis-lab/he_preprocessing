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
import multiprocessing
import os
from pathlib import Path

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
from he_preprocessing.constants import (
    IMAGE_EXT,
    THUMBNAIL_EXT,
    THUMBNAIL_SIZE,
    bcolors,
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
from he_preprocessing.utils import image as ut_image
from he_preprocessing.utils.image import (
    np_info,
    pil_to_np,
    save_img,
    save_thumbnail,
)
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
    save=True,
    output_dir=None,
    output_dir_filters=None,
    output_roi_dir=None,
    thumbnail_dir=None,
    image_name=None,
    image_ext=IMAGE_EXT,
    save_each_filter=False,
    display=False,
    debug=False,
):
    """
    Filter an image and optionally save the final outputs.
    Args:
      np_img: Image as NumPy array.
      roi_f: ROI mask filepath.
      slide: corresponding slide name.
      filters2apply: Dictionary of filters to apply. If None, the default filters will be applied.
      save: If True, save filtered images.
      output_dir: Output directory to save image.
      output_roi_dir: Output directory to save roi mask.
      thumbnail_dir: Output directory to save thumbnail.
      image_name: Image file name.
      image_ext: Extension to save image.
      output_dir_filters, save_each_filter, display: Accepted for legacy callers.
      debug: Show debug info if True.
    Returns:
      The filtered image as a NumPy array and an empty dictionary.
    """
    if debug:
        t = Timer()
    if image_name is not None:
        print("Processing image %s" % image_name)
    else:
        image_name = "no_name"

    info = dict()

    if save and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if type(np_img) is not np.ndarray:
        np_img = pil_to_np(np_img)

    np_roi = ut_image.open_image_np(roi_f) if roi_f is not None else None
    if np_roi is not None and type(np_roi) is not np.ndarray:
        np_roi = pil_to_np(np_roi)

    np_orig = np_img

    if save:
        result_path = os.path.join(output_dir, image_name + "." + image_ext)

    filtered_np_img = apply_image_filters(
        np_orig,
        roi_mask=np_roi,
        filters2apply=filters2apply,
        slide=slide,
        debug=debug,
    )

    if save:
        if debug:
            t1 = Timer()
        save_img(filtered_np_img, result_path)
        if output_roi_dir is not None:
            Path(output_roi_dir).mkdir(parents=True, exist_ok=True)
            roi_result_path = os.path.join(
                output_roi_dir, image_name + "_mask." + image_ext
            )
            os.symlink(roi_f, roi_result_path)
        if debug:
            print(
                "%-20s | Time: %-14s  Name: %s"
                % ("Save Image", str(t1.elapsed()), result_path)
            )

        if thumbnail_dir is not None:
            if debug:
                t1 = Timer()
            thumbnail_path = os.path.join(
                thumbnail_dir, image_name + "." + THUMBNAIL_EXT
            )
            save_thumbnail(filtered_np_img, THUMBNAIL_SIZE, thumbnail_path)
            if debug:
                print(
                    "%-20s | Time: %-14s  Name: %s"
                    % ("Save Thumbnail", str(t1.elapsed()), thumbnail_path)
                )

    if debug:
        print("Image %s processing time: %s\n" % (image_name, str(t.elapsed())))
        np_info(
            filtered_np_img,
            "Apply filters to image",
            t.elapsed(),
            debug=(debug),
        )
    return filtered_np_img, info


def apply_filters_to_image_list(
    image_list,
    filters2apply,
    save,
    display,
    slide_list=None,
    roi_list=None,
    output_dir=None,
    output_roi_path_list=None,
    save_each_filter=False,
    config=None,
    debug=False,
):
    """
    Apply filters to a list of images.
    Args:
      image_list: Tuple containing image filenames.
      filters2apply: Dictionary of filters to apply. If None, the default filters will be applied.
      save: If True, save filtered images.
      display: If True, display filtered images to screen.
      roi_list: Tuple containing roi mask filenames.
      output_dir: Output directory to save images.
      output_roi_path_list: Output directory to save roi mask.
      save_each_filter: If True, save each filtered image.
      debug: Show debug info if True.
    Returns:
      Tuple consisting of 1) a list of image numbers, and 2) a dictionary of image filter information.
    """
    html_page_info = dict()
    if roi_list is None:
        roi_list = [None for i in range(len(image_list))]

    if slide_list is None:
        slide_list = [None for i in range(len(image_list))]

    if output_roi_path_list is None:
        output_roi_path_list = [None for i in range(len(image_list))]

    if type(output_dir) is not list:
        output_dir = [output_dir for i in range(len(image_list))]
    elif len(output_dir) != len(image_list):
        print(
            "Output dir list is not the same length as input image list. Using FILTER_DIR as default."
        )
        output_dir = [output_dir for i in range(len(image_list))]

    for idx, (image_f, output_f, roi_f, slide, output_roi_f) in enumerate(
        zip(image_list, output_dir, roi_list, slide_list, output_roi_path_list)
    ):
        # try:
        np_img = ut_image.open_image_np(image_f)
        image_name = os.path.splitext(os.path.basename(image_f))[0]
        _, info = apply_filters_to_image(
            np_img,
            roi_f=roi_f,
            slide=slide,
            filters2apply=filters2apply,
            image_name=image_name,
            output_dir=output_f,
            output_roi_dir=output_roi_f,
            save=save,
            save_each_filter=save_each_filter,
            display=display,
            debug=debug,
        )
        if info:
            html_page_info.update(info)
        if (
            multiprocessing.current_process() == 0
            and idx % 500 == 0
            and config is not None
        ):
            from my_utils.chat import send_noti_to_telegram

            send_noti_to_telegram(
                f"Preprocessed 500 images finished",
                TELEGRAM_TOKEN=config.telegram.token,
                TELEGRAM_CHAT_ID=config.telegram.chat_id,
            )
        # except Exception as e:
        #     print(f"{bcolors.WARNING}Error: Exception occurred for image `{image_f}`: {e}{bcolors.ENDC}")

    return image_list, html_page_info


def apply_function_to_image_list(
    func,
    image_list,
    output_path_list,
    slide_list=None,
    roi_list=None,
    output_roi_path_list=None,
    debug=False,
):
    """
    Apply filters to a list of images.
    Args:
      func: Function to apply to each image.
      image_list: Tuple containing input image filepath.
      output_path_list: Specify a list of output files. One-one correspondence with image_list.
      roi_list: Tuple containing roi mask filenames.
      output_roi_path_list: Output directory for roi masks.
      debug: Show debug info if True.
    Returns:
      Dictionary containing the return object of the function for each input path.
    """
    results = dict()

    if slide_list is None:
        slide_list = [None for i in range(len(image_list))]

    if roi_list is None or roi_list is False:
        roi_list = [None]

    if len(roi_list) != len(image_list):
        roi_list = [None for i in range(len(image_list))]

    if output_roi_path_list is None or output_roi_path_list is False:
        output_roi_path_list = [None]

    if output_roi_path_list is None or len(output_roi_path_list) != len(image_list):
        output_roi_path_list = [None for i in range(len(image_list))]

    for image_f, output_f, slide, roi_f, output_roi_f in zip(
        image_list, output_path_list, slide_list, roi_list, output_roi_path_list
    ):
        try:
            results[image_f] = func(
                image_f, output_f, slide, roi_f, output_roi_f, debug=debug
            )
        except Exception as e:
            print(
                f"{bcolors.WARNING}Error: Exception occurred for image `{image_f}`: {e}{bcolors.ENDC}"
            )
    return results


def singleprocess_apply_function(
    func,
    image_list,
    output_path_list,
    roi_list=None,
    output_roi_path_list=None,
    filters2apply=None,
    save=True,
    save_each_filter=False,
    display=False,
    debug=False,
):
    """
    Apply a given function to all images using multiple processes (one process per core).
    Args:
      func: Function to apply to each image.
      image_list: Specify a list of image files.
      output_path_list: Specify a list of output files. One-one correspondence with image_list.
      roi_list: Tuple containing roi mask filenames.
      output_roi_path_list: Specify a list of output roi files. One-one correspondence with roi_list.
      filters2apply: Dictionary of filters to apply. If None, the default filters will be applied.
      save: If True, save filtered images.
      save_each_filter: If True, save each filtered image.
      display: If True, display filtered images to screen (multiprocessed display not recommended).
      debug: Show debug info if True.
    """
    t = Timer()
    print("Applying filters to images\n")

    if func == "filters":
        apply_filters_to_image_list(
            image_list,
            filters2apply,
            save,
            display,
            roi_list,
            output_path_list,
            output_roi_path_list,
            save_each_filter,
            debug,
        )
    else:
        apply_function_to_image_list(
            func, image_list, output_path_list, roi_list, output_roi_path_list, debug
        )

    time_elapsed = t.elapsed()
    print("Time to apply function `%s` to all images: %s\n" % func, str(time_elapsed))
    return time_elapsed


def multiprocess_apply_function(
    func,
    image_list,
    output_path_list,
    slide_list=None,
    roi_list=None,
    output_roi_path_list=None,
    filters2apply=None,
    thread_multiplication=1,
    save=True,
    save_each_filter=False,
    display=False,
    config=None,
    debug=False,
):
    """
    Apply a given function to all images using multiple processes (one process per core).
    Args:
      func: Function to apply to each image.
      image_list: Specify a list of image files.
      output_path_list: Specify a list of output files. One-one correspondence with image_list.
      roi_list: Tuple containing roi mask filenames.
      output_roi_path_list: Specify a list of output roi files. One-one correspondence with roi_list.
      filters2apply: Dictionary of filters to apply. If None, the default filters will be applied.
      save: If True, save filtered images.
      save_each_filter: If True, save each filtered image.
      display: If True, display filtered images to screen (multiprocessed display not recommended).
      debug: Show debug info if True.
    """
    timer = Timer()
    print("Applying function {} to images (multiprocess)\n".format(func))

    # how many processes to use
    num_processes = multiprocessing.cpu_count() * thread_multiplication
    pool = multiprocessing.Pool(num_processes)

    num_images = len(image_list)
    if num_processes > num_images:
        num_processes = num_images
    images_per_process = num_images / num_processes

    include_rois = True
    if roi_list is None or len(roi_list) != num_images:
        include_rois = False
        roi_list = [None for i in range(num_images)]

    if output_roi_path_list is None or len(output_roi_path_list) != num_images:
        output_roi_path_list = [None for i in range(num_images)]

    if slide_list is None or len(slide_list) != num_images:
        slide_list = [None for i in range(num_images)]

    print("Number of processes: " + str(num_processes))
    print("Number of images: " + str(num_images))

    tasks = []
    for num_process in range(1, num_processes + 1):
        start_index = (num_process - 1) * images_per_process + 1
        end_index = num_process * images_per_process
        start_index = int(start_index)
        end_index = int(end_index)
        input_sublist = image_list[start_index - 1 : end_index]
        output_sublist = output_path_list[start_index - 1 : end_index]
        slide_sublist = slide_list[start_index - 1 : end_index]
        roi_sublist = roi_list[start_index - 1 : end_index]
        output_roi_sublist = output_roi_path_list[start_index - 1 : end_index]
        if func == "filters":
            tasks.append(
                (
                    input_sublist,
                    filters2apply,
                    save,
                    display,
                    slide_sublist,
                    roi_sublist,
                    output_sublist,
                    output_roi_sublist,
                    save_each_filter,
                    config,
                    debug,
                )
            )
        else:
            if include_rois:
                tasks.append(
                    (
                        func,
                        input_sublist,
                        output_sublist,
                        slide_sublist,
                        roi_sublist,
                        output_roi_sublist,
                        config,
                        debug,
                    )
                )
            else:
                tasks.append((func, input_sublist, output_sublist, debug))
        print(
            "Task #"
            + str(num_process)
            + ": Process  "
            + str(len(input_sublist))
            + " images"
        )

    # start tasks
    results = []
    for t in tasks:
        if func == "filters":
            results.append(pool.apply_async(apply_filters_to_image_list, t))
        else:
            results.append(pool.apply_async(apply_function_to_image_list, t))

    for result in results:
        result.wait()

    time_elapsed = timer.elapsed()
    print(
        "Time to apply function to all images (multiprocess): %s\n" % str(time_elapsed)
    )
    return time_elapsed
