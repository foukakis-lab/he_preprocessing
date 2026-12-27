"""Run independent items or filter RGB image files in input order."""

import logging
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from os import PathLike
from typing import Any, TypeVar

import numpy as np
from PIL import Image

from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.pipeline.filters import apply_filters_to_image

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=Hashable)
R = TypeVar("R")
_Path = str | PathLike[str]


@dataclass(frozen=True)
class BatchError:
    """The exception type name and message for a failing item.

    Attributes:
      type: Class name of the exception, for example `ValueError`.
      message: The exception as a string.
    """

    type: str
    message: str


def _batch_error(item: Hashable, error: Exception) -> BatchError:
    result = BatchError(type(error).__name__, str(error))
    logger.error("Batch item %r failed (%s): %s", item, result.type, result.message)
    return result


def _run_item(func: Callable[[T], R], item: T) -> R | BatchError:
    try:
        return func(item)
    except Exception as error:
        return _batch_error(item, error)


def run_batch(
    func: Callable[[T], R], items: Sequence[T], *, workers: int = 1
) -> dict[T, R | BatchError]:
    """Apply a function to unique, hashable items and keep their input order.

    An exception raised for one item does not stop the batch: the result of that item
    is a `BatchError`, and the error is logged. Exceptions that do not derive from
    `Exception`, such as KeyboardInterrupt, are not caught.

    With more than one worker, a worker process that crashes stops the pool: all items
    that are not finished, also those that did not cause the crash, get a `BatchError`
    of type `BrokenProcessPool`. Errors raised by `func` are logged in the worker
    process, so log handlers set up only in the main process may not receive them.

    Args:
      func: Function called with one item. With more than one worker, the function,
        the items and the results must be picklable (so no lambdas or local
        functions); what cannot be pickled gives a `BatchError`.
      items: The items. No two may be equal, because they are the keys of the result.
      workers: 1 runs the items one after another in the calling process. A larger
        number runs them in up to that many separate processes; a script then usually
        needs an `if __name__ == "__main__":` guard. Must be at least 1.
    Returns:
      Dict from each item to the value of `func`, or to a `BatchError`, in the order
      of `items`.
    Raises:
      ValueError: If two items are equal, or `workers` is below 1.
    """
    if len(set(items)) != len(items):
        raise ValueError("Batch items must have unique keys; duplicate input found")
    if workers == 1:
        return {item: _run_item(func, item) for item in items}

    results: dict[T, R | BatchError] = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending: dict[T, Future[R | BatchError] | BatchError] = {}
        for item in items:
            try:
                pending[item] = executor.submit(_run_item, func, item)
            except Exception as error:
                pending[item] = _batch_error(item, error)
        for item, outcome in pending.items():
            try:
                results[item] = (
                    outcome.result() if isinstance(outcome, Future) else outcome
                )
            except Exception as error:
                results[item] = _batch_error(item, error)
    return results


@dataclass(frozen=True)
class _ImageTask:
    path: _Path
    roi_path: _Path | None = field(compare=False, repr=False)
    slide: object = field(compare=False, repr=False)


def _filter_image(
    task: _ImageTask, filters2apply: FilterConfig | Mapping[str, Any]
) -> np.ndarray:
    with Image.open(task.path) as image:
        pixels = np.asarray(image.convert("RGB"))
    return apply_filters_to_image(
        pixels, roi_f=task.roi_path, slide=task.slide, filters2apply=filters2apply
    )


def filter_images(
    image_paths: Sequence[_Path],
    filters2apply: FilterConfig | Mapping[str, Any],
    *,
    roi_paths: Sequence[_Path | None] | None = None,
    slides: Sequence[object] | None = None,
    workers: int = 1,
) -> dict[_Path, np.ndarray | BatchError]:
    """Filter image files and return pixels or errors keyed by the original paths.

    Each image is opened with Pillow, converted to RGB and passed with its ROI mask
    file and slide id to `apply_filters_to_image`. An error for one image, such as a
    missing file, gives a `BatchError` for that path and does not stop the batch. A
    mapping for `filters2apply` is converted once, before any image is read.

    Args:
      image_paths: Paths of the image files, each only once.
      filters2apply: Filter settings for all images, see `apply_image_filters`. With
        more than one worker they must be picklable.
      roi_paths: One ROI mask path or None per image, in the same order. None for no
        masks at all.
      slides: One slide id per image, in the same order. None for no ids.
      workers: Number of worker processes, see `run_batch`.
    Returns:
      Dict from each path, as given, to the filtered image or a `BatchError`, in the
      order of `image_paths`.
    Raises:
      ValueError: If `roi_paths` or `slides` has another length than `image_paths`,
        `filters2apply` has missing or unknown keys, a path appears twice (also with
        another mask or slide id), or `workers` is below 1.
    """
    if roi_paths is not None and len(roi_paths) != len(image_paths):
        raise ValueError("roi_paths must match the length of image_paths")
    if slides is not None and len(slides) != len(image_paths):
        raise ValueError("slides must match the length of image_paths")

    if not isinstance(filters2apply, FilterConfig):
        filters2apply = FilterConfig.from_dict(filters2apply)

    tasks = [
        _ImageTask(path, roi_path, slide)
        for path, roi_path, slide in zip(
            image_paths,
            roi_paths if roi_paths is not None else [None] * len(image_paths),
            slides if slides is not None else [None] * len(image_paths),
            strict=True,
        )
    ]
    process_image = partial(_filter_image, filters2apply=filters2apply)
    return {
        task.path: result
        for task, result in run_batch(process_image, tasks, workers=workers).items()
    }
