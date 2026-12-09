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
    """The exception type name and message for a failing item."""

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
    """Apply a function to unique, hashable items and keep their input order."""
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

    A mapping for ``filters2apply`` is converted once, before any image is read,
    so missing or unknown keys raise ``ValueError`` for the whole batch.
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
