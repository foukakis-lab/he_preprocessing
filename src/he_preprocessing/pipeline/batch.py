"""Batch execution of a per-image function over a directory, in parallel.

Ports the ``apply_filters_to_image_list``/``apply_function_to_image_list``/
``singleprocess_apply_function``/``multiprocess_apply_function`` family from
``filter.filter``. The pre-1.0 batch driver used the stdlib ``multiprocessing``
module with functions pickled via ``dill`` (so closures could cross process
boundaries) and reported completion through a hardcoded Telegram bot call
(``my_utils.chat.send_noti_to_telegram``, an unpublished private dependency
that made the whole module unimportable without it). This uses
:class:`concurrent.futures.ProcessPoolExecutor` (top-level, non-closure
callables only -- the standard, portable way to run work across processes)
and reports progress through a plain callback, so applications wire up their
own notifications (Telegram, Slack, a progress bar, nothing) instead of the
library assuming one.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from he_preprocessing._logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Iterable

_LOG = get_logger(__name__)

__all__ = ["ProgressCallback", "process_directory"]

_DEFAULT_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


class ProgressCallback(Protocol):
    """Called after each file is processed, successfully or not."""

    def __call__(
        self, path: Path, index: int, total: int, error: BaseException | None
    ) -> None:
        """Report progress.

        Args:
            path: The file that was just processed.
            index: 1-based position of this file in the batch.
            total: Total number of files in the batch.
            error: The exception raised while processing ``path``, or ``None``
                on success.
        """


def _log_progress(
    path: Path, index: int, total: int, error: BaseException | None
) -> None:
    if error is not None:
        _LOG.error("[%d/%d] %s failed: %s", index, total, path, error)
    else:
        _LOG.info("[%d/%d] %s done", index, total, path)


def process_directory(
    process_one: Callable[[Path], None],
    input_dir: str | Path,
    *,
    extensions: Iterable[str] = _DEFAULT_EXTENSIONS,
    max_workers: int | None = None,
    on_progress: ProgressCallback = _log_progress,
) -> dict[Path, BaseException]:
    """Run ``process_one`` over every matching file in a directory, in parallel.

    Args:
        process_one: A top-level (picklable) function taking one file path and
            performing whatever work is needed (read, transform, save) as a
            side effect. It must not be a closure or lambda when
            ``max_workers != 1``, since :class:`~concurrent.futures.ProcessPoolExecutor`
            can only pickle top-level callables.
        input_dir: Directory to scan (non-recursively) for input files.
        extensions: Case-insensitive file extensions to include.
        max_workers: Worker process count. ``None`` uses
            :class:`~concurrent.futures.ProcessPoolExecutor`'s default (the
            CPU count). Pass ``1`` to run sequentially in this process --
            required if ``process_one`` is a closure or otherwise unpicklable.
        on_progress: Called after each file completes or fails. Defaults to
            logging at INFO/ERROR.

    Returns:
        A mapping from file path to the exception it raised, for every file
        that failed. Empty if every file succeeded.

    Raises:
        FileNotFoundError: If ``input_dir`` does not exist.
    """
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        msg = f"{input_dir} is not a directory"
        raise FileNotFoundError(msg)

    extensions_lower = {ext.lower() for ext in extensions}
    files = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in extensions_lower
    )
    total = len(files)
    _LOG.info("Processing %d file(s) from %s", total, input_dir)

    errors: dict[Path, BaseException] = {}

    if max_workers == 1:
        for index, path in enumerate(files, start=1):
            try:
                process_one(path)
            except Exception as exc:  # noqa: BLE001
                errors[path] = exc
                on_progress(path, index, total, exc)
            else:
                on_progress(path, index, total, None)
        return errors

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_one, path): path for path in files}
        for index, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            error = future.exception()
            if error is not None:
                errors[path] = error
            on_progress(path, index, total, error)

    return errors
