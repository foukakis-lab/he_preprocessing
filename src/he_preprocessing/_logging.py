"""Internal logging helpers.

Library code must never ``print``. Diagnostics go to the ``he_preprocessing``
logger, which by default has a :class:`logging.NullHandler` attached so that
importing this package cannot change an application's logging behaviour.
Applications opt in with :func:`enable_logging`, or with their own
``logging.basicConfig``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable

__all__ = ["ROOT_LOGGER_NAME", "enable_logging", "get_logger", "log_timing"]

ROOT_LOGGER_NAME = "he_preprocessing"

logging.getLogger(ROOT_LOGGER_NAME).addHandler(logging.NullHandler())


def get_logger(name: str) -> logging.Logger:
    """Return the package logger for a module.

    Args:
        name: Normally the calling module's ``__name__``.

    Returns:
        A logger below the ``he_preprocessing`` root.
    """
    if name == ROOT_LOGGER_NAME or name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def enable_logging(level: int | str = logging.INFO) -> None:
    """Attach a plain stderr handler to the package logger.

    A convenience for scripts and notebooks. Applications that configure
    logging themselves should not call this.

    Args:
        level: Minimum level to emit, as a :mod:`logging` level or its name.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.NullHandler)
        for h in logger.handlers
    ):
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(level)


def log_timing(logger: logging.Logger, label: str) -> Callable[[], None]:
    """Return a callable that logs the elapsed time since this call at DEBUG level.

    Replaces the old ``debug=True`` parameters: timing is a logging concern, not
    part of a function's signature.

    Args:
        logger: Logger to emit to.
        label: Short description of the operation being timed.

    Returns:
        A zero-argument callable that logs ``label`` and the elapsed seconds.

    Example:
        >>> import logging
        >>> done = log_timing(logging.getLogger("demo"), "rgb_to_gray")
        >>> done()
    """
    import time

    start = time.perf_counter()

    def done() -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("%s took %.4f s", label, time.perf_counter() - start)

    return done
