"""Unit tests for sequential and process-based batch execution."""

import logging
import os
from concurrent.futures import Future
from unittest.mock import MagicMock

import pytest

from he_preprocessing.pipeline.runner import BatchError, run_batch


def _process_item(value):
    if value == 0:
        raise ValueError("zero is invalid")
    return value * value, os.getpid()


@pytest.mark.parametrize("workers", [1, 2])
def test_run_batch_preserves_order_and_reports_item_failure(workers):
    items = [3, 0, 2]
    result = run_batch(_process_item, items, workers=workers)

    assert list(result) == items
    assert result[0] == BatchError("ValueError", "zero is invalid")
    for item in (3, 2):
        square, pid = result[item]
        assert square == item * item
        assert (pid == os.getpid()) == (workers == 1)


def test_run_batch_logs_failing_item(caplog):
    with caplog.at_level(logging.ERROR):
        run_batch(_process_item, [0])

    assert "Batch item 0 failed (ValueError): zero is invalid" in caplog.messages


def test_run_batch_retains_results_when_submission_fails(monkeypatch, caplog):
    first = Future()
    first.set_result(9)
    last = Future()
    last.set_result(4)
    executor = MagicMock()
    executor.__enter__.return_value = executor
    executor.submit.side_effect = [first, RuntimeError("submission failed"), last]
    monkeypatch.setattr(
        "he_preprocessing.pipeline.runner.ProcessPoolExecutor",
        lambda *, max_workers: executor,
    )

    result = run_batch(_process_item, [3, 0, 2], workers=2)

    assert list(result) == [3, 0, 2]
    assert result == {3: 9, 0: BatchError("RuntimeError", "submission failed"), 2: 4}
    assert "Batch item 0 failed (RuntimeError): submission failed" in caplog.messages
