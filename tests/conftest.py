"""Shared pytest setup. Markers are registered in pyproject.toml."""

from typing import Any


def pytest_terminal_summary(terminalreporter: Any) -> None:
    """The real-slide summary table (empty unless reference_real tests ran)."""
    from reftools import real

    if real.ROWS:
        terminalreporter.section("real-slide comparison")
        for line in real.table(real.ROWS):
            terminalreporter.write_line(line)
