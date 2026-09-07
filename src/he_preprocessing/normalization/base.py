"""Shared protocol and reference-table loading for stain normalisers.

The pre-1.0 code had three ``Normalizer`` classes -- one per algorithm -- with
similar but not identical constructors and no common base, plus a fourth
``StainNormalizer`` facade that inspected ``self.method`` strings to decide
which one to build and which CSV columns to read. Here every normaliser
implements :class:`StainNormalizer`, and :func:`load_reference` centralises
the "read a row of a stain-reference CSV into a stain matrix" logic that was
previously duplicated three times (once per stain method) in both the
dataset-level and slide-level branches of the old facade.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover
    from pathlib import Path

    from he_preprocessing._typing import RGBImage

__all__ = ["StainNormalizer", "load_reference_row"]


@runtime_checkable
class StainNormalizer(Protocol):
    """Common interface implemented by every stain-normalisation estimator.

    See :class:`he_preprocessing.normalization.macenko.MacenkoNormalizer`,
    :class:`he_preprocessing.normalization.vahadane.VahadaneNormalizer` and
    :class:`he_preprocessing.normalization.reinhard.ReinhardNormalizer`.
    """

    def fit(self, target: RGBImage) -> None:
        """Estimate this normaliser's reference stain profile from a target image."""
        ...

    def transform(self, image: RGBImage) -> RGBImage:
        """Re-render ``image`` in the fitted reference stain profile."""
        ...


def load_reference_row(
    csv_path: str | Path, columns: list[str], *, slide: str | None = None
) -> tuple[float, ...]:
    """Read one row of numeric reference values from a stain-reference table.

    Ports the row-selection logic duplicated across the pre-1.0
    ``StainNormalizer.__init__`` (dataset-level references) and
    ``StainNormalizer.transform`` (slide-level references): a CSV with one row
    per slide (or one row total, for a dataset-level reference), selected by
    an optional ``slide`` column match, with the requested columns returned in
    order.

    Args:
        csv_path: Path to the reference CSV. Requires the ``tables`` extra
            (``pandas``).
        columns: Column names to extract, in the order the caller wants them.
        slide: If given, the row where the ``"slide"`` column (compared as a
            string) equals this value. If ``None``, the CSV's first row.

    Returns:
        The requested values from the selected row, as a tuple of ``float``.

    Raises:
        MissingDependencyError: If ``pandas`` is not installed.
        StainReferenceError: If the CSV has no matching row, or is missing a
            requested column.
    """
    from he_preprocessing._optional import require_module
    from he_preprocessing.exceptions import StainReferenceError

    pd = require_module("pandas")
    table = pd.read_csv(csv_path)

    if slide is not None:
        if "slide" not in table.columns:
            msg = f"{csv_path} has no 'slide' column to select slide={slide!r} by"
            raise StainReferenceError(msg)
        table = table.loc[table["slide"].astype(str) == str(slide)]
        if table.empty:
            msg = f"{csv_path} has no row for slide={slide!r}"
            raise StainReferenceError(msg)

    if table.empty:
        msg = f"{csv_path} is empty"
        raise StainReferenceError(msg)

    missing = [c for c in columns if c not in table.columns]
    if missing:
        msg = f"{csv_path} is missing column(s) {missing}"
        raise StainReferenceError(msg)

    return tuple(float(v) for v in table.iloc[0][columns])
