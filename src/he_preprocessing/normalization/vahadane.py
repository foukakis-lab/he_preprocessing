"""Vahadane stain normalisation via sparse non-negative dictionary learning.

Reference:
    A. Vahadane et al., "Structure-Preserving Color Normalization and Sparse
    Stain Separation for Histological Images", IEEE TMI 35(8), 2016.
    https://doi.org/10.1109/TMI.2016.2529665

Ports ``stainNorm_Vahadane.py``. The pre-1.0 implementation depended on
`spams <https://thoth.inrialpes.fr/people/mairal/spams/>`_ for both the
dictionary-learning stain-matrix estimate and the non-negative lasso
concentration solve. ``spams`` is unmaintained and does not build against
current Python/numpy; both steps are replaced with scikit-learn
equivalents -- :class:`sklearn.decomposition.DictionaryLearning` here, and the
``"nnls"`` closed-form solver of
:func:`he_preprocessing.normalization.od.unmix_concentrations` (numerically
exact for two stains, see that function's docstring) for concentrations.
Results are close to, but not bit-identical with, the ``spams``-based original.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from he_preprocessing.exceptions import StainEstimationError
from he_preprocessing.normalization.od import (
    normalize_rows,
    not_white_mask,
    od_to_rgb,
    rgb_to_od,
    standardize_brightness,
    unmix_concentrations,
)
from he_preprocessing.validation import require_rgb_uint8

if TYPE_CHECKING:  # pragma: no cover
    from he_preprocessing._typing import RGBImage, StainMatrix

__all__ = ["VahadaneNormalizer", "estimate_stain_matrix"]

_N_STAINS = 2


def estimate_stain_matrix(
    image: RGBImage,
    white_threshold: float = 0.8,
    regularizer: float = 0.1,
    *,
    random_state: int | None = 0,
) -> StainMatrix:
    """Estimate a 2-atom non-negative sparse stain dictionary.

    Restricts the fit to non-white pixels
    (:func:`~he_preprocessing.normalization.od.not_white_mask`), then learns a
    2-atom dictionary ``D`` such that ``OD^T ~ D^T @ codes``
    with sparse, non-negative codes -- the sparse-NMF formulation of Vahadane
    et al., solved here with :class:`sklearn.decomposition.DictionaryLearning`
    (coordinate-descent lasso updates, non-negative dictionary and codes).

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB image.
        white_threshold: Passed to
            :func:`~he_preprocessing.normalization.od.not_white_mask`.
        regularizer: L1 sparsity weight for the dictionary-learning codes.
        random_state: Seed for the dictionary-learning initialisation, for
            reproducibility. ``None`` uses NumPy's global state.

    Returns:
        A ``(2, 3)`` row-normalised stain matrix; row 0 haematoxylin, row 1 eosin
        (ordered by which atom has the larger red-channel component, matching
        the pre-1.0 convention).

    Raises:
        ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
        StainEstimationError: If fewer than 2 pixels pass the white-pixel mask.
    """
    from sklearn.decomposition import DictionaryLearning

    require_rgb_uint8(image)
    mask = not_white_mask(image, threshold=white_threshold).reshape(-1)
    optical_density = rgb_to_od(image).reshape(-1, 3)[mask]
    if optical_density.shape[0] < _N_STAINS:
        msg = (
            f"Only {optical_density.shape[0]} non-white pixel(s) found "
            f"(white_threshold={white_threshold}); cannot estimate a stain matrix."
        )
        raise StainEstimationError(msg)

    learner = DictionaryLearning(
        n_components=_N_STAINS,
        alpha=regularizer,
        positive_dict=True,
        positive_code=True,
        fit_algorithm="cd",
        transform_algorithm="lasso_cd",
        transform_alpha=regularizer,
        random_state=random_state,
    )
    learner.fit(optical_density)
    dictionary = learner.components_  # (2, 3), non-negative by construction

    if dictionary[0, 0] < dictionary[1, 0]:
        dictionary = dictionary[[1, 0], :]
    return normalize_rows(dictionary)


class VahadaneNormalizer:
    """Stain normaliser using Vahadane et al.'s sparse non-negative stain estimate.

    Implements :class:`he_preprocessing.normalization.base.StainNormalizer`.

    Attributes:
        standardize_luminosity: Whether :meth:`fit` and :meth:`transform`
            first standardise brightness.
        stain_matrix: The fitted ``(2, 3)`` reference stain matrix.
    """

    def __init__(
        self,
        *,
        standardize_luminosity: bool = True,
        stain_matrix: StainMatrix | None = None,
    ) -> None:
        """Construct a normaliser, optionally with a pre-computed reference.

        Args:
            standardize_luminosity: See the attribute of the same name.
            stain_matrix: A pre-computed ``(2, 3)`` reference stain matrix. If
                given, :meth:`fit` uses it as-is instead of re-estimating.
        """
        self.standardize_luminosity = standardize_luminosity
        self.stain_matrix = stain_matrix

    def fit(self, target: RGBImage) -> None:
        """Estimate the reference stain matrix from a target image.

        A no-op if ``stain_matrix`` was already provided at construction.

        Args:
            target: An ``(H, W, 3)`` ``uint8`` RGB image with representative staining.

        Raises:
            ImageFormatError: If ``target`` is not ``(H, W, 3)`` ``uint8``.
            StainEstimationError: If stain estimation fails on ``target``.
        """
        require_rgb_uint8(target)
        if self.stain_matrix is not None:
            return
        if self.standardize_luminosity:
            target, _ = standardize_brightness(target)
        self.stain_matrix = estimate_stain_matrix(target)

    def transform(
        self, image: RGBImage, *, stain_matrix_source: StainMatrix | None = None
    ) -> RGBImage:
        """Re-render an image in the fitted reference stain profile.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image to normalise.
            stain_matrix_source: A pre-computed stain matrix for ``image``
                itself, used instead of re-estimating it from ``image``.

        Returns:
            An ``(H, W, 3)`` ``uint8`` normalised RGB image.

        Raises:
            ImageFormatError: If ``image`` is not ``(H, W, 3)`` ``uint8``.
            RuntimeError: If :meth:`fit` has not been called.
            StainEstimationError: If stain estimation fails on ``image``
                (and ``stain_matrix_source`` was not given).
        """
        require_rgb_uint8(image)
        if self.stain_matrix is None:
            msg = "VahadaneNormalizer.transform() called before fit()"
            raise RuntimeError(msg)

        if self.standardize_luminosity:
            image, _ = standardize_brightness(image)

        source_matrix = (
            stain_matrix_source
            if stain_matrix_source is not None
            else estimate_stain_matrix(image)
        )
        concentrations = unmix_concentrations(image, source_matrix, solver="nnls")
        optical_density = (concentrations @ self.stain_matrix).reshape(image.shape)
        return od_to_rgb(optical_density)
