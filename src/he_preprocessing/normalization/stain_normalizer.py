"""Stain normalization with optional dataset and slide CSV statistics."""

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from . import macenko, reinhard, vahadane

_Normalizer = macenko.Normalizer | reinhard.Normalizer | vahadane.Normalizer


class StainNormalizer:
    """Dispatch stain normalization to Macenko, Vahadane, or Reinhard."""

    def __init__(
        self,
        target: np.ndarray | None = None,
        luminosity: bool = True,
        method: str = "macenko",
        dataset_level_stain_csv: str | Path | None = None,
        slide_level_stain_csv: str | Path | None = None,
    ) -> None:
        self.normalizer: _Normalizer | None = None
        self.luminosity = luminosity
        self.dataset_level_stain_csv = dataset_level_stain_csv
        self.slide_level_stain_csv = slide_level_stain_csv
        self.dataset_maxC_reference: np.ndarray | None = None
        self.stain_matrix_reference: np.ndarray | None = None
        self.dataset_means_reference: np.ndarray | None = None
        self.dataset_stds_reference: np.ndarray | None = None
        self.target = target
        self.method = method

        if self.dataset_level_stain_csv is not None:
            dataset_df = pd.read_csv(self.dataset_level_stain_csv)
            if self.method == "macenko":
                dataset_maxC_reference = np.asarray(
                    dataset_df[
                        ["saturation_vector_0", "saturation_vector_1"]
                    ].to_numpy()[0],
                    dtype=float,
                ).reshape((1, 2))
                dataset_stain_matrix_reference = (
                    dataset_df[
                        [
                            "he_matrix_0",
                            "he_matrix_1",
                            "he_matrix_2",
                            "he_matrix_3",
                            "he_matrix_4",
                            "he_matrix_5",
                        ]
                    ]
                    .to_numpy()[0]
                    .reshape((2, 3))
                )
                self.dataset_maxC_reference = dataset_maxC_reference
                self.stain_matrix_reference = dataset_stain_matrix_reference
            elif self.method == "vahadane":
                self.stain_matrix_reference = (
                    dataset_df[
                        [
                            "stain_matrix_0",
                            "stain_matrix_1",
                            "stain_matrix_2",
                            "stain_matrix_3",
                            "stain_matrix_4",
                            "stain_matrix_5",
                        ]
                    ]
                    .to_numpy()[0]
                    .reshape((2, 3))
                )
            elif self.method == "reinhard":
                self.dataset_means_reference = dataset_df[
                    ["mean_0", "mean_1", "mean_2"]
                ].to_numpy()[0]
                self.dataset_stds_reference = dataset_df[
                    ["std_0", "std_1", "std_2"]
                ].to_numpy()[0]

        if self.method == "reinhard":
            self.normalizer = reinhard.Normalizer(
                standardize_brightness=self.luminosity,
                dataset_means=self.dataset_means_reference,
                dataset_stds=self.dataset_stds_reference,
            )
        elif self.method == "vahadane":
            self.normalizer = vahadane.Normalizer(
                standardize_brightness=self.luminosity,
                dataset_stain_matrix_reference=self.stain_matrix_reference,
            )
        elif self.method == "macenko":
            self.normalizer = macenko.Normalizer(
                standardize_brightness=self.luminosity,
                dataset_stain_matrix_reference=self.stain_matrix_reference,
                dataset_maxC_reference=self.dataset_maxC_reference,
            )

        if target is not None:
            self.fit(target)

    def fit(self, target: np.ndarray) -> None:
        """Fit the normalizer to a target RGB image."""
        normalizer = cast(_Normalizer, self.normalizer)
        normalizer.fit(target)

    def get_stain_vectors(
        self,
    ) -> tuple[np.ndarray | Sequence[float] | None, ...] | np.ndarray | None:
        """Return the reference stain vectors or LAB statistics."""
        normalizer = cast(_Normalizer, self.normalizer)
        return normalizer.get_stain_vectors()

    def transform(
        self,
        to_transform: np.ndarray,
        stain_method: str = "default",
        slide: object = None,
    ) -> np.ndarray:
        """Normalize an RGB image, optionally selecting a slide by ID.

        The stain_method argument is retained for compatibility and ignored.
        """
        slide_stain_matrix_reference = None
        slide_means = None
        slide_stds = None

        if self.slide_level_stain_csv is not None:
            dataset_df = pd.read_csv(self.slide_level_stain_csv)
            dataset_df["slide"] = dataset_df["slide"].astype(str)
            if slide is not None:
                dataset_df = dataset_df.loc[dataset_df["slide"] == str(slide)]
            else:
                dataset_df = dataset_df.iloc[0]

            if self.method == "macenko":
                slide_stain_matrix_reference = (
                    dataset_df[
                        [
                            "he_matrix_0",
                            "he_matrix_1",
                            "he_matrix_2",
                            "he_matrix_3",
                            "he_matrix_4",
                            "he_matrix_5",
                        ]
                    ]
                    .to_numpy()[0]
                    .reshape((2, 3))
                )
            elif self.method == "vahadane":
                slide_stain_matrix_reference = (
                    dataset_df[
                        [
                            "stain_matrix_0",
                            "stain_matrix_1",
                            "stain_matrix_2",
                            "stain_matrix_3",
                            "stain_matrix_4",
                            "stain_matrix_5",
                        ]
                    ]
                    .to_numpy()[0]
                    .reshape((2, 3))
                )
            elif self.method == "reinhard":
                slide_means = dataset_df[["mean_0", "mean_1", "mean_2"]].to_numpy()[0]
                slide_stds = dataset_df[["std_0", "std_1", "std_2"]].to_numpy()[0]

        # Normalize stain
        if self.method == "reinhard":
            normalizer = cast(reinhard.Normalizer, self.normalizer)
            return normalizer.transform(
                to_transform, slide_means=slide_means, slide_stds=slide_stds
            )
        stain_normalizer = cast(
            macenko.Normalizer | vahadane.Normalizer, self.normalizer
        )
        return stain_normalizer.transform(
            to_transform, slide_stain_matrix_reference=slide_stain_matrix_reference
        )
