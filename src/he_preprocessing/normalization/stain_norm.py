# Normalize staining
import numpy as np
import pandas as pd
import os
from he_preprocessing.normalization import (
    vahadane as stainNorm_Vahadane,
    macenko as stainNorm_Macenko,
    reinhard as stainNorm_Reinhard,
)


class StainNormalizer:
    def __init__(
        self,
        target=None,
        luminosity=True,
        method="macenko",
        dataset_level_stain_csv=None,
        slide_level_stain_csv=None,
    ):
        """
        Normalize the staining of H&E histology slides.

        This function normalizes the staining of H&E histology slides.

        Args:
        target: Reference image with target staining.
        luminosity: Luminosity normalization.
        method: 'macenko', 'vahadane', 'reinhard'

        Returns:
        Normalized (transformed) image.
        """
        self.normalizer = None
        self.luminosity = luminosity
        self.dataset_level_stain_csv = dataset_level_stain_csv
        self.slide_level_stain_csv = slide_level_stain_csv
        self.dataset_maxC_reference = None
        self.stain_matrix_reference = None
        self.dataset_means_reference = None
        self.dataset_stds_reference = None
        self.target = target
        self.method = method

        if self.dataset_level_stain_csv is not None:
            dataset_df = pd.read_csv(self.dataset_level_stain_csv)
            if self.method == "macenko":
                dataset_maxC_reference = np.fromstring(
                    dataset_df[
                        ["saturation_vector_0", "saturation_vector_1"]
                    ].to_numpy()[0]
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
            self.normalizer = stainNorm_Reinhard.Normalizer(
                standardize_brightness=self.luminosity,
                dataset_means=self.dataset_means_reference,
                dataset_stds=self.dataset_stds_reference,
            )
        elif self.method == "vahadane":
            self.normalizer = stainNorm_Vahadane.Normalizer(
                standardize_brightness=self.luminosity,
                dataset_stain_matrix_reference=self.stain_matrix_reference,
            )
        elif self.method == "macenko":
            self.normalizer = stainNorm_Macenko.Normalizer(
                standardize_brightness=self.luminosity,
                dataset_stain_matrix_reference=self.stain_matrix_reference,
                dataset_maxC_reference=self.dataset_maxC_reference,
            )

        if target is not None:
            self.fit(target)

    def fit(self, target):
        self.normalizer.fit(target)

    def get_stain_vectors(self):
        """
        Get the target estimated stain vector.
        Args:
            I: image numpy array
        Returns:
            np.ndarray
        """
        return self.normalizer.get_stain_vectors()

    def transform(
        self,
        to_transform,
        stain_method="default",
        slide=None,
    ):
        """
        Normalize the staining of H&E histology slides.

        This function normalizes the staining of H&E histology slides.

        Args:
        to_transform: Image to be transformed.
        stain_method: Ignored. Retained for compatibility.

        Returns:
        Normalized (transformed) image.
        """
        slide_stain_matrix_reference = None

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
            transformed = self.normalizer.transform(
                to_transform, slide_means=slide_means, slide_stds=slide_stds
            )
        else:
            transformed = self.normalizer.transform(
                to_transform, slide_stain_matrix_reference=slide_stain_matrix_reference
            )

        return transformed
