import numpy as np

from he_preprocessing.normalization import MacenkoNormalizer

# Values computed before, for example from many slides, instead of `fit`
normalizer = MacenkoNormalizer(
    dataset_maxC_reference=np.array([[1.2, 0.8]]),
    dataset_stain_matrix_reference=np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]]),
)
print(normalizer.target_stains().tolist())  # [[133, 126, 190], [237, 94, 228]]

# A tile without tissue is returned unchanged.
white = np.full((64, 64, 3), 255, np.uint8)
print(normalizer.transform(white) is white)  # True
