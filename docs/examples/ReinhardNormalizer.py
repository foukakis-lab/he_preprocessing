import numpy as np

from he_preprocessing.normalization import ReinhardNormalizer

rng = np.random.default_rng(0)
tile = rng.integers(100, 200, (64, 64, 3), dtype=np.uint8)

# The mean and the spread of L, a and b that the tile should get
normalizer = ReinhardNormalizer(
    luminosity=False, dataset_means=[70, 15, -10], dataset_stds=[8, 5, 4]
)
means, stds = ReinhardNormalizer(luminosity=False).fit(tile).stain_vectors
print(np.abs(means - [70, 15, -10]).max() > 5)  # True
means, stds = (
    ReinhardNormalizer(luminosity=False).fit(normalizer.transform(tile)).stain_vectors
)
print(np.abs(means - [70, 15, -10]).max() < 1)  # True
