import numpy as np

from he_preprocessing.normalization import create_normalizer

# Two small images with hematoxylin and eosin, the second one paler
rng = np.random.default_rng(0)
stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])  # one per row
amounts = rng.uniform(0.1, 1.2, (64, 64, 2))
reference = (255 * np.exp(-amounts @ stains)).astype(np.uint8)
tile = (255 * np.exp(-0.6 * amounts @ stains)).astype(np.uint8)

for method in ["macenko", "reinhard", "vahadane"]:
    normalizer = create_normalizer(method).fit(reference)
    normalized = normalizer.transform(tile)
    print(method, normalized.shape, normalized.dtype)
# macenko (64, 64, 3) uint8
# reinhard (64, 64, 3) uint8
# vahadane (64, 64, 3) uint8
