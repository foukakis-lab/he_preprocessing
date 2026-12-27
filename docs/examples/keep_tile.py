import numpy as np

from he_preprocessing.tissue import keep_tile

rng = np.random.default_rng(0)
tissue = rng.integers(60, 200, (128, 128, 3), dtype=np.uint8)
empty = np.full((128, 128, 3), 255, np.uint8)

print(keep_tile(tissue, 128, tissue_threshold=0.5))  # True
print(keep_tile(empty, 128, tissue_threshold=0.5))  # False
print(keep_tile(tissue[:100], 128, tissue_threshold=0.5))  # False
print(keep_tile(tissue[:100], 128, tissue_threshold=0.5, pad=True))  # True
