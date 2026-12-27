import numpy as np

from he_preprocessing.normalization import create_normalizer, load_normalizer

rng = np.random.default_rng(0)
stains = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])  # one per row
amounts = rng.uniform(0.1, 1.2, (64, 64, 2))
reference = (255 * np.exp(-amounts @ stains)).astype(np.uint8)

normalizer = create_normalizer("macenko").fit(reference)
normalizer.save("reference.npz")

restored = load_normalizer("reference.npz")
print(type(restored).__name__)  # MacenkoNormalizer
same = restored.transform(reference) == normalizer.transform(reference)
print(same.all())  # True
