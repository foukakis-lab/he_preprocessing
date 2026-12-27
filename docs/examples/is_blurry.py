import cv2
import numpy as np

from he_preprocessing.tissue import is_blurry

rng = np.random.default_rng(0)
sharp = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
blurred = cv2.GaussianBlur(sharp, (0, 0), 5)

# A good threshold depends on your images.
print(is_blurry(sharp, threshold=100, normalize=False))  # False
print(is_blurry(blurred, threshold=100, normalize=False))  # True
