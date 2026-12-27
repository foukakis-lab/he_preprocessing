import numpy as np

from he_preprocessing.tissue import get_tissue_mask

# A white image with a square of tissue color
image = np.full((100, 100, 3), 255, np.uint8)
image[30:70, 30:70] = (150, 80, 150)

mask = get_tissue_mask(image)
print(mask.shape, mask.dtype)  # (100, 100) bool
print(mask[50, 50], mask[5, 5])  # True False
