import numpy as np

from he_preprocessing.masks import filter_grays, filter_red_pen, mask_rgb

# Pink tissue, with a gray and a red corner
image = np.full((40, 40, 3), (200, 120, 180), np.uint8)
image[:10, :10] = 128
image[30:, 30:] = (200, 20, 40)

keep = filter_grays(image) & filter_red_pen(image)
result = mask_rgb(image, keep, background=255)
print(result[0, 0].tolist(), result[39, 39].tolist())  # [255, 255, 255] [255, 255, 255]
print(result[20, 20].tolist())  # [200, 120, 180]
