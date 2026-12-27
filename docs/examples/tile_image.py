import numpy as np

from he_preprocessing.imageops import tile_image

image = np.zeros((100, 120, 3), np.uint8)
tiles = tile_image(image, tile_size=64, offset=64)
print([tile.shape[:2] for tile in tiles])  # [(64, 64), (64, 56), (36, 64), (36, 56)]

# The same tiles of a mask
tiles, masks = tile_image(image, image[..., 0], tile_size=64, offset=64)
print(masks[3].shape)  # (36, 56)
