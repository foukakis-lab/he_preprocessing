import numpy as np

from he_preprocessing.imageops import pad_image

tile = np.zeros((36, 56, 3), np.uint8)
padded = pad_image(tile, 64, value=255)
print(padded.shape)  # (64, 64, 3)
print(padded[0, 0].tolist(), padded[32, 32].tolist())  # [255, 255, 255] [0, 0, 0]
