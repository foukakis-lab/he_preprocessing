import numpy as np

from he_preprocessing.color import hed2rgb, rgb2hed

image = np.full((4, 4, 3), (150, 80, 150), np.uint8)
hed = rgb2hed(image)
hematoxylin = hed[..., 0]
print(hematoxylin.shape)  # (4, 4)

# Back to RGB. The result has values from 0 to 1.
print(np.allclose(hed2rgb(hed), image / 255, atol=0.02))  # True
