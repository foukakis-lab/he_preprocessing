import numpy as np

from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.pipeline.filters import apply_image_filters

# A pink image with a gray band of 10 pixels
image = np.full((64, 64, 3), (200, 120, 180), np.uint8)
image[:, :10] = 128

config = FilterConfig(
    green=False,
    grays=True,
    redPen=True,
    greenPen=False,
    bluePen=False,
    stain_norm=False,
    stain_norm_mask=False,
    stain_norm_luminosity=True,
    stain_norm_method="macenko",
    remove_small_objects=False,
    apply_mask=False,
    mask_background=255,
    constant_pad_value=230,
    tileSize=None,
)
filtered = apply_image_filters(image, filters2apply=config)
print(filtered[0, 0].tolist())  # [255, 255, 255]
print(filtered[0, 63].tolist())  # [200, 120, 180]
