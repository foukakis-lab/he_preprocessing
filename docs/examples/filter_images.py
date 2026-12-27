import numpy as np
from PIL import Image

from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.pipeline.runner import BatchError, filter_images

Image.fromarray(np.full((64, 64, 3), (200, 120, 180), np.uint8)).save("a.png")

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
results = filter_images(["a.png", "missing.png"], config)
for path, result in results.items():
    if not isinstance(result, BatchError):
        print(path, result.shape)  # a.png (64, 64, 3)
    else:
        print(path, result.type)  # missing.png FileNotFoundError
