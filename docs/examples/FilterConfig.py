from dataclasses import asdict, replace

from he_preprocessing.pipeline.config import FilterConfig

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
print(config.grays, config.tileSize)  # True None

# A config cannot be changed, but a copy can have other values.
print(replace(config, tileSize=512).tileSize)  # 512

# From a mapping, for example read from a file. Wrong names are an error.
settings = asdict(config)
print(FilterConfig.from_dict(settings) == config)  # True
try:
    FilterConfig.from_dict({**settings, "gray": True})
except ValueError as error:
    print(error)  # Invalid filter configuration; unknown keys: gray
