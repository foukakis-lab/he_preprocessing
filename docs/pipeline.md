# Filtering and batch processing

## Configure a filter recipe

`FilterConfig` is a frozen dataclass. Build it directly with named arguments or
validate a mapping with `from_dict`. Fourteen filter keys are required. The fitted normalizer and
reference paths are optional.

```python
from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.pipeline.filters import apply_image_filters

settings = {
    "green": False,
    "grays": False,
    "redPen": False,
    "greenPen": False,
    "bluePen": False,
    "stain_norm": False,
    "stain_norm_mask": False,
    "stain_norm_luminosity": True,
    "stain_norm_method": "macenko",
    "remove_small_objects": False,
    "apply_mask": False,
    "mask_background": None,
    "constant_pad_value": 230,
    "tileSize": None,
}
config = FilterConfig.from_dict(settings)
filtered = apply_image_filters(rgb_tile, filters2apply=config)
```

Missing or unknown mapping keys raise `ValueError`. With the optional `yaml`
dependency installed, `FilterConfig.from_yaml(path)` loads the same settings
from a YAML file.

Old settings may still contain `remove_microtome_artifacts`: a false value is
ignored, and a true value raises `ValueError` because the filter was removed.

`apply_image_filters` accepts an RGB NumPy array and an optional ROI mask.
`apply_filters_to_image` also accepts a PIL image or array and can load an ROI
mask from a file path. A missing or unreadable mask file raises an error.

## Process image files in a batch

```python
from he_preprocessing.pipeline.runner import BatchError, filter_images

results = filter_images(paths, config, roi_paths=roi_paths, workers=2)
for path, result in results.items():
    if isinstance(result, BatchError):
        print(path, result.type, result.message)
    else:
        save_result(path, result)
```

Results are returned in input order in a dictionary keyed by the original
paths. A result is an RGB array or a `BatchError`. Duplicate paths are
rejected because dictionary keys must be unique. Optional `roi_paths` and
`slides` sequences must match the input length and are paired by position.
The function returns pixels and does not write output files.

`run_batch(func, items, workers=1)` applies a function to unique, hashable
items and returns results or `BatchError` values in input order. For multiple
workers, inputs, callables and results must be picklable. Protect process-pool
startup in scripts with `if __name__ == "__main__":`.
