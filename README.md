# he_preprocessing

Tools for preprocessing H&E images with Python 3.11 or later and NumPy 2.0
or later.

| Module | Operations |
| --- | --- |
| `he_preprocessing.color` | Color-space conversions, contrast and equalization |
| `he_preprocessing.masks` | Color and pen masks, mask composition and morphology |
| `he_preprocessing.tissue` | Tissue masks, tissue coverage and blur checks |
| `he_preprocessing.io` | Image reading |
| `he_preprocessing.imageops` | Resizing, padding, tiling and mosaics |
| `he_preprocessing.normalization` | Stain normalization and fitted checkpoints |
| `he_preprocessing.qc` | Cell coordinates and pen artifact quality checks |
| `he_preprocessing.pipeline` | Filter configuration, image recipes and batch processing |

## Installation

Requires Python 3.11 or later. From a repository checkout, install the package
with:

```sh
python -m pip install .
```

To load filter settings from YAML files, install the optional `yaml` extra:

```sh
python -m pip install '.[yaml]'
```

## Stain normalization

Create a Macenko, Reinhard or Vahadane normalizer with `create_normalizer`.
Fit it on an RGB reference image, then use it to normalize RGB tiles. Save
the fitted state to an `.npz` checkpoint and load it to reuse the fit.

```python
from he_preprocessing.normalization import create_normalizer, load_normalizer

normalizer = create_normalizer("macenko").fit(reference_rgb)
normalized_tile = normalizer.transform(tile_rgb)
normalizer.save("reference.npz")

restored = load_normalizer("reference.npz")
another_normalized_tile = restored.transform(another_tile_rgb)
```

## Image filters

Pass a `FilterConfig` to `apply_image_filters` or `filter_images`. Use
`FilterConfig.from_dict(settings)` to validate a mapping of filter settings.
Missing required keys and unknown keys raise `ValueError`. With the `yaml`
extra installed, `FilterConfig.from_yaml("filters.yaml")` loads the same
settings from a YAML file.

```python
from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.pipeline.filters import apply_image_filters

config = FilterConfig.from_dict(settings)
filtered_tile = apply_image_filters(tile_rgb, filters2apply=config)
```

## Batch processing

```python
from he_preprocessing.pipeline.runner import filter_images

results = filter_images(image_paths, config, roi_paths=roi_paths, workers=2)
```

`filter_images` returns an insertion-ordered dictionary keyed by the original
image paths. Each value is an RGB NumPy array or a `BatchError` with `type` and
`message`. Duplicate keys raise `ValueError`. Distinct path spellings are
separate keys. Optional `roi_paths` and `slides` sequences follow input order,
with one entry per image and `None` for missing metadata. Callers save any
outputs they need.

Use `run_batch(func, items, workers=1)` for other per-item operations on unique,
hashable inputs. Both functions default to sequential execution and log item
failures. With multiple workers, use picklable inputs, callables and results.
In a script, start the batch under an `if __name__ == "__main__":` guard.

## Development

```sh
uv venv --python 3.12
uv pip install -e ".[dev]"
source .venv/bin/activate
env -u HE_REAL_REFERENCE_DIR pytest -m 'not reference_real and not slide'
ruff check .
ruff format --check .
mypy
```

## Reference comparisons

Synthetic reference comparisons run with the development suite when the local
capture is available under `tests/reference/synthetic/`. Each captured
directory and variant must be registered for comparison or covered by a
documented exclusion. Reference captures are generated locally and omitted
from version control.

With a public slide capture under `tests/reference/slide/`, set
`HE_PUBLIC_SLIDE` to the corresponding public slide and run the slide checks.

```sh
env -u HE_REAL_REFERENCE_DIR pytest -m slide -rs
```

## Guides

- [Installation and image conventions](docs/installation.md)
- [All functions and classes (wiki)](https://github.com/tsikup/he_preprocessing/wiki)
- [Stain normalization](docs/normalization.md)
- [Filtering and batch processing](docs/pipeline.md)
- [Testing and reference comparisons](docs/testing.md)
- [Changelog](CHANGELOG.md)
