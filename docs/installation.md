# Installation and image conventions

## Requirements

The package requires Python 3.11 or later and NumPy 2.0 or later. Install it
from a checkout with pip:

```sh
python -m pip install .
```

Install the optional YAML support when you want to load filter settings from a
YAML file:

```sh
python -m pip install '.[yaml]'
```

For development, install the test and lint tools too:

```sh
uv venv --python 3.12
uv pip install -e '.[dev,yaml]'
```

## Image inputs

Image processing functions work with NumPy arrays. Most color and normalization
operations expect RGB images with shape `(height, width, 3)`. File-reading
helpers document their return formats individually. For example,
`he_preprocessing.io.read_image(path)` returns an RGB `uint8` array.

Functions return processed arrays and do not modify their input arrays. Save
results explicitly, for example with Pillow:

```python
from PIL import Image

Image.fromarray(rgb).save("name.png")
```

## Import by topic

```python
from he_preprocessing import color, imageops, io, tissue
from he_preprocessing import masks, normalization, pipeline, qc
```

See the [wiki](https://github.com/tsikup/he_preprocessing/wiki) for
what each area contains.
