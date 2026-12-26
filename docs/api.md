# Module and function guide

The package groups operations by topic. The examples below show the primary
areas, not every function signature. Use Python help or the source docstrings
for full argument details.

| Module | What it contains |
| --- | --- |
| `he_preprocessing.color` | RGB, HSV, HED, HSD, grayscale and optical-density conversions; contrast and equalization filters |
| `he_preprocessing.masks` | Color and pen masks, morphology, thresholds, mask composition and conversion |
| `he_preprocessing.tissue` | Tissue masks and percentages, tile acceptance and blur checks |
| `he_preprocessing.io` | Image reading |
| `he_preprocessing.imageops` | Resizing, padding, tiling, mosaics and pixel replacement |
| `he_preprocessing.normalization` | Macenko, Reinhard and Vahadane normalizers, stain utilities and persistence |
| `he_preprocessing.pipeline` | Configurable image filters and batch processing |
| `he_preprocessing.qc` | Pen percentages and cell/tile coordinate helpers |

## Color and masks

```python
from he_preprocessing.color import rgb2hed, rgb2hsv, rgb2od
from he_preprocessing.masks import filter_red_pen, mask_rgb

hed = rgb2hed(rgb_tile)
pen_mask = filter_red_pen(rgb_tile)
```

Mask functions commonly return boolean masks. Some support an `output_type`
argument for boolean or image-valued masks. Check the function docstring for
the exact outputs and defaults.

## Tissue and image helpers

```python
from he_preprocessing.imageops import pad_image, resize_img, tile_image
from he_preprocessing.io import read_image
from he_preprocessing.tissue import get_tissue_mask, keep_tile

rgb = read_image("tile.png")
tissue_mask = get_tissue_mask(rgb)
```

`read_image` returns RGB `uint8`. `get_tissue_mask` returns a mask for the
input tile. Other functions may preserve or change dtype and shape according
to their specific options. Save arrays with Pillow, for example
`Image.fromarray(rgb).save("name.png")` after `from PIL import Image`.

## Quality checks

`he_preprocessing.qc.pen_percent` measures the fraction of a tile matching a
selected pen color. `he_preprocessing.qc.cells` provides `Point` and
`TileCoords` records and helpers to read cell and tile coordinates from names
and paths.

Continue with [stain normalization](normalization.md) or
[filtering and batches](pipeline.md) for complete workflows.
