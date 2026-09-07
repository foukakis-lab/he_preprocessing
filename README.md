# he-preprocessing

Preprocessing toolkit for H&E-stained whole-slide image analysis: colour
conversion, tissue detection, marker-pen rejection, stain normalisation
(Macenko, Vahadane, Reinhard), whole-slide reading/tiling, and batch
execution — as a typed, tested Python library.

## Install

```bash
pip install he-preprocessing            # numeric core only
pip install "he-preprocessing[slide]"   # + whole-slide reading (openslide, tissueloc)
pip install "he-preprocessing[tables]"  # + pandas-backed stain reference tables
pip install "he-preprocessing[viz]"     # + matplotlib
pip install "he-preprocessing[geometry]" # + shapely (QuPath cell/nucleus masks)
pip install "he-preprocessing[all]"     # everything above
```

Requires Python 3.11+. No `spams` dependency — Vahadane's sparse stain
estimation runs on scikit-learn instead (see `MIGRATION.md`).

## Quick start

```python
import numpy as np
from he_preprocessing.io import load_image
from he_preprocessing.normalization import create_normalizer
from he_preprocessing.pipeline import TilePipelineConfig, preprocess_tile
from he_preprocessing.tissue.detect import keep_tile

tile = load_image("tile.png")

# Reject background / low-tissue tiles before doing any real work.
if not keep_tile(tile, tile_size=tile.shape[0], tissue_threshold=0.5):
    raise SystemExit("not enough tissue")

# Fit a stain normaliser to a reference image, then apply it.
normalizer = create_normalizer("macenko")
normalizer.fit(load_image("reference.png"))
normalized = normalizer.transform(tile)

# Or run the full rejection + normalisation + clean-up pipeline in one call.
config = TilePipelineConfig(stain_normalizer=normalizer)
result = preprocess_tile(tile, config)
```

## Package layout

- `he_preprocessing.color` — colour-space conversion (`convert`) and
  contrast enhancement / segmentation (`enhance`)
- `he_preprocessing.masks` — thresholding and morphology (`threshold`),
  colour/pen masks (`color`), coverage statistics (`coverage`)
- `he_preprocessing.tissue` — tissue detection, tile acceptance, blur and
  artefact rejection
- `he_preprocessing.normalization` — Macenko/Vahadane/Reinhard stain
  normalisers behind one `StainNormalizer` protocol, plus the shared
  optical-density primitives in `od`
- `he_preprocessing.slide` — whole-slide reading, pyramid-level selection,
  deep-zoom tiling (needs the `slide` extra)
- `he_preprocessing.io` — loading/saving ordinary (non-WSI) images
- `he_preprocessing.qc` — marker-pen detection, QuPath cell/nucleus mask
  rendering
- `he_preprocessing.pipeline` — a configurable per-tile preprocessing step
  and a parallel batch driver over a directory
- `he_preprocessing.transform` — padding, resizing, masking, tiling, mosaics

Everything raises `he_preprocessing.exceptions.HEPreprocessingError`
subclasses on failure — never `None`, and never a silently wrong array.
Diagnostics go through `logging` (`he_preprocessing.enable_logging()` for a
quick stderr handler); nothing prints.

## Development

```bash
uv sync --extra dev      # or: pip install -e ".[dev]"
uv run pytest
uv run ruff check .
uv run mypy
```

See `MIGRATION.md` for the mapping from the pre-1.0 API, and `NOTICE` for
third-party attribution.
