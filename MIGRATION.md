# Migrating from pre-1.0

Version 1.0 is a full rewrite: a `src/` layout, `pyproject.toml` packaging,
type hints everywhere, `logging` instead of `print`, a `spams`-free
Vahadane normaliser, and a real test suite. The public API changed on
every import path — there are no compatibility shims. This document maps
the old surface to the new one and explains every behavioural change.

## Why a clean break

The pre-1.0 package did not run on the environment it was meant to be used
in: `skimage.future` (removed in scikit-image 0.20), `np.Inf`/`np.NAN`
(removed in NumPy 2.0), a private `my_utils.chat` import with no published
package, and an `ndarray.avg()` call that never existed. Fixing those in
place while keeping the old names and shapes would have preserved a
design — non-PEP8 module names, `output_type="uint8"` string flags,
`debug=True` parameters instead of logging, three incompatible
`Normalizer` classes — that a rewrite was the better fix for.

## Package layout

| Old | New |
|---|---|
| `he_preprocessing.utils.image` | split across `he_preprocessing.color.convert`, `he_preprocessing.tissue.detect`, `he_preprocessing.slide.{io,tiling}`, `he_preprocessing.io.image`, `he_preprocessing.transform` |
| `he_preprocessing.filter.filter` | split across `he_preprocessing.color.enhance`, `he_preprocessing.masks.{threshold,color,coverage}`, `he_preprocessing.tissue.detect`, `he_preprocessing.pipeline.{tile,batch}` |
| `he_preprocessing.utils.histograms` | dropped (see below) |
| `he_preprocessing.utils.timer` | dropped — use `he_preprocessing._logging.log_timing` or your own timing |
| `he_preprocessing.utils.files` | dropped — use `pathlib.Path.rglob(pattern)` |
| `he_preprocessing.normalization.stain_norm` | `he_preprocessing.normalization` (`create_normalizer`) |
| `he_preprocessing.normalization.stainNorm_Macenko` | `he_preprocessing.normalization.macenko` |
| `he_preprocessing.normalization.stainNorm_Vahadane` | `he_preprocessing.normalization.vahadane` |
| `he_preprocessing.normalization.stainNorm_Reinhard` | `he_preprocessing.normalization.reinhard` |
| `he_preprocessing.normalization.stain_utils` | `he_preprocessing.normalization.od` |
| `he_preprocessing.quality_control.pens` | `he_preprocessing.masks.color` (detection) + `he_preprocessing.qc.pens` (facade) |
| `he_preprocessing.quality_control.cells` | `he_preprocessing.qc.cells` |
| `he_preprocessing.constants.bcolors` | dropped — use `logging` |

## Stain normalisation

```python
# Old
from he_preprocessing.normalization.stain_norm import StainNormalizer
normalizer = StainNormalizer(target=reference_img, method="macenko")
out = normalizer.transform(tile)

# New
from he_preprocessing.normalization import create_normalizer
normalizer = create_normalizer("macenko")
normalizer.fit(reference_img)
out = normalizer.transform(tile)
```

- `custom_macenko()` (a Macenko variant using a hardcoded reference stain
  matrix from one specific slide) is dropped. Fit `MacenkoNormalizer` to a
  representative target image instead — that is what the hardcoded matrix
  was standing in for.
- Dataset-/slide-level CSV references: use
  `he_preprocessing.normalization.load_reference_row(csv_path, columns,
  slide=...)` to read a row, then pass the values as
  `stain_matrix`/`stain_matrix_source` to the normaliser's constructor or
  `transform()`.
- **Vahadane no longer needs `spams`.** Stain-matrix estimation now uses
  `sklearn.decomposition.DictionaryLearning`; concentration solving uses a
  closed-form two-atom non-negative lasso (see
  `he_preprocessing.normalization.od.unmix_concentrations`, verified against
  a generic `scipy.optimize` solver to within `1e-8`). Results are close to,
  but not bit-identical with, the `spams`-based original — re-fit any
  cached Vahadane reference matrices.
- Reinhard: fixed a real bug (not just a rewrite) where the LAB *a*/*b*
  channels were clipped to `[-128, 127]` on output instead of OpenCV's
  native 8-bit `[0, 255]` packing, silently corrupting colours whenever a
  channel's value exceeded 127. Re-run any pipeline that used the pre-1.0
  `stainNorm_Reinhard`.

## Bugs fixed along the way

These change output, not just API shape — re-validate any cached results
that depended on the old (broken) behaviour:

- `stainNorm_Reinhard.py`: the a*/b* clipping bug above.
- `utils.image.open_slide_np`: read the slide region only when
  `level > 1`, leaving `slide_img` unassigned (`UnboundLocalError`) for
  levels 0-1. Also dropped the alpha channel by slicing instead of
  compositing, turning out-of-bounds padding into black rather than white.
- `utils.image.rgb2od` / `normalization.stain_utils.RGB_to_OD`: mutated
  the caller's array in place (`np_img[mask] = 1`). Every conversion in the
  new `he_preprocessing.normalization.od` module is allocation-safe.
- `normalization.stain_norm.custom_macenko`: forward-transformed with
  natural log but inverted with `10 ** (-OD)` — a log-base mismatch.
- `normalize_rows`: divided by the vector norm unconditionally, so an
  all-zero stain-matrix row (a real outcome on a blank tile) produced
  `nan` that silently propagated through normalisation. Zero rows now stay zero.
- `standardize_brightness`: divided by the measured percentile with no
  guard, so an all-black tile produced `inf`/`nan`. Such a tile is now
  returned unchanged, with a logged warning.
- `keep_tile`: the ROI-mask branch used `roi_mask != np.array(None)`, an
  always-true elementwise comparison that made the intended "was a mask
  passed?" check a no-op; the pen-percentage check was commented out and
  never ran. ROI masking is now an explicit separate step; the pen check
  runs when you pass `pen_threshold`.
- `quality_control.pens.pen_percent`: called `ndarray.avg()`, which does
  not exist — every call raised `AttributeError`. Never worked.
- `is_blurry` / `normalize_per_tissue_area`: divided by zero tissue pixels
  and relied on `np.Inf` (removed in NumPy 2.0); a threshold comparison
  against infinity then classified such tiles as *not* blurry. A tile with
  no detectable tissue is now treated as blurry, with a logged warning —
  the opposite of the old (accidental) behaviour.
- `filter_remove_small_objects` / `filter_green_channel`: the recursive
  overmask-avoidance retry is now an explicit loop with the same "retry
  from the original mask/threshold" semantics, without relying on Python
  recursion depth.
- `filter_histogram_equalization` on RGB input: flattened all three
  channels into one combined histogram (scikit-image now warns this is
  ambiguous). `he_preprocessing.color.enhance.equalize` equalises each
  channel independently.
- `pens.PENS_RGB` vs `filter.filter_{red,green,blue}_pen`: two
  independently maintained copies of the same threshold table had drifted.
  `he_preprocessing.masks.color.PEN_COLOR_THRESHOLDS` is the single copy.

## Dropped without replacement

- **`he_preprocessing.utils.histograms`** (matplotlib canvas-to-array
  histogram/tile-annotation rendering): debug scaffolding with a
  `FONT_PATH = None` default that crashed `PIL.ImageFont.truetype`, mixed
  concerns (plotting + PIL text + compositing), and no tests. If you need
  this, compose `matplotlib`/`PIL` directly, or open an issue.
- **`filter.filter.draw_tiles`**, **`utils.image.display_img`/`show_slide`**:
  interactive/debug display helpers. Use your own visualisation.
- **HTML report generation** (`filter.apply_filters_to_image` and friends'
  `info` dict / `save_display` machinery): call
  `he_preprocessing.io.save_image` yourself on whichever pipeline stage you
  want to inspect.
- **Telegram notifications** (`my_utils.chat.send_noti_to_telegram`, an
  unpublished private dependency that made the pre-1.0 package
  uninstallable-and-importable without it):
  `he_preprocessing.pipeline.batch.process_directory` takes a plain
  `on_progress` callback instead — wire up Telegram, Slack, a progress bar,
  or nothing.
- **`multiprocessing` + `dill`**: `process_directory` uses
  `concurrent.futures.ProcessPoolExecutor`, which only pickles top-level
  functions (no `dill`, no closures — pass `max_workers=1` for a closure).
- **Whole-slide tissue localisation and cropping**
  (`utils.image.get_thumbnail`/`get_slide_tissue_mask`/`get_tissue_centered`,
  built on `tissueloc.locate_tissue_cnts`): not carried over in this pass.
  Compose `he_preprocessing.slide.read_scaled_region` +
  `he_preprocessing.tissue.detect.detect_tissue` + `cv2.findContours`
  yourself, or open an issue.
- **`class bcolors`** (raw ANSI escape codes for coloured `print` output):
  gone along with every `print`-based diagnostic; use `logging` and your
  terminal's own colour support, or a library like `rich`.

## Naming and shape changes

- Every `output_type="bool"|"float"|"uint8"` parameter is gone. Functions
  return one type; convert yourself (`mask.astype(np.uint8) * 255`, etc.).
- Every `debug=True` parameter is gone. Set the `he_preprocessing` logger
  to `DEBUG` (`he_preprocessing.enable_logging("DEBUG")`) instead.
- `CELL_COLORS` (nested dict of `{"cname", "r_channel", "g_channel",
  "b_channel"}`) is now `CELL_CLASS_COLORS: dict[str, tuple[int, int, int]]`.
- `quality_control.cells.get_tile_coords`/`get_cell_coords` (returning
  `DotMap`) are now `he_preprocessing.qc.cells.parse_tile_coords` (returns
  a `TileBox` dataclass) and direct DataFrame/dict access — no `dotmap`
  dependency.
- String "magic" methods (`method="od"` vs `"morph"`, `pen_color="red"`,
  `stain_method="macenko"`) are still accepted as plain strings (functions
  coerce them through `StrEnum`), but a typo now raises `ValueError` naming
  the valid options instead of silently falling through or raising a bare
  `Exception`.
