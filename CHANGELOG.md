# Changelog

Each version says in "Image results" where the same input gives other pixels, masks or numbers than before.

## 1.0.0

The first release. The code is rewritten and tested. This section lists the differences from version 0.1.0, which is on the branch `legacy-he`. If you installed a version of `master` from before this release, see "Changes on `master` before the release" below.

### Image results

These functions give other results than in 0.1.0. They were found by comparing stored results of the old code on synthetic images, and by reading the code.

Stain normalization:

- Macenko and Vahadane: `transform` returns a tile with less than 1% tissue unchanged, and `hematoxylin` returns an image of ones for it. `fit` raises an error for such a reference image.
- Macenko: a tile where the 99th percentile of a stain is 0, such as most tiles of one color, is returned unchanged. It could turn black before.
- Macenko: `fit` estimates the stain matrix again on each call. Before, a second `fit` kept the first matrix. A matrix given to the constructor is still kept.
- Reinhard: a tile with a constant LAB channel is returned unchanged. These are tiles of one color, such as white tiles, which turned blue before, and many tiles with only gray pixels.
- Reinhard works without a file of slide references. This was an error before.
- Vahadane: the stain matrix comes from a new solver without the `spams` package. The same input now always gives the same result, but not the result of 0.1.0.
- Slide references: slide IDs are compared as text first, so `"001"` is found. If a file has both `001` and `1`, each ID finds its own row.

Colors and masks:

- `rgb2hsd` scales `uint8` images to 0 to 1 first, and accepts single images.
- `hsd2rgb` is correct for batches.
- `invert` is correct for images with values from 0 to 255 of every integer type. Before, only `uint8` and `int64` were correct.
- `filter_histogram_equalization`: the type of the result depends only on `output_type`, and `uint8` results no longer overflow.
- `filter_green_channel` and `filter_remove_small_objects`: `uint8` masks no longer overflow when the filter runs again with another limit.
- `filter_green_pen` and the blue pen limits in `pen_percent` use the limits of the original deep-histopath code.
- `mask_rgb` keeps the pixels where the mask is not 0, also for masks with 0 and 255. Before, such a mask changed the kept pixels or was an error. Masks with three channels now work with a background.
- `mask_percent` no longer overflows for `uint8` images.

Tiles and filters:

- `keep_tile` measures the tissue inside `roi_mask`. The mask was ignored before.
- `pen_percent`, `filter_grays` and the filters that use it, and padding in `apply_image_filters` work again. They were errors in 0.1.0 or with its newer dependencies.
- The microtome filter is removed. It removed real tissue in half-empty tiles and kept the thin lines that it should remove.

### Changed

- Python 3.11 and NumPy 2.0 are the oldest supported versions. PyTorch, `spams`, matplotlib and some other packages are no longer needed. PyYAML is optional: install the extra `yaml`.
- The modules have new names:

  | 0.1.0 | 1.0.0 |
  | --- | --- |
  | `filter.filter` | `masks`, `color`, `tissue`, `pipeline.filters`, `pipeline.runner` |
  | `utils.image` | `color`, `imageops`, `io`, `masks.core`, `tissue` |
  | `quality_control` | `qc` |
  | `normalization.stain_norm.StainNormalizer` | `normalization.create_normalizer` |

- Filter settings are a `FilterConfig`, or a mapping with the same names. Unknown or missing names are an error.
- Functions return arrays and do not save or show images. For many files, use `filter_images` or `run_batch`.
- `mask_rgb`, `replace_pixels` and `get_tissue_mask` no longer change their input. Use the array that they return.
- `roi_mask` and `pad` of `keep_tile` are passed by name only.
- Stain normalization without a reference is an error that says what is missing.

### Added

- `save` and `load_normalizer` keep a fitted normalizer in an `.npz` file.
- `filter_images` and `run_batch` report the error of each failed file and continue with the others.
- The [wiki](https://github.com/tsikup/he_preprocessing/wiki) describes every public function and class, with examples.

### Removed

- The microtome filter. In a mapping or YAML file, `remove_microtome_artifacts` set to `False` is still accepted; `True` is an error.
- Reading slides, histograms, drawing and showing images, timers, cell masks, and the `custom_macenko` method.
- Pickled normalizers are not loaded. Fit again, and save as `.npz`.
- `filter_rag_threshold` and `filter_local_otsu_threshold`.
- The functions listed as removed in the next part.
- `pens_threshold` of `keep_tile`, which was never used.

### Changes on `master` before the release

These changes came after commit `8421883`, which already had version number 1.0.0. pip sees the same number and keeps the old copy, so install once with `--force-reinstall --no-deps`.

- Image results differ only
  - where the microtome filter was on;
  - for `invert` with integers other than `uint8` and `int64`;
  - for `hsd2rgb` with batches;
  - for a second Macenko `fit`, Reinhard tiles with a constant LAB channel, Macenko tiles where the 99th percentile of a stain is 0, and slide IDs, as described above.
- A `stain_matrix_target` that was set by hand on a Macenko normalizer is replaced by `fit`, except with a given `dataset_maxC_reference`.
- `FilterConfig` settings, and `roi_mask` and `pad` of `keep_tile`, are passed by name only. `pens_threshold` of `keep_tile` is removed.
- A missing or damaged ROI mask file is an error that names the file, also when `apply_mask` is off.
- Removed from `io`: `open_image`, `open_image_np`, `save_img`, `save_thumbnail`, `np_to_pil` and `pil_to_np`. Use `read_image` and Pillow.
- Removed from `imageops`: `build_stack`. Use `numpy.stack`.
- Removed from `tissue`: `otsu_threshold`, `tissue_percent_otsu`, `background_percent_otsu`, `bw_histogram`, `tissue_percent_1`, `tissue_percent_2` and `normalize_per_tissue_area`.
- Removed from `color`: `filter_rgb_to_hsd`, `filter_hsd_to_rgb`, `filter_rgb_to_hsv` and `filter_contrast_stretch`. Use `rgb2hsd`, `hsd2rgb`, `rgb2hsv` and `contrast_stretch`.
- Removed from `masks.morphology`: `get_microtome_artifact`.
