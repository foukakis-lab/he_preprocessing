# Stain normalization

Create a Macenko, Reinhard or Vahadane normalizer, fit it to an RGB reference
image, and transform RGB tiles:

```python
from he_preprocessing.normalization import create_normalizer

normalizer = create_normalizer("macenko").fit(reference_rgb)
normalized = normalizer.transform(tile_rgb)
```

The `luminosity` option defaults to `True` for built-in normalizers. Select
another method by passing `"reinhard"` or `"vahadane"` to
`create_normalizer`. Unknown methods raise `ValueError`. Calling `transform`
before `fit` raises `RuntimeError`.

## Save and load a fitted normalizer

Save the fitted state to an `.npz` file and restore it later:

```python
from he_preprocessing.normalization import load_normalizer

normalizer.save("reference.npz")
restored = load_normalizer("reference.npz")
normalized = restored.transform(tile_rgb)
```

The format stores normalizer state and reference arrays. It is not a general
pickle of arbitrary Python objects.

## Dataset and slide references

`he_preprocessing.normalization.references` loads target values from CSV files.
Dataset CSVs provide fitting targets. Slide CSVs provide per-slide transform
values. When using the pipeline, configure `stain_norm_reference` with the
`dataset_level` and/or `slide_level` CSV paths. The selected CSV columns and
shapes depend on the normalization method. See
`load_dataset_reference` and `load_slide_reference` for the expected fields.

For end-to-end filter configuration, see [filtering and batches](pipeline.md).
