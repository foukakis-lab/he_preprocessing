# he_preprocessing

## Batch processing

```python
from he_preprocessing.pipeline.runner import filter_images

results = filter_images(image_paths, filters2apply, roi_paths=roi_paths, workers=2)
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

```
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Conventions

- Moves keep signatures, including `debug`/`verbose`. `print` becomes
  `logging`; `if debug: Timer()/np_info(...)` becomes `logger.debug` with
  `time.perf_counter()`. Docstrings are kept and gain type hints. `debug` is
  removed later.
- Functions never modify their inputs; they return new arrays.
