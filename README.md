# he_preprocessing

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
