# Testing and reference comparisons

Install the development dependencies, then run the checks used by CI:

```sh
uv pip install -e '.[dev,yaml]'
ruff check
ruff format --check
mypy
env -u HE_REAL_REFERENCE_DIR pytest
```

The test suite includes unit tests and comparisons against locally captured
outputs. Without local captures, reference comparisons skip. Synthetic and
public-slide references live under the git-ignored `tests/reference/` path and
are not included in the repository.

To run only the synthetic suite when captures are present:

```sh
env -u HE_REAL_REFERENCE_DIR pytest -m 'not reference_real and not slide'
```

Public-slide tests use the `HE_PUBLIC_SLIDE` path and are marked `slide`.
Owner-only real-slide tests use `HE_REAL_REFERENCE_DIR` and are marked
`reference_real`. Do not set that variable for routine development or CI.
