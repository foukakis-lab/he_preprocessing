import numpy as np
import pytest

from he_preprocessing.normalization import (
    MacenkoNormalizer,
    ReinhardNormalizer,
    create_normalizer,
    load_normalizer,
    vahadane,
)

_REFERENCE = np.array(
    [[[120, 55, 75], [160, 70, 130]], [[80, 65, 110], [190, 130, 170]]],
    dtype=np.uint8,
)
_TILE = np.array(
    [[[165, 100, 145], [125, 45, 70]], [[100, 75, 110], [160, 95, 140]]],
    dtype=np.uint8,
)
_STAINS = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
_SATURATION = np.array([[1.2, 0.8]])


@pytest.mark.parametrize("method", ["macenko", "vahadane", "reinhard"])
@pytest.mark.parametrize("luminosity", [False, True])
def test_checkpoint_preserves_transform_and_refit(
    method, luminosity, tmp_path, monkeypatch
):
    monkeypatch.setattr(vahadane, "get_stain_matrix", lambda _: _STAINS)
    normalizer = create_normalizer(method, luminosity=luminosity).fit(_REFERENCE)
    checkpoint = tmp_path / "normalizer.npz"
    normalizer.save(checkpoint)
    restored = load_normalizer(checkpoint)

    assert type(restored) is type(normalizer)
    assert restored.luminosity is luminosity
    np.testing.assert_array_equal(
        restored.transform(_TILE), normalizer.transform(_TILE)
    )
    monkeypatch.setattr(vahadane, "get_stain_matrix", lambda _: _STAINS[::-1])
    normalizer.fit(_TILE)
    restored.fit(_TILE)
    if method == "vahadane":
        np.testing.assert_array_equal(restored.stain_vectors, _STAINS[::-1])
    np.testing.assert_array_equal(
        restored.transform(_REFERENCE), normalizer.transform(_REFERENCE)
    )


@pytest.mark.parametrize("measured", [False, True])
def test_macenko_preserves_measured_and_supplied_saturation(measured, tmp_path):
    supplied = MacenkoNormalizer(
        luminosity=False,
        dataset_stain_matrix_reference=_STAINS,
        dataset_maxC_reference=_SATURATION,
    )
    if measured:
        supplied.fit(_REFERENCE)
    checkpoint = tmp_path / "macenko.npz"
    supplied.save(checkpoint)

    restored = load_normalizer(checkpoint)
    assert isinstance(restored, MacenkoNormalizer)
    np.testing.assert_array_equal(restored.stain_vectors[0], supplied.stain_vectors[0])
    np.testing.assert_array_equal(restored.dataset_maxC_reference, _SATURATION)
    with np.load(checkpoint, allow_pickle=False) as archive:
        assert ("target_concentrations" in archive) is measured
    if measured:
        assert not np.array_equal(restored.stain_vectors[0], _SATURATION)
        np.testing.assert_array_equal(
            restored.target_concentrations, supplied.target_concentrations
        )
    else:
        assert restored.target_concentrations is None
    np.testing.assert_array_equal(restored.transform(_TILE), supplied.transform(_TILE))


def test_macenko_canonicalizes_one_dimensional_saturation(tmp_path):
    supplied = MacenkoNormalizer(
        luminosity=False,
        dataset_stain_matrix_reference=_STAINS,
        dataset_maxC_reference=_SATURATION.ravel(),
    )
    checkpoint = tmp_path / "macenko.npz"
    supplied.save(checkpoint)
    restored = load_normalizer(checkpoint)

    np.testing.assert_array_equal(restored.transform(_TILE), supplied.transform(_TILE))


def test_reinhard_canonicalizes_column_statistics(tmp_path):
    supplied = ReinhardNormalizer(
        luminosity=False,
        dataset_means=np.array([70, 8, 2]).reshape(3, 1, 1),
        dataset_stds=np.array([10, 7, 5]).reshape(3, 1, 1),
    )
    checkpoint = tmp_path / "reinhard.npz"
    supplied.save(checkpoint)
    restored = load_normalizer(checkpoint)

    np.testing.assert_array_equal(restored.transform(_TILE), supplied.transform(_TILE))


def test_loads_handmade_converter_format(tmp_path):
    checkpoint = tmp_path / "converted.npz"
    concentrations = np.array([[0.3, 0.21], [0.57, 0.08]])
    np.savez(
        checkpoint,
        format_version=np.array(1, dtype=np.int64),
        method=np.array("macenko"),
        luminosity=np.array(False),
        stain_matrix_target=_STAINS,
        dataset_maxC_reference=_SATURATION,
        target_concentrations=concentrations,
    )
    restored = load_normalizer(checkpoint)
    supplied = MacenkoNormalizer(False, _SATURATION, _STAINS)

    np.testing.assert_array_equal(restored.transform(_TILE), supplied.transform(_TILE))
    np.testing.assert_array_equal(
        restored.stain_vectors[0],
        np.percentile(concentrations, 99, axis=0).reshape(1, 2),
    )


def test_stain_checkpoint_rejects_pickle_before_loading(tmp_path, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("The legacy checkpoint path was passed to np.load")

    monkeypatch.setattr(np, "load", unexpected_load)
    with pytest.raises(ValueError, match=r"docs/rewrite/reference/convert_pickles\.py"):
        load_normalizer(tmp_path / "normalizer.pickle")


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"format_version": 2}, "version"),
        ({"method": b"reinhard"}, "method"),
        ({"luminosity": 0}, "luminosity"),
        ({"target_means": None}, "target_means"),
        ({"target_means": np.ones((3, 2))}, "target_means"),
        ({"target_stds": np.array(["a", "b", "c"])}, "target_stds"),
    ],
)
def test_rejects_malformed_checkpoint_fields(tmp_path, replacement, message):
    state = {
        "format_version": 1,
        "method": "reinhard",
        "luminosity": False,
        "target_means": np.ones(3),
        "target_stds": np.ones(3),
        **replacement,
    }
    checkpoint = tmp_path / "broken.npz"
    np.savez(
        checkpoint, **{key: value for key, value in state.items() if value is not None}
    )

    with pytest.raises(ValueError, match=message):
        load_normalizer(checkpoint)


def test_rejects_npy_content_in_checkpoint(tmp_path):
    checkpoint = tmp_path / "array.npz"
    with checkpoint.open("wb") as file:
        np.save(file, np.ones(3))

    with pytest.raises(ValueError, match="must be an .npz archive"):
        load_normalizer(checkpoint)


@pytest.mark.parametrize("method", ["macenko", "vahadane", "reinhard"])
def test_saving_unfitted_normalizer_requires_fit(method, tmp_path):
    with pytest.raises(RuntimeError, match=r"^call fit\(\) first$"):
        create_normalizer(method).save(tmp_path / "normalizer.npz")
    assert list(tmp_path.iterdir()) == []


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    checkpoint = tmp_path / "normalizer.npz"
    normalizer = ReinhardNormalizer(luminosity=False).fit(_REFERENCE)
    normalizer.save(checkpoint)
    original = checkpoint.read_bytes()

    def fail_write(file, **arrays):
        file.write(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail_write)
    with pytest.raises(OSError, match="disk full"):
        normalizer.fit(_TILE).save(checkpoint)

    assert checkpoint.read_bytes() == original
    assert list(tmp_path.iterdir()) == [checkpoint]
