"""Unit tests for FilterConfig."""

import dataclasses
from collections import UserDict

import numpy as np
import pytest
from PIL import Image
from test_pipeline_filters import _config, _gray_and_pink_tile

from he_preprocessing.pipeline.config import FilterConfig
from he_preprocessing.pipeline.filters import apply_image_filters
from he_preprocessing.pipeline.runner import filter_images


def test_from_dict_accepts_dict_and_other_mappings():
    values = _config(stain_norm_reference={"dataset_level": None})
    from_dict = FilterConfig.from_dict(values)

    assert from_dict == FilterConfig.from_dict(UserDict(values))
    assert from_dict.stain_normalizer is None
    assert from_dict.stain_norm_reference == {"dataset_level": None}
    assert FilterConfig.from_dict(_config()).stain_norm_reference is None


def test_config_is_frozen():
    config = FilterConfig.from_dict(_config())
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.green = True  # type: ignore[misc]


def test_from_dict_lists_missing_and_unknown_keys():
    values = _config()
    del values["grays"], values["tileSize"]
    values["bogus"] = 1

    with pytest.raises(ValueError) as error:
        FilterConfig.from_dict(values)

    message = str(error.value)
    assert "missing keys: grays, tileSize" in message
    assert "unknown keys: bogus" in message


def test_from_dict_non_string_and_mixed_keys_raise_value_error():
    with pytest.raises(ValueError, match="unknown keys: 42"):
        FilterConfig.from_dict({**_config(), 42: True})

    with pytest.raises(ValueError, match="unknown keys: 42, bogus"):
        FilterConfig.from_dict({**_config(), 42: True, "bogus": 1})


def test_missing_key_raises_value_error_up_front_not_key_error():
    values = _config()
    del values["constant_pad_value"]  # only used when padding or masking

    with pytest.raises(ValueError, match="constant_pad_value"):
        apply_image_filters(_gray_and_pink_tile(), filters2apply=values)


def test_dict_and_config_give_the_same_pixels():
    values = _config(grays=True, mask_background=0, tileSize=51, constant_pad_value=9)
    tile = _gray_and_pink_tile()

    from_dict = apply_image_filters(tile, filters2apply=values)
    from_config = apply_image_filters(
        tile, filters2apply=FilterConfig.from_dict(values)
    )

    assert from_dict.shape == (51, 51, 3)
    assert (from_dict == from_config).all()


def test_filter_images_accepts_config_and_validates_mapping_first(tmp_path):
    path = tmp_path / "tile.png"
    Image.fromarray(_gray_and_pink_tile()).save(path)

    results = filter_images([path], FilterConfig.from_dict(_config()))
    assert (results[path] == _gray_and_pink_tile()).all()

    with pytest.raises(ValueError, match="unknown keys: bogus"):
        filter_images([path], _config(bogus=1))


def test_old_microtome_key_false_is_ignored_and_input_is_unchanged():
    values = _config(grays=True, remove_microtome_artifacts=False)
    before = dict(values)
    tile = _gray_and_pink_tile()

    assert FilterConfig.from_dict(values) == FilterConfig.from_dict(_config(grays=True))
    np.testing.assert_array_equal(
        apply_image_filters(tile, filters2apply=values),
        apply_image_filters(tile, filters2apply=_config(grays=True)),
    )
    assert values == before


def test_old_microtome_key_true_raises_value_error():
    values = _config(remove_microtome_artifacts=True)
    before = dict(values)

    with pytest.raises(ValueError, match="microtome filter was removed"):
        FilterConfig.from_dict(values)

    assert values == before


def test_positional_settings_are_rejected():
    with pytest.raises(TypeError):
        FilterConfig(*_config().values())


def test_from_yaml(tmp_path):
    yaml = pytest.importorskip("yaml")
    path = tmp_path / "filters.yaml"
    values = _config(stain_norm_reference={"slide_level": "slide.csv"})
    path.write_text(yaml.safe_dump(values))

    assert FilterConfig.from_yaml(path) == FilterConfig.from_dict(values)

    path.write_text("- not\n- a mapping\n")
    with pytest.raises(ValueError, match="mapping"):
        FilterConfig.from_yaml(path)


def test_from_yaml_without_pyyaml_explains_the_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "yaml", None)
    with pytest.raises(ImportError, match=r"he_preprocessing\[yaml\]"):
        FilterConfig.from_yaml(tmp_path / "filters.yaml")


def test_from_yaml_non_string_key_raises_value_error(tmp_path):
    yaml = pytest.importorskip("yaml")
    path = tmp_path / "filters.yaml"
    path.write_text(yaml.safe_dump({**_config(), 42: True}))

    with pytest.raises(ValueError, match="unknown keys: 42"):
        FilterConfig.from_yaml(path)
