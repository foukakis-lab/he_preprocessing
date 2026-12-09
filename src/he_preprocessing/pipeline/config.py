"""Typed configuration for the image filter recipes."""

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from os import PathLike
from typing import Any, Self


@dataclass(frozen=True)
class FilterConfig:
    """Settings of ``apply_image_filters``, with the key names of the old dict.

    Fifteen keys are required. ``stain_normalizer`` (a fitted normaliser, the
    path of an ``.npz`` checkpoint, or None) and ``stain_norm_reference`` (a
    mapping with optional ``dataset_level`` and ``slide_level`` CSV paths, or
    None) are optional.
    """

    green: bool
    grays: bool
    redPen: bool
    greenPen: bool
    bluePen: bool
    remove_microtome_artifacts: bool
    stain_norm: bool
    stain_norm_mask: bool
    stain_norm_luminosity: bool
    stain_norm_method: str
    remove_small_objects: bool
    apply_mask: bool
    mask_background: int | None
    constant_pad_value: int
    tileSize: int | None
    stain_normalizer: object | str | PathLike[str] | None = None
    stain_norm_reference: Mapping[str, Any] | None = None

    @classmethod
    def from_dict(cls, mapping: Mapping[str, Any]) -> Self:
        """Build a config from a dict, DotMap or any other mapping.

        Raises:
            ValueError: if required keys are missing or unknown keys are present.
        """
        values = {key: mapping[key] for key in mapping}
        names = {field.name: field for field in fields(cls)}
        unknown = sorted(str(key) for key in set(values) - set(names))
        missing = sorted(
            name
            for name, field in names.items()
            if name not in values
            and field.default is MISSING
            and field.default_factory is MISSING
        )
        if unknown or missing:
            parts = []
            if missing:
                parts.append(f"missing keys: {', '.join(missing)}")
            if unknown:
                parts.append(f"unknown keys: {', '.join(unknown)}")
            raise ValueError("Invalid filter configuration; " + "; ".join(parts))
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> Self:
        """Load a config from a YAML file (needs the optional ``yaml`` extra)."""
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as error:
            raise ImportError(
                "FilterConfig.from_yaml needs PyYAML: "
                "pip install he_preprocessing[yaml]"
            ) from error
        with open(path) as f:
            data = yaml.safe_load(f)
        if not isinstance(data, Mapping):
            raise ValueError(f"{path} must contain a mapping of filter settings")
        return cls.from_dict(data)
