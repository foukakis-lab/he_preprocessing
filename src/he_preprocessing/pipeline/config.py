"""Typed configuration for the image filter recipes."""

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from os import PathLike
from typing import Any, Self


@dataclass(frozen=True, kw_only=True)
class FilterConfig:
    """Settings of `apply_image_filters`, passed by name only.

    The names are the keys that `from_dict` accepts. All settings are required except
    `stain_normalizer` and `stain_norm_reference`. The config cannot be changed after
    it is created. The values are not checked when it is created.

    Attributes:
      green: Remove pixels with a high green value, which is mostly bright background
        (see `filter_green_channel`). A pixel with green value 0 is also removed. The
        green limit starts at 200 and is raised if 90% or more of the image would be
        removed.
      grays: Remove gray pixels, including black and white: all three channel
        differences are 15 or less (see `filter_grays`).
      redPen: Remove pixels with red pen colors (see `filter_red_pen`). The mask of
        kept pixels is then closed with a 3x3 cross, so marks up to 2 pixels wide and
        the corners of larger marks can be kept.
      greenPen: Like `redPen`, for green pen colors (see `filter_green_pen`).
      bluePen: Like `redPen`, for blue pen colors (see `filter_blue_pen`).
      stain_norm: Apply stain normalization to the whole image. It needs a fitted
        `stain_normalizer`, or a `dataset_level` file in `stain_norm_reference`. All
        other `stain_norm_*` settings and `stain_normalizer` are ignored if this is off.
        Macenko and Vahadane leave an image with less than 1% tissue unchanged.
      stain_norm_mask: After stain normalization, set the pixels that are not tissue
        (`get_tissue_mask`, method `od`) to `constant_pad_value`. The image must then
        be at least 21x21 pixels. Ignored if `stain_norm` is off.
      stain_norm_luminosity: Whether the created normalizer first adjusts the image
        brightness. Ignored if `stain_normalizer` is given; that normalizer keeps its
        own setting.
      stain_norm_method: `macenko`, `reinhard` or `vahadane`: the normalizer to
        create. Ignored if `stain_normalizer` is given.
      remove_small_objects: Remove small connected regions from the pixels that are
        left (4-connectivity, see `filter_remove_small_objects`). The limit starts at
        500 pixels and is halved, until it is below 1, as long as 95% or more of
        the image would be removed.
        If none of `green`, `grays` and the pen filters is on, the mask is first made
        from the gray level: pixels with gray level 225 or higher are removed. When
        this setting is on, all pixels removed by the filters become black, whatever
        `mask_background` is. Pixels outside the region of interest still get
        `mask_background` afterwards.
      apply_mask: Whether to use the region of interest mask (`roi_mask`), if one is
        given to the function.
      mask_background: Value (0 to 255, all channels) for pixels removed by the color
        and pen filters and for pixels outside the region of interest. None means
        black, the same as 0. See `remove_small_objects` for an exception.
      constant_pad_value: Value (0 to 255, all channels) of the padding pixels, and of
        the pixels removed by `stain_norm_mask`. If other filters or the region of
        interest also remove those pixels, they get the color of that later step.
      tileSize: Pad an image that is smaller than this to `tileSize` x `tileSize`
        pixels, centered. None means no padding. Larger images are not cropped or
        resized. An image that is smaller in one side and larger in the other raises
        ValueError.
      stain_normalizer: A fitted stain normalizer, or the path of a saved `.npz`
        checkpoint (loaded on every call). None creates one from `stain_norm_method`
        and `stain_norm_reference`.
      stain_norm_reference: Mapping with the optional keys `dataset_level` and
        `slide_level`, each a CSV path or None; other keys are ignored.
        `dataset_level` gives the target of a created normalizer, from the first row;
        it is ignored if `stain_normalizer` is given. `slide_level` gives the source
        values of the slide, from the row whose `slide` column matches the slide id,
        or the first row without an id. See `load_dataset_reference` and
        `load_slide_reference` for the columns.
    """

    green: bool
    grays: bool
    redPen: bool
    greenPen: bool
    bluePen: bool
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

        The key `remove_microtome_artifacts` is ignored if its value is false. The
        values are not checked.

        Args:
          mapping: Setting names and values. All settings of the class are required
            except `stain_normalizer` and `stain_norm_reference`.
        Returns:
          A new config.
        Raises:
          ValueError: If required keys are missing, unknown keys are present, or
            `remove_microtome_artifacts` is true.
        """
        values = {key: mapping[key] for key in mapping}
        if values.pop("remove_microtome_artifacts", False):
            raise ValueError(
                "The microtome filter was removed; set remove_microtome_artifacts "
                "to False or delete the key"
            )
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
        """Load a config from a YAML file (needs the optional `yaml` extra).

        The file holds one mapping of settings, read like in `from_dict`.

        Args:
          path: Path of the YAML file.
        Returns:
          A new config.
        Raises:
          ImportError: If PyYAML is not installed.
          OSError: If the file cannot be read, for example if it does not exist.
          yaml.YAMLError: If the file is not valid YAML.
          ValueError: If the file does not contain a mapping, or in the cases listed in
            `from_dict`.
        """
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
