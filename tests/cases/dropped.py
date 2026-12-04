"""Reference entries for functions the owner dropped (not ported)."""

NOT_COMPARED = {
    "locate_file": "dropped by owner (Q5): locate_file removed, not ported",
    "locate_file_nomatch": "dropped by owner (Q5): locate_file removed, not ported",
    "he_preprocessing.filter.filter.filter_local_otsu_threshold": (
        "dropped by owner (2026-12-04): returned the local Otsu threshold map, "
        "never a mask; unused"
    ),
    "generate_tile_cell_mask": "dropped by owner (S27): QuPath tile CSV mask generator",
    "generate_cell_mask": "dropped by owner (S27): QuPath core CSV mask generator",
    "he_preprocessing.filter.filter.draw_tiles": (
        "dropped by owner (S28): display belongs in another library"
    ),
    "overlay_mask_bool": ("dropped by owner (S28): display belongs in another library"),
    "overlay_mask_uint8": (
        "dropped by owner (S28): display belongs in another library"
    ),
    "he_preprocessing.filter.filter.apply_filters_to_slide": (
        "dropped by owner (S29): whole-slide filtering, not ported"
    ),
    "he_preprocessing.utils.image.select_slide_level": (
        "dropped by owner (S29): slide level selection, not ported"
    ),
    "he_preprocessing.utils.image.open_slide_np": (
        "dropped by owner (S29): slide-to-array opener, not ported"
    ),
    "deepzoom": ("dropped by owner (S29): DeepZoom tile generator helpers, not ported"),
    "slide_to_scaled_pil_image": (
        "dropped by owner (S29): slide-to-scaled-PIL helper, not ported"
    ),
    "he_preprocessing.utils.image.slide_to_scaled_np_image": (
        "dropped by owner (S29): slide-to-scaled-array helper, not ported"
    ),
    "he_preprocessing.utils.image.small_to_large_mapping": (
        "dropped by owner (S29): small-to-large pixel mapping, not ported"
    ),
}
