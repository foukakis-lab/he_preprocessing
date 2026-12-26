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
    "he_preprocessing.utils.image.get_slide_tissue_mask": (
        "dropped by owner (S32): slide tissue mask, not ported"
    ),
    "he_preprocessing.utils.image.get_thumbnail": (
        "dropped by owner (S32): slide thumbnail helper, not ported"
    ),
    "he_preprocessing.utils.image.get_tissue_centered": (
        "dropped by owner (S32): slide tissue-centered helper, not ported"
    ),
    "open_slide": ("dropped by owner (S32): slide opener, not ported"),
    "open_slide_missing": (
        "dropped by owner (S32): slide opener (missing file), not ported"
    ),
    "he_preprocessing.normalization.stain_norm.custom_macenko": "dropped by owner (Q7)",
    "norm_custom_macenko": "dropped by owner (Q7)",
    "he_preprocessing.filter.filter.mask_percentage_text": (
        "dropped by owner (S42): callers own pipeline output and labels"
    ),
    "he_preprocessing.filter.filter.get_microtome_artifact": (
        "dropped by owner (S62): microtome filter removed"
    ),
    "open_image": ("dropped by owner (S63): use Pillow"),
    "open_image_missing": ("dropped by owner (S63): use Pillow"),
    "open_image_np": ("dropped by owner (S63): use Pillow"),
    "he_preprocessing.utils.image.np_to_pil": ("dropped by owner (S63): use Pillow"),
    "np_to_pil_bool": ("dropped by owner (S63): use Pillow"),
    "np_to_pil_float": ("dropped by owner (S63): use Pillow"),
    "pil_to_np": ("dropped by owner (S63): use np.asarray"),
    "build_stack": ("dropped by owner (S63): use np.stack"),
    "he_preprocessing.utils.image.bw_histogram": (
        "dropped by owner (S63): histogram helper removed"
    ),
    "he_preprocessing.filter.filter.bw_histogram": (
        "dropped by owner (S63): histogram helper removed"
    ),
    "ut_bw_histogram_gray": ("dropped by owner (S63): histogram helper removed"),
    "he_preprocessing.filter.filter.otsu_threshold": (
        "dropped by owner (S63): Otsu helpers removed"
    ),
    "he_preprocessing.filter.filter.tissue_percent_otsu": (
        "dropped by owner (S63): Otsu helpers removed"
    ),
    "he_preprocessing.filter.filter.background_percent_otsu": (
        "dropped by owner (S63): Otsu helpers removed"
    ),
    "he_preprocessing.utils.image.normalize_per_tissue_area": (
        "dropped by owner (S63): moved into is_blurry"
    ),
    # S42 also drops save_filtered_image, which the manifest already skips.
}
