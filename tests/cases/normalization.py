"""Reference cases for stain normalization."""

import numpy as np
from reftools import inputs
from reftools.cases import RefCase

from he_preprocessing.normalization import macenko, utils, vahadane

_U = "he_preprocessing.normalization.stain_utils."
_RUIFROK_HE = utils.normalize_rows(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]]))


def _standardize_brightness(images, name, **kwargs):
    # A black tile has a default lightness divisor of zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        return utils.standardize_brightness(images[name], **kwargs)


def _normalize_rows(_images, _name):
    # The zero row is captured as NaNs.
    with np.errstate(invalid="ignore"):
        return utils.normalize_rows(
            np.array([[3.0, 4.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        )


SYNTHETIC = [
    RefCase(
        "get_concentrations",
        "ruifrok",
        inputs.HEAVY,
        lambda i, n: utils.get_concentrations(i[n], _RUIFROK_HE),
    ),
    RefCase(
        "get_concentrations",
        "ruifrok_lamda0.1",
        inputs.HEAVY,
        lambda i, n: utils.get_concentrations(i[n], _RUIFROK_HE, lamda=0.1),
    ),
    RefCase(
        _U + "standardize_brightness", "default", inputs.HEAVY, _standardize_brightness
    ),
    RefCase(
        _U + "standardize_brightness",
        "p200",
        inputs.HEAVY,
        lambda i, n: _standardize_brightness(i, n, percentile=200),
    ),
    RefCase(
        _U + "remove_zeros",
        "default",
        inputs.HEAVY,
        lambda i, n: utils.remove_zeros(i[n]),
    ),
    RefCase(
        _U + "RGB_to_OD", "default", inputs.HEAVY, lambda i, n: utils.RGB_to_OD(i[n])
    ),
    RefCase(
        "OD_to_RGB",
        "default",
        inputs.HEAVY,
        lambda i, n: utils.OD_to_RGB(utils.RGB_to_OD(i[n])),
    ),
    RefCase(_U + "normalize_rows", "default", None, _normalize_rows),
    RefCase(
        _U + "notwhite_mask",
        "default",
        inputs.ALL,
        lambda i, n: utils.notwhite_mask(i[n]),
    ),
    RefCase(
        _U + "notwhite_mask",
        "thresh0.9",
        inputs.ALL,
        lambda i, n: utils.notwhite_mask(i[n], thresh=0.9),
    ),
    RefCase(_U + "sign", "x3", None, lambda _i, _n: utils.sign(3)),
    RefCase(_U + "sign", "x-2.5", None, lambda _i, _n: utils.sign(-2.5)),
    RefCase(_U + "sign", "x0", None, lambda _i, _n: utils.sign(0)),
]


def _macenko_direct(images, name, what, fixed=False):
    kwargs = {}
    if fixed:
        kwargs.update(
            dataset_stain_matrix_reference=_RUIFROK_HE.copy(),
            dataset_maxC_reference=np.array([[1.2, 0.8]]),
        )
    normalizer = macenko.Normalizer(**kwargs)
    normalizer.fit(images["he_01"])
    if what == "hematoxylin":
        return normalizer.hematoxylin(images[name])
    result = {
        "target_stains": normalizer.target_stains(),
        "maxC": normalizer.get_99_percentile_saturation_vector(),
        "he": normalizer.get_he_vector(),
    }
    if fixed:
        with np.errstate(divide="ignore", invalid="ignore"):
            result["transformed"] = normalizer.transform(
                images[name], slide_stain_matrix_reference=_RUIFROK_HE
            )
    return result


_MAC = "he_preprocessing.normalization.stainNorm_Macenko."
_MAC_WHITE_ERRORS = {
    image: "Legacy stain matrix estimation failed on this input (S46)"
    for image in ("white", "near_white", "no_tissue")
}

SYNTHETIC += [
    RefCase(
        _MAC + "get_stain_matrix",
        "default",
        inputs.ALL,
        lambda i, n: macenko.get_stain_matrix(i[n]),
        no_reference=_MAC_WHITE_ERRORS,
    ),
    RefCase(
        _MAC + "get_stain_matrix",
        "beta0.3_alpha5",
        inputs.ALL,
        lambda i, n: macenko.get_stain_matrix(i[n], beta=0.3, alpha=5),
        no_reference=_MAC_WHITE_ERRORS,
    ),
    RefCase(
        "macenko_normalizer",
        "hematoxylin",
        inputs.NORM,
        lambda i, n: _macenko_direct(i, n, "hematoxylin"),
        no_reference={"white": _MAC_WHITE_ERRORS["white"]},
    ),
    RefCase(
        "macenko_normalizer",
        "target",
        ("he_01",),
        lambda i, n: _macenko_direct(i, n, "target"),
    ),
    RefCase(
        "macenko_normalizer",
        "fixed_matrices",
        inputs.NORM,
        lambda i, n: _macenko_direct(i, n, "target", fixed=True),
    ),
    RefCase(
        "macenko_normalizer_bad_refs",
        "default",
        None,
        lambda _i, _n: macenko.Normalizer(
            dataset_stain_matrix_reference=_RUIFROK_HE.copy()
        ),
        no_reference={"noinput": "Legacy constructor raised; covered by a unit test"},
    ),
]


def _vahadane_fixed_matrices(images, name):
    normalizer = vahadane.Normalizer(dataset_stain_matrix_reference=_RUIFROK_HE.copy())
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "stain_vectors": normalizer.get_stain_vectors(),
            "target_stains": normalizer.target_stains(),
            "transformed": normalizer.transform(
                images[name], slide_stain_matrix_reference=_RUIFROK_HE
            ),
        }


# S55 will register the trainDL-dependent stain estimates and the direct
# hematoxylin and target variants, including old ok and nondeterministic keys.
SYNTHETIC += [
    RefCase(
        "vahadane_normalizer",
        "fixed_matrices",
        inputs.NORM,
        _vahadane_fixed_matrices,
    ),
]
