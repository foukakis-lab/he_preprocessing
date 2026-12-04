"""
Uses the spams package:

http://spams-devel.gforge.inria.fr/index.html

Use with python via e.g https://anaconda.org/conda-forge/python-spams
"""

from __future__ import division
import spams
from he_preprocessing.imageops import build_stack  # noqa: F401
from he_preprocessing.io import read_image  # noqa: F401
from he_preprocessing.normalization.utils import (  # noqa: F401
    OD_to_RGB,
    RGB_to_OD,
    normalize_rows,
    notwhite_mask,
    remove_zeros,
    sign,
    standardize_brightness,
)


def get_concentrations(I, stain_matrix, lamda=0.01, numThreads=1):
    """
    Get concentrations, a npix x 2 matrix
    :param I:
    :param stain_matrix: a 2x3 stain matrix
    :return:
    """
    OD = RGB_to_OD(I).reshape((-1, 3))
    return (
        spams.lasso(
            OD.T,
            D=stain_matrix.T,
            mode=2,
            lambda1=lamda,
            pos=True,
            numThreads=numThreads,
        )
        .toarray()
        .T
    )
