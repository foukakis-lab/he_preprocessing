"""
Uses the spams package:

http://spams-devel.gforge.inria.fr/index.html

Use with python via e.g https://anaconda.org/conda-forge/python-spams
"""

from __future__ import division
import numpy as np
import spams
import matplotlib.pyplot as plt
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


def show_colors(C):
    """
    Shows rows of C as colors (RGB)
    :param C:
    :return:
    """
    n = C.shape[0]
    for i in range(n):
        if C[i].max() > 1.0:
            plt.plot([0, 1], [n - 1 - i, n - 1 - i], c=C[i] / 255, linewidth=20)
        else:
            plt.plot([0, 1], [n - 1 - i, n - 1 - i], c=C[i], linewidth=20)
        plt.axis("off")
        plt.axis([0, 1, -1, n])


def show(image, now=True, fig_size=(10, 10)):
    """
    Show an image (np.array).
    Caution! Rescales image to be in range [0,1].
    :param image:
    :param now:
    :param fig_size:
    :return:
    """
    image = image.astype(np.float32)
    m, M = image.min(), image.max()
    if fig_size is not None:
        plt.rcParams["figure.figsize"] = (fig_size[0], fig_size[1])
    plt.imshow((image - m) / (M - m), cmap="gray")
    plt.axis("off")
    if now is True:
        plt.show()


def patch_grid(ims, width=5, sub_sample=None, rand=False, save_name=None):
    """
    Display a grid of patches
    :param ims:
    :param width:
    :param sub_sample:
    :param rand:
    :return:
    """
    N0 = np.shape(ims)[0]
    if sub_sample is None:
        N = N0
        stack = ims
    elif sub_sample is not None and rand is False:
        N = sub_sample
        stack = ims[:N]
    elif sub_sample is not None and rand is True:
        N = sub_sample
        idx = np.random.choice(range(N), sub_sample, replace=False)
        stack = ims[idx]
    height = np.ceil(float(N) / width).astype(np.uint16)
    plt.rcParams["figure.figsize"] = (18, (18 / width) * height)
    plt.figure()
    for i in range(N):
        plt.subplot(height, width, i + 1)
        im = stack[i]
        show(im, now=False, fig_size=None)
    if save_name is not None:
        plt.savefig(save_name)
    plt.show()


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
