"""Colour-space conversions and simple intensity filters."""

import logging
import time

import numpy as np
import skimage.color as sk_color
import skimage.exposure as sk_exposure
import skimage.filters as sk_filters
import skimage.morphology as sk_morphology

logger = logging.getLogger(__name__)


def rgb2hed(np_img: np.ndarray) -> np.ndarray:
    """
    Filter RGB channels to HED (Hematoxylin - Eosin - Diaminobenzidine) channels.
    Args:
      np_img: RGB image as a NumPy array.
    Returns:
      NumPy array (float or uint8) with HED channels.
    """
    return sk_color.rgb2hed(np_img)


def hed2rgb(np_img: np.ndarray) -> np.ndarray:
    """
    Filter HED channels to RGB.
    Args:
      np_img: HED image as a NumPy array.
    Returns:
      NumPy array (float or uint8) with RGB channels.
    """
    return sk_color.hed2rgb(np_img)


def rgb2hsd(X: np.ndarray) -> np.ndarray:
    """
    Filter RGB channels to HSD (Hue, Saturation, Density).
    Ref:
        der Laak et al. Hue-Saturation-Density (HSD) Model for Stain Recognition
        in Digital Images From Transmitted Light Microscopy

    Args:
        X: RGB array of shape (..., 3), e.g. a tile (H, W, 3) or a batch
            (N, H, W, 3). uint8 input is scaled to [0, 1] (divided by 255);
            float input is expected to be in [0, 1]. X is not modified.

    Returns:
        Array with the same leading shape and channels (D, cx, cy).
    """
    if X.dtype == np.uint8:
        X = X.astype(np.float64) / 255.0
    else:
        X = X.copy()
    eps = np.finfo(float).eps
    X[np.where(X == 0.0)] = eps

    OD = -np.log(X / 1.0)
    D = np.mean(OD, -1)
    D[np.where(D == 0.0)] = eps

    cx = OD[..., 0] / (D) - 1.0
    cy = (OD[..., 1] - OD[..., 2]) / (np.sqrt(3.0) * D)

    D = np.expand_dims(D, -1)
    cx = np.expand_dims(cx, -1)
    cy = np.expand_dims(cy, -1)

    X_HSD = np.concatenate((D, cx, cy), -1)
    return X_HSD


def hsd2rgb(X_HSD: np.ndarray) -> np.ndarray:
    X_HSD_0 = X_HSD[..., 0]
    X_HSD_1 = X_HSD[..., 1]
    X_HSD_2 = X_HSD[..., 2]
    D_R = np.expand_dims(np.multiply(X_HSD_1 + 1, X_HSD_0), 2)
    D_G = np.expand_dims(
        np.multiply(0.5 * X_HSD_0, 2 - X_HSD_1 + np.sqrt(3.0) * X_HSD_2), 2
    )
    D_B = np.expand_dims(
        np.multiply(0.5 * X_HSD_0, 2 - X_HSD_1 - np.sqrt(3.0) * X_HSD_2), 2
    )

    X_OD = np.concatenate((D_R, D_G, D_B), axis=2)
    X_RGB = 1.0 * np.exp(-X_OD)
    return X_RGB


def rgb2hsv(np_img: np.ndarray) -> np.ndarray:
    """
    Filter RGB channels to HSV (Hue, Saturation, Value).
    Args:
      np_img: RGB image as a NumPy array.
    Returns:
      Image as NumPy array in HSV representation.
    """
    return sk_color.rgb2hsv(np_img)


def hsv2rgb(np_img: np.ndarray) -> np.ndarray:
    """
    Filter HSV channels to RGB.
    Args:
      np_img: HSV image as a NumPy array.
    Returns:
      Image as NumPy array in RGB representation.
    """
    return sk_color.hsv2rgb(np_img)


def invert(np_img: np.ndarray) -> np.ndarray:
    """
    Invert image array (black->white, white->black)
    Args:
      np_img: RGB Image as a NumPy array.
    Returns:
      Inverted image.
    """
    if np_img.dtype == int or np_img.dtype == np.uint8:
        inverted = 255 - np_img
    else:
        inverted = 255 - (np_img * 255).astype("uint8")
    return inverted


def contrast_stretch(np_img: np.ndarray, low: int = 40, high: int = 60) -> np.ndarray:
    """
    Filter image (gray or RGB) using contrast stretching to increase contrast
    in image based on the intensities in a specified range.
    Args:
      np_img: Image as a NumPy array (gray or RGB).
      low: Range low value (0 to 255).
      high: Range high value (0 to 255).
    Returns:
      Image as NumPy array with contrast enhanced.
    """
    low_p, high_p = np.percentile(np_img, (low * 100 / 255, high * 100 / 255))
    contrast_stretch = sk_exposure.rescale_intensity(np_img, in_range=(low_p, high_p))
    return contrast_stretch


def rgb2gray(np_img: np.ndarray) -> np.ndarray:
    """
    Convert an RGB NumPy array to a grayscale NumPy array.
    Shape (h, w, c) to (h, w).
    Args:
      np_img: RGB Image as a NumPy array.
    Returns:
      Grayscale image as NumPy array with shape (h, w).
    """
    gray = sk_color.rgb2gray(np_img)
    gray = (gray * 255).astype("uint8")
    return gray


def rgb2od(np_img: np.ndarray) -> np.ndarray:
    """
    Convert a rgb image from rgb to optical density
    Args:
      np_img: A 3D NumPy array of shape (tile_size, tile_size, channels).
    Returns:
      A 3D NumPy array of shape (tile_size, tile_size, channels) representing
      optical density values.
    """
    np_img = np_img.copy()
    mask = np_img == 0
    np_img[mask] = 1
    return np.maximum(-1 * np.log(np_img / 255), 1e-6)


def od2rgb(OD: np.ndarray) -> np.ndarray:
    """
    Convert from optical density (OD_RGB) to RGB.
    RGB = 255 * exp(-1*OD_RGB)
    :param OD: Optical denisty RGB image.
    :return: Image RGB uint8.
    """
    assert OD.min() >= 0, "Negative optical density."
    OD = np.maximum(OD, 1e-6)
    return (255 * np.exp(-1 * OD)).astype(np.uint8)


def filter_rgb_to_grayscale(
    np_img: np.ndarray, output_type: str = "uint8", debug: bool = False
) -> np.ndarray:
    """
    Convert an RGB NumPy array to a grayscale NumPy array.

    Shape (h, w, c) to (h, w).

    Args:
      np_img: RGB Image as a NumPy array.
      output_type: Type of array to return (float or uint8).
      debug: Show debug info if True.

    Returns:
      Grayscale image as NumPy array with shape (h, w).
    """
    if debug:
        start = time.perf_counter()
    # # Another common RGB ratio possibility: [0.299, 0.587, 0.114]
    # grayscale = np.dot(np_img[..., :3], [0.2125, 0.7154, 0.0721])
    grayscale = rgb2gray(np_img)
    if output_type == "float":
        grayscale = grayscale / 255.0
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Gray: shape=%s dtype=%s (%.3f s)",
            grayscale.shape,
            grayscale.dtype,
            elapsed,
        )
    return grayscale


def filter_invert(
    np_img: np.ndarray, output_type: str = "uint8", debug: bool = False
) -> np.ndarray:
    """
    Invert image array (black->white, white->black)

    Args:
      np_img: RGB Image as a NumPy array.
      output_type: Type of array to return (float or uint8).
      debug: Show debug info if True.

    Returns:
      Inverted image.
    """
    if debug:
        start = time.perf_counter()
    inverted = invert(np_img)
    if output_type == "float":
        inverted = (inverted / 255).astype("float")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Inverted: shape=%s dtype=%s (%.3f s)",
            inverted.shape,
            inverted.dtype,
            elapsed,
        )
    return inverted


def filter_contrast_stretch(
    np_img: np.ndarray, low: int = 40, high: int = 60, debug: bool = False
) -> np.ndarray:
    """
    Filter image (gray or RGB) using contrast stretching to increase contrast
    in image based on the intensities in a specified range.

    Args:
      np_img: Image as a NumPy array (gray or RGB).
      low: Range low value (0 to 255).
      high: Range high value (0 to 255).
      debug: Show debug info if True.

    Returns:
      Image as NumPy array with contrast enhanced.
    """
    if debug:
        start = time.perf_counter()
    stretched = contrast_stretch(np_img, low, high)
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Contrast Stretch: shape=%s dtype=%s (%.3f s)",
            stretched.shape,
            stretched.dtype,
            elapsed,
        )
    return stretched


def filter_histogram_equalization(
    np_img: np.ndarray,
    nbins: int = 256,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Filter image (gray or RGB) using histogram equalization to increase
    contrast in image.

    Args:
      np_img: Image as a NumPy array (gray or RGB).
      nbins: Number of histogram bins.
      output_type: Type of array to return (float or uint8).
      debug: Show debug info if True.

    Returns:
       NumPy array with contrast enhanced by histogram equalization:
       float64 in [0, 1] if output_type is "float" (whatever the input dtype),
       otherwise uint8 (the float result multiplied once by 255).
    """
    if debug:
        start = time.perf_counter()
    # if uint8 type and nbins is specified, convert to float so that nbins can
    # be a value besides 256
    if np_img.dtype == "uint8" and nbins != 256:
        np_img = np_img / 255
    hist_equ = sk_exposure.equalize_hist(np_img, nbins=nbins)
    if output_type != "float":
        hist_equ = (hist_equ * 255).astype("uint8")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Hist Equalization: shape=%s dtype=%s (%.3f s)",
            hist_equ.shape,
            hist_equ.dtype,
            elapsed,
        )
    return hist_equ


def filter_adaptive_equalization(
    np_img: np.ndarray,
    nbins: int = 256,
    clip_limit: float = 0.01,
    output_type: str = "uint8",
    debug: bool = False,
) -> np.ndarray:
    """
    Filter image (gray or RGB) using adaptive equalization to increase contrast
    in image, where contrast in local regions is enhanced.

    Args:
      np_img: Image as a NumPy array (gray or RGB).
      nbins: Number of histogram bins.
      clip_limit: Clipping limit where higher value increases contrast.
      output_type: Type of array to return (float or uint8).
      debug: Show debug info if True.

    Returns:
       NumPy array (float or uint8) with contrast enhanced by adaptive
       equalization.
    """
    if debug:
        start = time.perf_counter()
    adapt_equ = sk_exposure.equalize_adapthist(
        np_img, nbins=nbins, clip_limit=clip_limit
    )
    if output_type != "float":
        adapt_equ = (adapt_equ * 255).astype("uint8")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Adapt Equalization: shape=%s dtype=%s (%.3f s)",
            adapt_equ.shape,
            adapt_equ.dtype,
            elapsed,
        )
    return adapt_equ


def filter_local_equalization(
    np_img: np.ndarray, disk_size: int = 50, debug: bool = False
) -> np.ndarray:
    """
    Filter image (gray) using local equalization, which uses local histograms
    based on the disk structuring element.

    Args:
      np_img: Image as a NumPy array.
      disk_size: Radius of the disk structuring element used for the local
        histograms.
      debug: Show debug info if True.

    Returns:
      NumPy array with contrast enhanced using local equalization.
    """
    if debug:
        start = time.perf_counter()
    if np_img.shape[-1] == 3:
        np_img = rgb2gray(np_img)
    local_equ = sk_filters.rank.equalize(
        np_img, footprint=sk_morphology.disk(disk_size)
    )
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "Local Equalization: shape=%s dtype=%s (%.3f s)",
            local_equ.shape,
            local_equ.dtype,
            elapsed,
        )
    return local_equ


def filter_rgb_to_hed(
    np_img: np.ndarray, output_type: str = "uint8", debug: bool = False
) -> np.ndarray:
    """
    Filter RGB channels to HED (Hematoxylin - Eosin - Diaminobenzidine) channels.
    Args:
      np_img: RGB image as a NumPy array.
      output_type: Type of array to return (float or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array (float or uint8) with HED channels.
    """
    if debug:
        start = time.perf_counter()
    hed = rgb2hed(np_img)
    if output_type == "float":
        hed = sk_exposure.rescale_intensity(hed, out_range=(0.0, 1.0))
    else:
        hed = (sk_exposure.rescale_intensity(hed, out_range=(0, 255))).astype("uint8")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "RGB to HED: shape=%s dtype=%s (%.3f s)", hed.shape, hed.dtype, elapsed
        )
    return hed


def filter_rgb_to_hsd(np_img: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Filter RGB channels to HSD (Hue, Saturation, Density).
    Ref:
        der Laak et al. Hue-Saturation-Density (HSD) Model for Stain
        Recognition in Digital Images From Transmitted Light Microscopy
    Args:
      np_img: RGB image as a NumPy array.
      debug: Show debug info if True.
    Returns:
      Image as NumPy array in HSD representation.
    """
    if debug:
        start = time.perf_counter()
    hsd = rgb2hsd(np_img)
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "RGB to HSD: shape=%s dtype=%s (%.3f s)", hsd.shape, hsd.dtype, elapsed
        )
    return hsd


def filter_hsd_to_rgb(np_img: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Filter HSD channels to RGB.
    Ref:
        der Laak et al. Hue-Saturation-Density (HSD) Model for Stain
        Recognition in Digital Images From Transmitted Light Microscopy
    Args:
      np_img: HSD image as a NumPy array.
      debug: Show debug info if True.
    Returns:
      Image as NumPy array in RGB representation.
    """
    if debug:
        start = time.perf_counter()
    rgb = hsd2rgb(np_img)
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "HSD to RGB: shape=%s dtype=%s (%.3f s)", rgb.shape, rgb.dtype, elapsed
        )
    return rgb


def filter_rgb_to_hsv(np_img: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Filter RGB channels to HSV (Hue, Saturation, Value).
    Args:
      np_img: RGB image as a NumPy array.
      debug: Show debug info if True.
    Returns:
      Image as NumPy array in HSV representation.
    """
    if debug:
        start = time.perf_counter()
    hsv = rgb2hsv(np_img)
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "RGB to HSV: shape=%s dtype=%s (%.3f s)", hsv.shape, hsv.dtype, elapsed
        )
    return hsv


def filter_hsv_to_h(
    hsv: np.ndarray,
    flatten: bool = False,
    output_type: str = "int",
    debug: bool = False,
) -> np.ndarray:
    """
    Obtain hue values from HSV NumPy array as a 1-dimensional array. If output
    as an int array, the original float values are multiplied by 360 for their
    degree equivalents for simplicity. For more information, see
    https://en.wikipedia.org/wiki/HSL_and_HSV
    Args:
      hsv: HSV image as a NumPy array.
      flatten: Control whether hue channel is flattened.
      output_type: Type of array to return (float or int).
      display_np_info: If True, display NumPy array info and filter time.
      debug: Show debug info if True.
    Returns:
      Hue values (float or int) as a 1-dimensional NumPy array.
    """
    if debug:
        start = time.perf_counter()
    h = hsv[:, :, 0]
    if flatten:
        h = h.flatten()
    if output_type == "int":
        h = h * 360
        h = h.astype("int")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "HSV to H: shape=%s dtype=%s (%.3f s)", hsv.shape, hsv.dtype, elapsed
        )
    return h


def filter_hsv_to_s(
    hsv: np.ndarray, flatten: bool = False, debug: bool = False
) -> np.ndarray:
    """
    Experimental HSV to S (saturation).
    Args:
      hsv:  HSV image as a NumPy array.
      flatten: Control whether hue channel is flattened.
      debug: Show debug info if True.
    Returns:
      Saturation values as a 1-dimensional NumPy array.
    """
    if debug:
        start = time.perf_counter()
    s = hsv[:, :, 1]
    if flatten:
        s = s.flatten()
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "HSV to S: shape=%s dtype=%s (%.3f s)", hsv.shape, hsv.dtype, elapsed
        )
    return s


def filter_hsv_to_v(
    hsv: np.ndarray, flatten: bool = False, debug: bool = False
) -> np.ndarray:
    """
    Experimental HSV to V (value).
    Args:
      hsv:  HSV image as a NumPy array.
      flatten: Control whether hue channel is flattened.
      debug: Show debug info if True.
    Returns:
      Value values as a 1-dimensional NumPy array.
    """
    if debug:
        start = time.perf_counter()
    v = hsv[:, :, 2]
    if flatten:
        v = v.flatten()
    if debug:
        elapsed = time.perf_counter() - start
        # The old label said "HSV to S" here; kept verbatim (a move).
        logger.debug(
            "HSV to S: shape=%s dtype=%s (%.3f s)", hsv.shape, hsv.dtype, elapsed
        )
    return v


def filter_hed_to_hematoxylin(
    np_img: np.ndarray, output_type: str = "uint8", debug: bool = False
) -> np.ndarray:
    """
    Obtain Hematoxylin channel from HED NumPy array and rescale it (for example, to
    0 to 255 for uint8) for increased contrast.
    Args:
      np_img: HED image as a NumPy array.
      output_type: Type of array to return (float or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array for Hematoxylin channel.
    """
    if debug:
        start = time.perf_counter()
    hema = np_img[:, :, 0]
    if output_type == "float":
        hema = sk_exposure.rescale_intensity(hema, out_range=(0.0, 1.0))
    else:
        hema = (sk_exposure.rescale_intensity(hema, out_range=(0, 255))).astype("uint8")
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "HED to Hematoxylin: shape=%s dtype=%s (%.3f s)",
            hema.shape,
            hema.dtype,
            elapsed,
        )
    return hema


def filter_hed_to_eosin(
    np_img: np.ndarray, output_type: str = "uint8", debug: bool = False
) -> np.ndarray:
    """
    Obtain Eosin channel from HED NumPy array and rescale it (for example, to
    0 to 255 for uint8) for increased contrast.
    Args:
      np_img: HED image as a NumPy array.
      output_type: Type of array to return (float or uint8).
      debug: Show debug info if True.
    Returns:
      NumPy array for Eosin channel.
    """
    if debug:
        start = time.perf_counter()
    eosin = np_img[:, :, 1]
    if output_type == "float":
        eosin = sk_exposure.rescale_intensity(eosin, out_range=(0.0, 1.0))
    else:
        eosin = (sk_exposure.rescale_intensity(eosin, out_range=(0, 255))).astype(
            "uint8"
        )
    if debug:
        elapsed = time.perf_counter() - start
        logger.debug(
            "HED to Eosin: shape=%s dtype=%s (%.3f s)",
            eosin.shape,
            eosin.dtype,
            elapsed,
        )
    return eosin


def rgb_to_hues(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB NumPy array to 1-dimensional array of hue values (HSV H values
    in degrees).

    Args:
      rgb: RGB image as a NumPy array

    Returns:
      1-dimensional array of hue values in degrees
    """
    # Moved unchanged: `filter` is the Python builtin here (as in the old
    # module), so this raises AttributeError. S21 fixes it.
    hsv = filter.filter_rgb_to_hsv(rgb, debug=False)  # type: ignore[attr-defined]
    h = filter.filter_hsv_to_h(hsv, debug=False)  # type: ignore[attr-defined]
    return h  # type: ignore[no-any-return]
