"""Color space conversions, grayscale conversion, inversion and contrast filters."""

import logging

import numpy as np
import skimage.color as sk_color
import skimage.exposure as sk_exposure
import skimage.filters as sk_filters
import skimage.morphology as sk_morphology

logger = logging.getLogger(__name__)


def rgb2hed(np_img: np.ndarray) -> np.ndarray:
    """Convert an RGB image to HED (hematoxylin, eosin, DAB) channels.

    Args:
      np_img: RGB array of shape (..., 3). uint8 in [0, 255] or float in [0, 1].
    Returns:
      Float array of the same shape with the H, E and D channels. The values are
      not negative and are not limited to 1.
    """
    return sk_color.rgb2hed(np_img)


def hed2rgb(np_img: np.ndarray) -> np.ndarray:
    """Convert HED (hematoxylin, eosin, DAB) channels to RGB.

    Args:
      np_img: HED array of shape (..., 3).
    Returns:
      Float RGB array of the same shape, with values in [0, 1].
    """
    return sk_color.hed2rgb(np_img)


def rgb2hsd(X: np.ndarray) -> np.ndarray:
    """Convert RGB to HSD (hue, saturation, density).

    The optical density of each channel is `-ln(value)`, with the value in [0, 1].
    `D` is the mean optical density of the three channels, `cx = OD_R / D - 1` and
    `cy = (OD_G - OD_B) / (sqrt(3) * D)`. Zero values are replaced by a very small
    number before the logarithm and before the division.

    Args:
      X: RGB array of shape (..., 3) with at least 2 dimensions, e.g. one image
        (H, W, 3) or a batch (N, H, W, 3). uint8 input is divided by 255. Float
        input must be in [0, 1]. The input is not modified.
    Returns:
      Float array of the same shape with the channels (D, cx, cy). For white pixels
      `D` and `cy` are about 0 and `cx` is -1.
    Ref:
      van der Laak et al. Hue-Saturation-Density (HSD) Model for Stain Recognition
      in Digital Images From Transmitted Light Microscopy.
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
    """Convert one HSD (hue, saturation, density) image to RGB.

    This is the reverse of `rgb2hsd`. It works for one image only. A batch
    (N, H, W, 3) gives no error, but the result has the wrong shape.

    Args:
      X_HSD: Array of shape (H, W, 3) with the channels (D, cx, cy).
    Returns:
      Float RGB array of shape (H, W, 3). Values are about [0, 1] for the output of
      `rgb2hsd`. They are not clipped and not converted to uint8.
    Ref:
      van der Laak et al. Hue-Saturation-Density (HSD) Model for Stain Recognition
      in Digital Images From Transmitted Light Microscopy.
    """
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
    """Convert an RGB image to HSV (hue, saturation, value).

    Args:
      np_img: RGB array of shape (..., 3). uint8 in [0, 255] or float in [0, 1].
    Returns:
      Float array of the same shape. For input in these ranges, all three channels
      are in [0, 1].
    """
    return sk_color.rgb2hsv(np_img)


def hsv2rgb(np_img: np.ndarray) -> np.ndarray:
    """Convert an HSV image to RGB.

    Args:
      np_img: HSV array of shape (..., 3), with values in [0, 1].
    Returns:
      Float RGB array of the same shape, with values in [0, 1].
    """
    return sk_color.hsv2rgb(np_img)


def invert(np_img: np.ndarray) -> np.ndarray:
    """Invert an image, so that black becomes white and white becomes black.

    uint8 and int64 (`int`) input is computed as `255 - value`. Every other dtype is
    treated as values in [0, 1]: it is multiplied by 255, converted to uint8 and
    then inverted. Other integer types, such as int16, therefore give wrong values.

    Args:
      np_img: Image array of any shape.
    Returns:
      Array of the same shape. It is int64 for int64 input and uint8 otherwise.
    """
    if np_img.dtype == int or np_img.dtype == np.uint8:
        inverted = 255 - np_img
    else:
        inverted = 255 - (np_img * 255).astype("uint8")
    return inverted


def contrast_stretch(np_img: np.ndarray, low: int = 40, high: int = 60) -> np.ndarray:
    """Increase the contrast by stretching a range between two percentiles.

    `low` and `high` are not intensity values. Each one is divided by 255 and used
    as a percentile of all values in the image (all channels together). So the
    default 40 and 60 are about the 16th and the 24th percentile. Values below the
    lower percentile become the minimum of the output range, and values above the
    upper percentile become the maximum. If both percentiles have the same value,
    every pixel gets that value and all contrast is lost.

    Args:
      np_img: Gray or color image of any shape.
      low: Lower percentile on a 0 to 255 scale. Must be smaller than `high`.
      high: Upper percentile on a 0 to 255 scale, at most 255.
    Returns:
      Array with the same shape and dtype. uint8 input is stretched to [0, 255],
      float input without negative values to [0, 1].
    """
    low_p, high_p = np.percentile(np_img, (low * 100 / 255, high * 100 / 255))
    contrast_stretch = sk_exposure.rescale_intensity(np_img, in_range=(low_p, high_p))
    return contrast_stretch


def rgb2gray(np_img: np.ndarray) -> np.ndarray:
    """Convert an RGB image to a uint8 grayscale image.

    The result is truncated, not rounded. So a gray pixel can become one level
    darker than its input value.

    Args:
      np_img: RGB array of shape (H, W, 3). uint8 in [0, 255] or float in [0, 1].
    Returns:
      uint8 array of shape (H, W), with values in [0, 255].
    """
    gray = sk_color.rgb2gray(np_img)
    gray = (gray * 255).astype("uint8")
    return gray


def rgb2od(np_img: np.ndarray) -> np.ndarray:
    """Convert RGB values to optical density.

    The optical density is `-ln(value / 255)`. A value of 0 is treated as 1. Results
    below 1e-6 are raised to 1e-6.

    Args:
      np_img: RGB array of any shape, with values on a 0 to 255 scale (also for
        float input). It is not modified.
    Returns:
      Float array of the same shape.
    """
    np_img = np_img.copy()
    mask = np_img == 0
    np_img[mask] = 1
    return np.maximum(-1 * np.log(np_img / 255), 1e-6)


def od2rgb(OD: np.ndarray) -> np.ndarray:
    """Convert optical density to uint8 RGB values.

    The RGB value is `255 * exp(-OD)`, with `OD` raised to at least 1e-6. The result
    is truncated, not rounded. So white becomes 254, and a round trip through
    `rgb2od` can change a value by 1.

    Args:
      OD: Optical density array of any shape. Values must not be negative.
    Returns:
      uint8 array of the same shape.
    Raises:
      AssertionError: If `OD` has a negative value.
    """
    assert OD.min() >= 0, "Negative optical density."
    OD = np.maximum(OD, 1e-6)
    return (255 * np.exp(-1 * OD)).astype(np.uint8)


def filter_rgb_to_grayscale(
    np_img: np.ndarray, output_type: str = "uint8"
) -> np.ndarray:
    """Convert an RGB image to grayscale, as uint8 or float.

    Args:
      np_img: RGB array of shape (H, W, 3). uint8 in [0, 255] or float in [0, 1].
      output_type: "float" gives values in [0, 1]. Any other value gives uint8.
    Returns:
      Array of shape (H, W). The float values are the uint8 values of `rgb2gray`
      divided by 255.
    """
    # # Another common RGB ratio possibility: [0.299, 0.587, 0.114]
    # grayscale = np.dot(np_img[..., :3], [0.2125, 0.7154, 0.0721])
    grayscale = rgb2gray(np_img)
    if output_type == "float":
        grayscale = grayscale / 255.0
    return grayscale


def filter_invert(np_img: np.ndarray, output_type: str = "uint8") -> np.ndarray:
    """Invert an image and choose the type of the result.

    Args:
      np_img: Image array of any shape. See `invert` for how each dtype is read.
      output_type: "float" divides the inverted values by 255. Any other value keeps
        the result of `invert`.
    Returns:
      Array of the same shape. It is float in [0, 1] for "float". Otherwise it is
      uint8, or int64 for int64 input.
    """
    inverted = invert(np_img)
    if output_type == "float":
        inverted = (inverted / 255).astype("float")
    return inverted


def filter_contrast_stretch(
    np_img: np.ndarray, low: int = 40, high: int = 60
) -> np.ndarray:
    """Increase the contrast of an image with `contrast_stretch`.

    `low` and `high` are percentiles on a 0 to 255 scale, not intensity values.

    Args:
      np_img: Gray or color image of any shape.
      low: Lower percentile on a 0 to 255 scale. Must be smaller than `high`.
      high: Upper percentile on a 0 to 255 scale, at most 255.
    Returns:
      Array with the same shape and dtype. See `contrast_stretch`.
    """
    stretched = contrast_stretch(np_img, low, high)
    return stretched


def filter_histogram_equalization(
    np_img: np.ndarray,
    nbins: int = 256,
    output_type: str = "uint8",
) -> np.ndarray:
    """Increase the contrast of an image with histogram equalization.

    One histogram is computed from all values, so the channels of a color image are
    not equalized separately.

    Args:
      np_img: Gray or color image.
      nbins: Number of histogram bins. uint8 input with a value other than 256 is
        first divided by 255, so that `nbins` has an effect. It is ignored for other
        integer types.
      output_type: "float" gives the float result. Any other value multiplies it by
        255 and converts it to uint8.
    Returns:
      Array of the same shape. It is float in [0, 1] for "float" (float32 for float32
      input, float64 for uint8 input), otherwise uint8.
    """
    # if uint8 type and nbins is specified, convert to float so that nbins can
    # be a value besides 256
    if np_img.dtype == "uint8" and nbins != 256:
        np_img = np_img / 255
    hist_equ = sk_exposure.equalize_hist(np_img, nbins=nbins)
    if output_type != "float":
        hist_equ = (hist_equ * 255).astype("uint8")
    return hist_equ


def filter_adaptive_equalization(
    np_img: np.ndarray,
    nbins: int = 256,
    clip_limit: float = 0.01,
    output_type: str = "uint8",
) -> np.ndarray:
    """Increase the local contrast of an image with adaptive equalization (CLAHE).

    For an RGB image, only the V (value) channel of HSV is equalized.

    Args:
      np_img: Gray image (H, W) or RGB image (H, W, 3). Float values must be in
        [-1, 1].
      nbins: Number of histogram bins.
      clip_limit: Contrast limit between 0 and 1. A higher value gives more contrast,
        but 0 means no limit.
      output_type: "float" gives the float result. Any other value multiplies it by
        255 and converts it to uint8.
    Returns:
      Array of the same shape, float in [0, 1] or uint8.
    """
    adapt_equ = sk_exposure.equalize_adapthist(
        np_img, nbins=nbins, clip_limit=clip_limit
    )
    if output_type != "float":
        adapt_equ = (adapt_equ * 255).astype("uint8")
    return adapt_equ


def filter_local_equalization(np_img: np.ndarray, disk_size: int = 50) -> np.ndarray:
    """Equalize each pixel with the histogram of a disk around it.

    Args:
      np_img: Gray image (H, W), or RGB image (H, W, 3), which is converted to
        grayscale first. Every array whose last dimension is 3 is treated as RGB,
        also a gray image that is 3 pixels wide. Float values must be in [-1, 1]
        and are converted to uint8. Boolean arrays are not supported.
      disk_size: Radius of the disk, in pixels.
    Returns:
      Array of shape (H, W). It is uint16 for uint16 gray input, and uint8 for uint8,
      float and RGB uint8 input.
    """
    if np_img.shape[-1] == 3:
        np_img = rgb2gray(np_img)
    local_equ = sk_filters.rank.equalize(
        np_img, footprint=sk_morphology.disk(disk_size)
    )
    return local_equ


def filter_rgb_to_hed(np_img: np.ndarray, output_type: str = "uint8") -> np.ndarray:
    """Convert RGB to HED channels and rescale them to a fixed range.

    The minimum and maximum of all three channels together are used for the
    rescaling, so the channels keep their relative strength. If all HED values are
    equal, they are only clipped to the output range.

    Args:
      np_img: RGB array of shape (..., 3). uint8 in [0, 255] or float in [0, 1].
      output_type: "float" gives values in [0, 1]. Any other value gives uint8 in
        [0, 255].
    Returns:
      Array of the same shape with the H, E and D channels.
    """
    hed = rgb2hed(np_img)
    if output_type == "float":
        hed = sk_exposure.rescale_intensity(hed, out_range=(0.0, 1.0))
    else:
        hed = (sk_exposure.rescale_intensity(hed, out_range=(0, 255))).astype("uint8")
    return hed


def filter_rgb_to_hsd(np_img: np.ndarray) -> np.ndarray:
    """Convert RGB to HSD (hue, saturation, density), same as `rgb2hsd`.

    Args:
      np_img: RGB array of shape (..., 3) with at least 2 dimensions. uint8 in
        [0, 255] or float in [0, 1].
    Returns:
      Float array of the same shape with the channels (D, cx, cy).
    Ref:
      van der Laak et al. Hue-Saturation-Density (HSD) Model for Stain Recognition
      in Digital Images From Transmitted Light Microscopy.
    """
    hsd = rgb2hsd(np_img)
    return hsd


def filter_hsd_to_rgb(np_img: np.ndarray) -> np.ndarray:
    """Convert one HSD image to RGB, same as `hsd2rgb`.

    It works for one image only. A batch gives a result with the wrong shape.

    Args:
      np_img: Array of shape (H, W, 3) with the channels (D, cx, cy).
    Returns:
      Float RGB array of shape (H, W, 3), with values about [0, 1].
    Ref:
      van der Laak et al. Hue-Saturation-Density (HSD) Model for Stain Recognition
      in Digital Images From Transmitted Light Microscopy.
    """
    rgb = hsd2rgb(np_img)
    return rgb


def filter_rgb_to_hsv(np_img: np.ndarray) -> np.ndarray:
    """Convert RGB to HSV (hue, saturation, value), same as `rgb2hsv`.

    Args:
      np_img: RGB array of shape (..., 3). uint8 in [0, 255] or float in [0, 1].
    Returns:
      Float array of the same shape, with values in [0, 1].
    """
    hsv = rgb2hsv(np_img)
    return hsv


def filter_hsv_to_h(
    hsv: np.ndarray,
    flatten: bool = False,
    output_type: str = "int",
) -> np.ndarray:
    """Get the hue channel of an HSV image, in degrees or as fractions.

    See https://en.wikipedia.org/wiki/HSL_and_HSV for the meaning of hue.

    Args:
      hsv: HSV array of shape (H, W, 3), with values in [0, 1].
      flatten: If True, return a 1-dimensional array.
      output_type: "int" multiplies the hue by 360 and truncates it to an integer
        (degrees). Any other value keeps the hue in [0, 1].
    Returns:
      Array of shape (H, W), or (H * W,) if `flatten` is True. If
      `output_type` is not "int" and `flatten` is False, it is a view of `hsv`, not a
      copy.
    """
    h = hsv[:, :, 0]
    if flatten:
        h = h.flatten()
    if output_type == "int":
        h = h * 360
        h = h.astype("int")
    return h


def filter_hsv_to_s(hsv: np.ndarray, flatten: bool = False) -> np.ndarray:
    """Get the saturation channel of an HSV image.

    Args:
      hsv: HSV array of shape (H, W, 3).
      flatten: If True, return a 1-dimensional array.
    Returns:
      Array of shape (H, W), or (H * W,) if `flatten` is True, with the dtype of
      `hsv`. With `flatten` False it is a view of `hsv`, not a copy.
    """
    s = hsv[:, :, 1]
    if flatten:
        s = s.flatten()
    return s


def filter_hsv_to_v(hsv: np.ndarray, flatten: bool = False) -> np.ndarray:
    """Get the value (brightness) channel of an HSV image.

    Args:
      hsv: HSV array of shape (H, W, 3).
      flatten: If True, return a 1-dimensional array.
    Returns:
      Array of shape (H, W), or (H * W,) if `flatten` is True, with the dtype of
      `hsv`. With `flatten` False it is a view of `hsv`, not a copy.
    """
    v = hsv[:, :, 2]
    if flatten:
        v = v.flatten()
    return v


def filter_hed_to_hematoxylin(
    np_img: np.ndarray, output_type: str = "uint8"
) -> np.ndarray:
    """Get the hematoxylin channel of an HED image and rescale it.

    The minimum and maximum of this channel are stretched to the output range. A
    channel with one single value is only clipped to that range.

    Args:
      np_img: HED array of shape (H, W, 3), e.g. from `rgb2hed`.
      output_type: "float" gives values in [0, 1]. Any other value gives uint8 in
        [0, 255].
    Returns:
      Array of shape (H, W).
    """
    hema = np_img[:, :, 0]
    if output_type == "float":
        hema = sk_exposure.rescale_intensity(hema, out_range=(0.0, 1.0))
    else:
        hema = (sk_exposure.rescale_intensity(hema, out_range=(0, 255))).astype("uint8")
    return hema


def filter_hed_to_eosin(np_img: np.ndarray, output_type: str = "uint8") -> np.ndarray:
    """Get the eosin channel of an HED image and rescale it.

    The minimum and maximum of this channel are stretched to the output range. A
    channel with one single value is only clipped to that range.

    Args:
      np_img: HED array of shape (H, W, 3), e.g. from `rgb2hed`.
      output_type: "float" gives values in [0, 1]. Any other value gives uint8 in
        [0, 255].
    Returns:
      Array of shape (H, W).
    """
    eosin = np_img[:, :, 1]
    if output_type == "float":
        eosin = sk_exposure.rescale_intensity(eosin, out_range=(0.0, 1.0))
    else:
        eosin = (sk_exposure.rescale_intensity(eosin, out_range=(0, 255))).astype(
            "uint8"
        )
    return eosin


def rgb_to_hues(rgb: np.ndarray) -> np.ndarray:
    """Get the hue of each pixel of an RGB image, in degrees.

    Args:
      rgb: RGB array of shape (H, W, 3). uint8 in [0, 255] or float in [0, 1].
    Returns:
      Integer array of shape (H, W) with the HSV hue times 360, truncated. The values
      are 0 to 359. Because of rounding, float input can also give 360, which means
      the same as 0.
    """
    hsv = filter_rgb_to_hsv(rgb)
    return filter_hsv_to_h(hsv)
