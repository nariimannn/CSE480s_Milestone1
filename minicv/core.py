"""
minicv/core.py
==============
Foundation functions that every other module builds on.

Functions
---------
normalize      – Rescale pixel values (3 modes).
clip_pixels    – Hard-clip values to a given range.
pad            – Add a border around an image (3 modes).
convolve2d     – True 2-D convolution for grayscale images.
spatial_filter – Apply a kernel filter to grayscale or RGB images.
"""

import numpy as np
from .utils import validate_image, validate_kernel, to_float, to_uint8


# ──────────────────────────────────────────────────────────────────────────────
# 3.1  Normalisation
# ──────────────────────────────────────────────────────────────────────────────

def normalize(img: np.ndarray, mode: str = "minmax") -> np.ndarray:
    """
    Rescale pixel values of *img* using one of three strategies.

    Modes
    -----
    ``"minmax"``
        Linear stretch so the darkest pixel becomes 0 and the brightest
        becomes 255::

            out = (img - min) / (max - min) * 255

    ``"zscore"``
        Standardise to zero mean and unit standard deviation, then shift
        and scale into [0, 255]::

            out = (img - mean) / std       # z-scores
            out = (out - out.min()) / (out.max() - out.min()) * 255

        Useful when you want to highlight subtle contrast differences.

    ``"max"``
        Divide by the maximum value only::

            out = img / max * 255

    Parameters
    ----------
    img  : np.ndarray
        Input image (any numeric dtype).
    mode : str
        One of ``"minmax"``, ``"zscore"``, ``"max"``.  Default ``"minmax"``.

    Returns
    -------
    np.ndarray
        Normalised image, dtype uint8, same shape as *img*.

    Raises
    ------
    TypeError / ValueError
        Via :func:`~minicv.utils.validate_image`.
    ValueError
        If *mode* is not one of the three supported strings.
    """
    validate_image(img)
    img_f = to_float(img)

    if mode == "minmax":
        lo, hi = img_f.min(), img_f.max()
        if hi == lo:
            # Constant image – return all-zeros to avoid division by zero
            return np.zeros_like(img, dtype=np.uint8)
        out = (img_f - lo) / (hi - lo) * 255.0

    elif mode == "zscore":
        mean, std = img_f.mean(), img_f.std()
        if std == 0:
            return np.zeros_like(img, dtype=np.uint8)
        z = (img_f - mean) / std
        lo, hi = z.min(), z.max()
        if hi == lo:
            return np.zeros_like(img, dtype=np.uint8)
        out = (z - lo) / (hi - lo) * 255.0 
        

    elif mode == "max":
        mx = img_f.max()
        if mx == 0:
            return np.zeros_like(img, dtype=np.uint8)
        out = img_f / mx * 255.0

    else:
        raise ValueError(
            f"mode must be 'minmax', 'zscore', or 'max', got {mode!r}."
        )

    return to_uint8(out)


# ──────────────────────────────────────────────────────────────────────────────
# 3.2  Pixel clipping
# ──────────────────────────────────────────────────────────────────────────────

def clip_pixels(
    img: np.ndarray,
    low: float = 0.0,
    high: float = 255.0,
) -> np.ndarray:
    """
    Clamp every pixel value to the closed interval [*low*, *high*].

    Parameters
    ----------
    img  : np.ndarray
        Input image.
    low  : float
        Lower bound (default 0).
    high : float
        Upper bound (default 255).

    Returns
    -------
    np.ndarray
        Clipped image, dtype uint8.

    Raises
    ------
    ValueError
        If ``low >= high``.
    """
    validate_image(img)
    if low >= high:
        raise ValueError(
            f"low must be strictly less than high, got low={low}, high={high}."
        )
    return to_uint8(np.clip(img.astype(np.float64), low, high))


# ──────────────────────────────────────────────────────────────────────────────
# 3.3  Padding
# ──────────────────────────────────────────────────────────────────────────────

def pad(
    img: np.ndarray,
    pad_h: int,
    pad_w: int,
    mode: str = "zero",
) -> np.ndarray:
    """
    Add a border of width *pad_h* rows (top & bottom) and *pad_w* columns
    (left & right) to *img*.

    Modes
    -----
    ``"zero"``
        Fill the border with zeros (black pixels).  This is the default
        used by most convolution functions.

    ``"reflect"``
        Mirror the image content at each edge::

            [d c b | a b c d | c b a]

    ``"replicate"``
        Repeat the edge pixel outwards::

            [a a a | a b c d | d d d]

    Parameters
    ----------
    img   : np.ndarray
        Input image, shape ``(H, W)`` or ``(H, W, C)``.
    pad_h : int
        Number of rows to add at top and bottom.
    pad_w : int
        Number of columns to add left and right.
    mode  : str
        ``"zero"``, ``"reflect"``, or ``"replicate"``.

    Returns
    -------
    np.ndarray
        Padded image, same dtype as *img*.

    Raises
    ------
    ValueError
        If *pad_h* or *pad_w* is negative, or *mode* is unknown.
    """
    validate_image(img)
    if pad_h < 0 or pad_w < 0:
        raise ValueError(
            f"pad_h and pad_w must be non-negative, got ({pad_h}, {pad_w})."
        )
    if pad_h == 0 and pad_w == 0:
        return img.copy()

    # ── Map our mode names to numpy's names ────────────────────────────────
    _mode_map = {
        "zero":      "constant",   # constant value 0
        "reflect":   "reflect",
        "replicate": "edge",
    }
    if mode not in _mode_map:
        raise ValueError(
            f"mode must be 'zero', 'reflect', or 'replicate', got {mode!r}."
        )

    np_mode = _mode_map[mode]

    if img.ndim == 2:
        # Grayscale: pad only H and W dimensions
        return np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)),
                      mode=np_mode)
    else:
        # RGB: pad H and W but not the channel axis
        return np.pad(img, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)),
                      mode=np_mode)


# ──────────────────────────────────────────────────────────────────────────────
# 3.4  2-D Convolution  (grayscale)
# ──────────────────────────────────────────────────────────────────────────────

def convolve2d(
    img: np.ndarray,
    kernel: np.ndarray,
    pad_mode: str = "zero",
) -> np.ndarray:
    """
    Perform true 2-D convolution of a grayscale image with *kernel*.

    The implementation uses NumPy stride tricks to form a sliding-window
    view of the padded image, then computes the dot product with the
    **flipped** kernel in one vectorised operation — no Python pixel loops.

    Mathematical definition
    -----------------------
    For a kernel K of size (kH, kW) with centre (cy, cx)::

        out[y, x] = Σ_{i,j}  K[kH-1-i, kW-1-j] · img_padded[y+i, x+j]

    Note: convolution flips the kernel (compare with cross-correlation
    which does NOT flip).

    Parameters
    ----------
    img     : np.ndarray
        2-D grayscale image, shape ``(H, W)``.
    kernel  : np.ndarray
        2-D kernel, shape ``(kH, kW)``.  Both dimensions must be odd.
    pad_mode : str
        Padding strategy passed to :func:`pad`.  Default ``"zero"``.

    Returns
    -------
    np.ndarray
        Convolution result, shape ``(H, W)``, dtype float64.
        (Caller decides whether to clip/cast to uint8.)

    Raises
    ------
    ValueError
        If *img* is not 2-D (use :func:`spatial_filter` for RGB).
    """
    validate_image(img)
    validate_kernel(kernel)

    if img.ndim != 2:
        raise ValueError(
            "convolve2d only accepts 2-D (grayscale) images. "
            "For RGB, use spatial_filter()."
        )

    img_f = img.astype(np.float64)
    kH, kW = kernel.shape
    pH, pW = kH // 2, kW // 2     # half-size padding needed on each side

    # 1. Pad the image so the output is the same size as the input
    img_padded = pad(img_f, pH, pW, mode=pad_mode)

    # 2. Flip the kernel for true convolution (not correlation)
    k_flipped = kernel[::-1, ::-1].astype(np.float64)

    # 3. Build a sliding-window view using strides (no data copy)
    H, W = img_f.shape
    shape   = (H, W, kH, kW)
    strides = img_padded.strides + img_padded.strides  # reuse spatial strides
    # strides = (row_stride, col_stride, row_stride, col_stride)
    windows = np.lib.stride_tricks.as_strided(img_padded, shape=shape,
                                               strides=strides)

    # 4. Dot product of each window with the flipped kernel
    # windows shape: (H, W, kH, kW)
    # k_flipped shape: (kH, kW)
    out = np.einsum("hwij,ij->hw", windows, k_flipped)

    return out   # float64


# ──────────────────────────────────────────────────────────────────────────────
# 3.5  Spatial filtering  (grayscale + RGB)
# ──────────────────────────────────────────────────────────────────────────────

def spatial_filter(
    img: np.ndarray,
    kernel: np.ndarray,
    pad_mode: str = "zero",
) -> np.ndarray:
    """
    Apply a 2-D linear filter to a grayscale OR colour image.

    Strategy
    --------
    * **Grayscale** ``(H, W)``    – calls :func:`convolve2d` directly.
    * **RGB** ``(H, W, 3)``       – applies :func:`convolve2d` independently
      to each of the R, G, and B channels, then stacks the results.
      This is correct for **separable** filters (blur, sharpen, Sobel) where
      channels are processed independently.

    Parameters
    ----------
    img      : np.ndarray
        Grayscale or RGB image.
    kernel   : np.ndarray
        2-D filter kernel (odd dimensions).
    pad_mode : str
        Passed to :func:`convolve2d` → :func:`pad`.

    Returns
    -------
    np.ndarray
        Filtered image, dtype uint8.

    Raises
    ------
    TypeError / ValueError
        Via helper validators.
    """
    validate_image(img)
    validate_kernel(kernel)

    if img.ndim == 2:
        result = convolve2d(img, kernel, pad_mode=pad_mode)
        return to_uint8(result)

    # RGB: convolve each channel separately
    channels = [
        convolve2d(img[:, :, c], kernel, pad_mode=pad_mode)
        for c in range(img.shape[2])
    ]
    result = np.stack(channels, axis=-1)
    return to_uint8(result)
