"""
minicv/filters.py
=================
Image processing techniques.

Functions
---------
mean_filter            – Box / averaging filter.
gaussian_kernel        – Build a Gaussian kernel matrix.
gaussian_filter        – Gaussian smoothing.
median_filter          – Median filter (non-linear, loop-justified).
threshold_global       – Simple global thresholding.
threshold_otsu         – Otsu's automatic thresholding.
threshold_adaptive     – Local (adaptive) thresholding.
sobel_gradients        – Sobel edge detection (magnitude + angle).
bit_plane_slice        – Extract a single bit-plane.
histogram              – Compute intensity histogram.
histogram_equalization – Equalise a grayscale histogram.
laplacian_filter       – Second-derivative edge sharpening (bonus #1).
unsharp_mask           – Unsharp masking / image sharpening (bonus #2).
"""

import numpy as np
from .utils import validate_image, to_float, to_uint8
from .core  import convolve2d, spatial_filter, pad


# ──────────────────────────────────────────────────────────────────────────────
# 4.1  Mean / Box filter
# ──────────────────────────────────────────────────────────────────────────────

def mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Smooth *img* with a uniform (box / averaging) filter.

    Every output pixel is the average of its ``ksize × ksize`` neighbourhood.
    This is equivalent to convolving with an all-ones kernel normalised by
    ``ksize²``.

    Parameters
    ----------
    img   : np.ndarray
        Grayscale or RGB image.
    ksize : int
        Kernel size (must be a positive odd integer).  Default 3.

    Returns
    -------
    np.ndarray
        Smoothed image, dtype uint8.

    Raises
    ------
    ValueError
        If *ksize* is even or ≤ 0.
    """
    validate_image(img)
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError(f"ksize must be a positive odd integer, got {ksize}.")

    # Build normalised all-ones kernel
    kernel = np.ones((ksize, ksize), dtype=np.float64) / (ksize * ksize)
    return spatial_filter(img, kernel)


# ──────────────────────────────────────────────────────────────────────────────
# 4.2  Gaussian filter
# ──────────────────────────────────────────────────────────────────────────────

def gaussian_kernel(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Generate a 2-D Gaussian kernel.

    The kernel is sampled from::

        G(x, y) = (1 / (2π σ²)) · exp(-(x² + y²) / (2σ²))

    and then **normalised** so all entries sum to 1 (so the filter
    preserves overall brightness).

    Parameters
    ----------
    ksize : int
        Side length of the square kernel.  Must be a positive odd integer.
    sigma : float
        Standard deviation of the Gaussian.  Controls the blur radius.
        Larger σ → more blurring.

    Returns
    -------
    np.ndarray
        Shape ``(ksize, ksize)``, dtype float64, values sum to 1.

    Raises
    ------
    ValueError
        If *ksize* is even/negative, or *sigma* ≤ 0.

    Notes
    -----
    Rule of thumb: ``ksize ≈ 6σ`` captures ≈ 99.7 % of the Gaussian mass.
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError(f"ksize must be a positive odd integer, got {ksize}.")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    # Coordinate grid centred at 0
    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)   # e.g. [-2,-1,0,1,2]
    xx, yy = np.meshgrid(ax, ax)                          # 2-D coordinate grids

    # Gaussian formula (unnormalised)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))

    # Normalise so elements sum to 1
    kernel /= kernel.sum()
    return kernel


def gaussian_filter(
    img: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """
    Smooth *img* with a Gaussian filter.

    Internally calls :func:`gaussian_kernel` then :func:`spatial_filter`.

    Parameters
    ----------
    img   : np.ndarray
        Grayscale or RGB image.
    ksize : int
        Kernel size (positive odd integer).
    sigma : float
        Gaussian standard deviation.

    Returns
    -------
    np.ndarray
        Smoothed image, dtype uint8.
    """
    validate_image(img)
    k = gaussian_kernel(ksize, sigma)
    return spatial_filter(img, k)


# ──────────────────────────────────────────────────────────────────────────────
# 4.3  Median filter
# ──────────────────────────────────────────────────────────────────────────────

def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Apply a median filter to *img*.

    The median is a *non-linear* operation; it **cannot** be expressed as a
    convolution, so a sliding-window loop is unavoidable.

    Loop justification
    ------------------
    We iterate over the ``(H, W)`` output positions once (via vectorised
    NumPy indexing using ``as_strided``), extract all ``ksize × ksize``
    windows at once, then take ``np.median`` across the window axes.
    This keeps the Python overhead to a single ``np.median`` call per
    channel — no per-pixel Python loop.

    Parameters
    ----------
    img   : np.ndarray
        Grayscale or RGB image.
    ksize : int
        Neighbourhood size (positive odd integer).

    Returns
    -------
    np.ndarray
        Filtered image, dtype uint8.  Excellent at removing salt-and-pepper
        noise while preserving edges.

    Notes
    -----
    Time complexity: O(H · W · ksize²) — dominated by sorting windows.
    """
    validate_image(img)
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError(f"ksize must be a positive odd integer, got {ksize}.")

    def _median_channel(channel: np.ndarray) -> np.ndarray:
        """Apply median filter to one 2-D channel."""
        h_pad = ksize // 2
        padded = pad(channel.astype(np.float64), h_pad, h_pad, mode="reflect")
        H, W   = channel.shape

        # Build all windows at once using stride tricks (no Python pixel loop)
        shape   = (H, W, ksize, ksize)
        strides = padded.strides + padded.strides
        windows = np.lib.stride_tricks.as_strided(padded, shape=shape,
                                                    strides=strides)
        # Reshape windows to (H, W, ksize*ksize) for vectorised median
        flat_windows = windows.reshape(H, W, ksize * ksize)
        return np.median(flat_windows, axis=-1)   # shape (H, W)

    if img.ndim == 2:
        return to_uint8(_median_channel(img))

    # RGB: apply per channel
    channels = [_median_channel(img[:, :, c]) for c in range(img.shape[2])]
    return to_uint8(np.stack(channels, axis=-1))


# ──────────────────────────────────────────────────────────────────────────────
# 4.4  Thresholding
# ──────────────────────────────────────────────────────────────────────────────

def threshold_global(
    img: np.ndarray,
    thresh: int = 128,
) -> np.ndarray:
    """
    Apply a global binary threshold to a grayscale image.

    Every pixel ≥ *thresh* → 255 (white / foreground).
    Every pixel <  *thresh* → 0   (black / background).

    Parameters
    ----------
    img    : np.ndarray
        Grayscale image, shape ``(H, W)``.
    thresh : int
        Threshold value in [0, 255].

    Returns
    -------
    np.ndarray
        Binary image, dtype uint8.

    Raises
    ------
    ValueError
        If *img* is not grayscale or *thresh* is out of [0, 255].
    """
    validate_image(img)
    if img.ndim != 2:
        raise ValueError("threshold_global requires a grayscale image (H, W).")
    if not (0 <= thresh <= 255):
        raise ValueError(f"thresh must be in [0, 255], got {thresh}.")

    return np.where(img >= thresh, np.uint8(255), np.uint8(0)).astype(np.uint8)


def threshold_otsu(img: np.ndarray) -> tuple:
    """
    Find the optimal threshold automatically using Otsu's method and apply it.

    Otsu's algorithm
    ----------------
    Sweep all possible threshold values t ∈ [0, 255].  For each t, compute
    the **between-class variance**::

        σ²_B(t) = w₀(t) · w₁(t) · (μ₀(t) - μ₁(t))²

    where w₀, w₁ are the class probabilities and μ₀, μ₁ their means.
    The optimal t maximises σ²_B.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image, shape ``(H, W)``.

    Returns
    -------
    binary : np.ndarray
        Thresholded image (uint8).
    best_t : int
        The automatically determined threshold.

    Notes
    -----
    The entire sweep is vectorised over all 256 bins — no loop over pixels.
    """
    validate_image(img)
    if img.ndim != 2:
        raise ValueError("threshold_otsu requires a grayscale image (H, W).")

    # Normalised histogram: prob[i] = fraction of pixels with value i
    total   = img.size
    counts  = np.bincount(img.ravel(), minlength=256)
    prob    = counts / total
    levels  = np.arange(256, dtype=np.float64)

    # Cumulative sums for vectorised computation over all t at once
    w0 = np.cumsum(prob)                      # weight of class 0
    mu = np.cumsum(prob * levels)             # running mean (numerator)
    mu_total = mu[-1]                         # total mean

    # Between-class variance for each threshold (vectorised over 256 values)
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = np.where(
            (w0 > 0) & (w1 > 0),
            w0 * w1 * ((mu / np.where(w0 > 0, w0, 1)) -
                        ((mu_total - mu) / np.where(w1 > 0, w1, 1))) ** 2,
            0.0
        )

    best_t  = int(np.argmax(sigma_b2))
    binary  = threshold_global(img, best_t)
    return binary, best_t


def threshold_adaptive(
    img: np.ndarray,
    ksize: int = 11,
    method: str = "mean",
    C: float = 2.0,
) -> np.ndarray:
    """
    Adaptive (local) thresholding.

    Each pixel is compared to a **local** threshold computed from its
    neighbourhood, so the method handles uneven illumination much better
    than a global threshold.

    Formula
    -------
    For each pixel (y, x)::

        local_thresh = local_stat(neighbourhood) - C
        out[y, x]    = 255 if img[y, x] >= local_thresh else 0

    Methods
    -------
    ``"mean"``
        local_stat = arithmetic mean of the neighbourhood.

    ``"gaussian"``
        local_stat = Gaussian-weighted mean (centre pixels count more).

    Parameters
    ----------
    img    : np.ndarray
        Grayscale image.
    ksize  : int
        Neighbourhood size (positive odd integer).
    method : str
        ``"mean"`` or ``"gaussian"``.
    C      : float
        Constant subtracted from the local mean.  Increasing C makes
        more pixels foreground.

    Returns
    -------
    np.ndarray
        Binary image, dtype uint8.
    """
    validate_image(img)
    if img.ndim != 2:
        raise ValueError("threshold_adaptive requires a grayscale image (H, W).")
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError(f"ksize must be positive odd, got {ksize}.")
    if method not in ("mean", "gaussian"):
        raise ValueError(f"method must be 'mean' or 'gaussian', got {method!r}.")

    img_f = to_float(img)

    if method == "mean":
        from .filters import mean_filter   # import self safely
        local_mean = mean_filter(img_f.astype(np.uint8), ksize).astype(np.float64)
    else:  # gaussian
        from .filters import gaussian_filter
        local_mean = gaussian_filter(img_f.astype(np.uint8), ksize).astype(np.float64)

    local_thresh = local_mean - C
    binary = np.where(img_f >= local_thresh, np.uint8(255), np.uint8(0))
    return binary.astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
# 4.5  Sobel gradients
# ──────────────────────────────────────────────────────────────────────────────

def sobel_gradients(img: np.ndarray) -> dict:
    """
    Compute Sobel edge gradients for a grayscale image.

    Sobel kernels
    -------------
    ::

        Kx = [[-1, 0, 1],        Ky = [[ 1,  2,  1],
               [-2, 0, 2],              [ 0,  0,  0],
               [-1, 0, 1]]              [-1, -2, -1]]

    Kx highlights vertical edges; Ky highlights horizontal edges.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image, shape ``(H, W)``.

    Returns
    -------
    dict with keys:
        ``"Gx"``        – horizontal gradient (float64)
        ``"Gy"``        – vertical gradient   (float64)
        ``"magnitude"`` – edge strength = sqrt(Gx² + Gy²), uint8
        ``"angle"``     – gradient angle in degrees ∈ (-180, 180]

    Raises
    ------
    ValueError
        If *img* is not grayscale.
    """
    validate_image(img)
    if img.ndim != 2:
        raise ValueError("sobel_gradients requires a grayscale image (H, W).")

    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)

    Ky = np.array([[ 1,  2,  1],
                   [ 0,  0,  0],
                   [-1, -2, -1]], dtype=np.float64)

    Gx  = convolve2d(img, Kx, pad_mode="reflect")
    Gy  = convolve2d(img, Ky, pad_mode="reflect")
    mag = np.sqrt(Gx ** 2 + Gy ** 2)
    ang = np.degrees(np.arctan2(Gy, Gx))

    return {
        "Gx":        Gx,
        "Gy":        Gy,
        "magnitude": to_uint8(mag),
        "angle":     ang,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 4.6  Bit-plane slicing
# ──────────────────────────────────────────────────────────────────────────────

def bit_plane_slice(img: np.ndarray, plane: int) -> np.ndarray:
    """
    Extract a single bit-plane from *img*.

    Each pixel value is an 8-bit integer.  Bit-plane *n* (0 = LSB, 7 = MSB)
    is obtained by::

        plane_img = (img >> n) & 1   →   scaled to {0, 255}

    The MSB (plane 7) typically contains most of the structural information;
    lower bit-planes capture subtle detail and noise.

    Parameters
    ----------
    img   : np.ndarray
        Grayscale image (uint8 recommended).
    plane : int
        Bit-plane index in [0, 7].  0 = least significant, 7 = most.

    Returns
    -------
    np.ndarray
        Binary image with values 0 or 255, dtype uint8.

    Raises
    ------
    ValueError
        If *plane* is outside [0, 7] or *img* is not grayscale.
    """
    validate_image(img)
    if img.ndim != 2:
        raise ValueError("bit_plane_slice requires a grayscale image (H, W).")
    if not (0 <= plane <= 7):
        raise ValueError(f"plane must be in [0, 7], got {plane}.")

    img_u8 = img.astype(np.uint8)
    bit    = (img_u8 >> plane) & 1       # 0 or 1 for each pixel
    return (bit * 255).astype(np.uint8)  # scale to {0, 255}


# ──────────────────────────────────────────────────────────────────────────────
# 4.7  Histogram + histogram equalisation
# ──────────────────────────────────────────────────────────────────────────────

def histogram(img: np.ndarray) -> np.ndarray:
    """
    Compute the intensity histogram of a grayscale image.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image, shape ``(H, W)``.

    Returns
    -------
    np.ndarray
        Integer array of length 256: ``hist[i]`` = number of pixels
        with intensity value *i*.

    Raises
    ------
    ValueError
        If *img* is not grayscale.
    """
    validate_image(img)
    if img.ndim != 2:
        raise ValueError("histogram requires a grayscale image (H, W).")

    return np.bincount(img.ravel().astype(np.uint8), minlength=256)


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """
    Equalise the histogram of a grayscale image to improve global contrast.

    Algorithm
    ---------
    1. Compute the normalised histogram (PDF).
    2. Compute the cumulative distribution function (CDF).
    3. Map original intensities to new values::

            new_val = round(CDF(i) * 255)

    This stretches out the most common intensity bands and compresses
    less frequent ones.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image, shape ``(H, W)``.

    Returns
    -------
    np.ndarray
        Contrast-enhanced image, dtype uint8.
    """
    validate_image(img)
    if img.ndim != 2:
        raise ValueError("histogram_equalization requires a grayscale image.")

    hist = histogram(img)                      # counts for each level
    cdf  = np.cumsum(hist)                     # cumulative sum
    cdf_norm = cdf / cdf[-1]                   # normalise to [0, 1]

    # Build a look-up table: old intensity → new intensity
    lut  = np.round(cdf_norm * 255).astype(np.uint8)
    return lut[img.astype(np.uint8)]           # apply LUT via fancy indexing


# ──────────────────────────────────────────────────────────────────────────────
# 4.8  Additional technique #1: Laplacian filter
# ──────────────────────────────────────────────────────────────────────────────

def laplacian_filter(img: np.ndarray) -> np.ndarray:
    """
    Apply the Laplacian second-derivative filter to detect edges.

    Kernel
    ------
    ::

        K = [[0, -1, 0],
             [-1, 4, -1],
             [0, -1, 0]]

    The Laplacian approximates ∂²f/∂x² + ∂²f/∂y² and produces strong
    responses at intensity transitions in **all directions** simultaneously
    (unlike Sobel which is directional).

    Parameters
    ----------
    img : np.ndarray
        Grayscale or RGB image.

    Returns
    -------
    np.ndarray
        Edge map, dtype uint8.  Values are normalised to [0, 255].
    """
    validate_image(img)

    kernel = np.array([[0, -1,  0],
                       [-1,  4, -1],
                       [0, -1,  0]], dtype=np.float64)

    if img.ndim == 2:
        result = convolve2d(img, kernel, pad_mode="reflect")
        # Normalise to [0, 255] for display (raw output can be negative)
        result = result - result.min()
        mx = result.max()
        if mx > 0:
            result = result / mx * 255
        return to_uint8(result)

    # RGB: apply per channel
    channels = []
    for c in range(img.shape[2]):
        ch = convolve2d(img[:, :, c], kernel, pad_mode="reflect")
        ch = ch - ch.min()
        if ch.max() > 0:
            ch = ch / ch.max() * 255
        channels.append(ch)
    return to_uint8(np.stack(channels, axis=-1))


# ──────────────────────────────────────────────────────────────────────────────
# 4.8  Additional technique #2: Unsharp masking
# ──────────────────────────────────────────────────────────────────────────────

def unsharp_mask(
    img: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
    amount: float = 1.5,
) -> np.ndarray:
    """
    Sharpen *img* using unsharp masking.

    How it works
    ------------
    1. Blur the image with a Gaussian filter → blurred.
    2. Compute the "mask" = original − blurred  (the high-frequency detail).
    3. Add a scaled version of the mask back::

            sharpened = original + amount × (original − blurred)
                      = (1 + amount) × original − amount × blurred

    Parameters
    ----------
    img    : np.ndarray
        Grayscale or RGB image.
    ksize  : int
        Gaussian kernel size.
    sigma  : float
        Gaussian standard deviation.
    amount : float
        Sharpening strength.  Typical values: 0.5 – 2.0.

    Returns
    -------
    np.ndarray
        Sharpened image, dtype uint8.
    """
    validate_image(img)

    img_f    = to_float(img)
    blurred  = gaussian_filter(img, ksize, sigma).astype(np.float64)
    sharpened = img_f + amount * (img_f - blurred)
    return to_uint8(sharpened)
