"""
minicv/features.py
==================
Feature extraction: global descriptors and gradient-based descriptors.

Global descriptors (6.1)
------------------------
color_histogram   – Per-channel RGB histogram concatenated into one vector.
                    Captures colour distribution (hue/tone per channel).
global_stats      – Mean, std, and skewness per channel.
                    Captures intensity statistics (brightness/contrast/symmetry).

Gradient descriptors (6.2)
--------------------------
hog               – Histogram of Oriented Gradients.
lbp               – Local Binary Pattern.
"""

import numpy as np
from .utils    import validate_image, to_float
from .io       import to_grayscale
from .filters  import sobel_gradients, histogram as _histogram


# ══════════════════════════════════════════════════════════════════════════════
# 6.1  Global descriptors
# ══════════════════════════════════════════════════════════════════════════════

def color_histogram(
    img: np.ndarray,
    bins: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute a global colour (or intensity) histogram as a feature vector.

    For a **grayscale** image, the output is a single 1-D histogram of
    length *bins*.

    For an **RGB** image, histograms are computed for each channel
    independently and concatenated → length ``3 × bins``.

    Parameters
    ----------
    img       : np.ndarray
        Grayscale ``(H, W)`` or RGB ``(H, W, 3)`` image.
    bins      : int
        Number of histogram bins.  Default 32.
    normalize : bool
        If ``True``, divide by the number of pixels so values sum to 1
        (probability distribution).  Default ``True``.

    Returns
    -------
    np.ndarray
        1-D feature vector.  Length = *bins* (grayscale) or
        ``3 × bins`` (RGB).

    Notes
    -----
    This descriptor captures the global distribution of intensities but
    is *not* spatially aware (two images with the same colours in different
    positions produce the same descriptor).
    """
    validate_image(img)
    if bins <= 0:
        raise ValueError(f"bins must be positive, got {bins}.")

    def _channel_hist(channel: np.ndarray) -> np.ndarray:
        """Compute a normalised histogram for a single 2-D channel."""
        hist, _ = np.histogram(channel.ravel(), bins=bins, range=(0, 255))
        if normalize:
            total = hist.sum()
            if total > 0:
                hist = hist.astype(np.float64) / total
        return hist.astype(np.float64)

    if img.ndim == 2:
        return _channel_hist(img)

    # RGB: concatenate channel histograms
    features = np.concatenate([_channel_hist(img[:, :, c])
                                for c in range(img.shape[2])])
    return features


def global_stats(img: np.ndarray) -> np.ndarray:
    """
    Compute global intensity statistics as a feature descriptor.

    For each channel (or grayscale), computes mean, standard deviation,
    and skewness, then concatenates into one flat vector.

    Parameters
    ----------
    img : np.ndarray
        Grayscale (H, W) or RGB (H, W, 3) uint8 image.

    Returns
    -------
    np.ndarray
        - Grayscale → length-3  float64 vector [mean, std, skewness]
        - RGB       → length-9  float64 vector [R_mean, R_std, R_skew,
                                                G_mean, G_std, G_skew,
                                                B_mean, B_std, B_skew]

    Raises
    ------
    TypeError
        If img is not a numpy array.
    ValueError
        If img is not 2D or 3D.

    Notes
    -----
    Skewness = mean of ((x - mean) / std)^3
    Returns 0.0 for skewness when std == 0 (flat/uniform channel).
    """
    validate_image(img)

    def _channel_stats(channel: np.ndarray) -> list:
        c    = channel.astype(np.float64)
        mean = c.mean()
        std  = c.std()
        skew = (((c - mean) / std) ** 3).mean() if std > 0 else 0.0
        return [mean, std, skew]

    if img.ndim == 2:
        return np.array(_channel_stats(img), dtype=np.float64)
    else:
        features = []
        for ch in range(img.shape[2]):
            features.extend(_channel_stats(img[:, :, ch]))
        return np.array(features, dtype=np.float64)

# ══════════════════════════════════════════════════════════════════════════════
# 6.2  Gradient descriptors
# ══════════════════════════════════════════════════════════════════════════════

def hog(
    img: np.ndarray,
    cell_size: int = 8,
    num_bins: int = 9,
    block_size: int = 2,
) -> np.ndarray:
    """
    Histogram of Oriented Gradients (HOG) descriptor.

    HOG captures the distribution of gradient orientations in local image
    regions and is one of the most effective descriptors for object detection.

    Algorithm
    ---------
    1. Convert to grayscale (if RGB).
    2. Compute Sobel gradients → magnitude M and angle θ.
    3. Divide the image into cells of ``cell_size × cell_size`` pixels.
    4. For each cell, build an orientation histogram with *num_bins* bins
       covering [0°, 180°) (unsigned gradients).  Each pixel votes for its
       bin with weight = gradient magnitude.
    5. Group cells into overlapping blocks of ``block_size × block_size``
       cells.  Normalise each block (L2 norm) for illumination invariance.
    6. Concatenate all block histograms into the final feature vector.

    Parameters
    ----------
    img        : np.ndarray
        Grayscale or RGB image.
    cell_size  : int
        Size of each cell in pixels.  Default 8.
    num_bins   : int
        Number of orientation bins (0°–180°).  Default 9.
    block_size : int
        Number of cells per block side.  Default 2.

    Returns
    -------
    np.ndarray
        1-D HOG feature vector.

    Notes
    -----
    Dalal, N. & Triggs, B. (2005). "Histograms of oriented gradients for
    human detection." CVPR.
    """
    validate_image(img)

    gray = to_grayscale(img).astype(np.float64) if img.ndim == 3 else img.astype(np.float64)

    # Step 2: Gradients
    grads = sobel_gradients(gray.astype(np.uint8))
    magnitude = grads["magnitude"].astype(np.float64)
    angle     = grads["angle"] % 180.0    # unsigned: fold into [0, 180)

    H, W = gray.shape

    # How many complete cells fit in each dimension
    n_cells_y = H // cell_size
    n_cells_x = W // cell_size

    # Step 3+4: Compute cell histograms
    # cell_hists shape: (n_cells_y, n_cells_x, num_bins)
    cell_hists = np.zeros((n_cells_y, n_cells_x, num_bins))

    bin_width = 180.0 / num_bins   # degrees per bin

    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            # Extract cell pixels
            y0, y1 = cy * cell_size, (cy + 1) * cell_size
            x0, x1 = cx * cell_size, (cx + 1) * cell_size
            cell_mag = magnitude[y0:y1, x0:x1].ravel()
            cell_ang = angle[y0:y1, x0:x1].ravel()

            # Assign each pixel to its bin (weighted by magnitude)
            bin_idx = (cell_ang / bin_width).astype(int) % num_bins
            np.add.at(cell_hists[cy, cx], bin_idx, cell_mag)

    # Step 5: Block normalisation
    n_blocks_y = n_cells_y - block_size + 1
    n_blocks_x = n_cells_x - block_size + 1

    features = []
    for by in range(max(1, n_blocks_y)):
        for bx in range(max(1, n_blocks_x)):
            block = cell_hists[by:by + block_size, bx:bx + block_size].ravel()
            norm  = np.linalg.norm(block) + 1e-6
            features.append(block / norm)

    return np.concatenate(features)


def lbp(
    img: np.ndarray,
    radius: int = 1,
    n_points: int = 8,
    method: str = "uniform",
) -> np.ndarray:
    """
    Local Binary Pattern (LBP) texture descriptor.

    For each pixel, LBP encodes whether each of its circular neighbours
    is brighter or darker than the centre pixel, producing a binary code.
    The histogram of these codes over the whole image is the descriptor.

    Parameters
    ----------
    img      : np.ndarray
        Grayscale or RGB image.
    radius   : int
        Radius of the circular neighbourhood.  Default 1.
    n_points : int
        Number of sample points on the circle.  Default 8.
    method   : str
        ``"default"``  – raw LBP code (2^n_points bins).
        ``"uniform"``  – uniform patterns only (n_points+2 bins); reduces
                         noise and is the standard choice.

    Returns
    -------
    np.ndarray
        Normalised histogram feature vector.

    Notes
    -----
    Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). "Multiresolution
    gray-scale and rotation invariant texture classification with local
    binary patterns." TPAMI.
    """
    validate_image(img)
    if method not in ("default", "uniform"):
        raise ValueError(f"method must be 'default' or 'uniform', got {method!r}.")

    gray = to_grayscale(img).astype(np.float64) if img.ndim == 3 else img.astype(np.float64)
    H, W = gray.shape

    lbp_img = np.zeros((H, W), dtype=np.int32)

    # Sample points on a circle of given radius (vectorised per point)
    for p in range(n_points):
        theta = 2.0 * np.pi * p / n_points
        # Floating-point neighbour position
        nx = radius * np.cos(theta)
        ny = -radius * np.sin(theta)   # negate y because row=0 is top

        # Bilinear-interpolated neighbour value at (ny, nx) offset
        # Build coordinate grids
        ys = np.arange(H, dtype=np.float64) + ny
        xs = np.arange(W, dtype=np.float64) + nx
        XX, YY = np.meshgrid(xs, ys)

        # Bilinear interpolation for the neighbour
        y0 = np.floor(YY).astype(int)
        x0 = np.floor(XX).astype(int)
        y1, x1 = y0 + 1, x0 + 1
        dy = YY - y0
        dx = XX - x0

        y0c = np.clip(y0, 0, H - 1)
        y1c = np.clip(y1, 0, H - 1)
        x0c = np.clip(x0, 0, W - 1)
        x1c = np.clip(x1, 0, W - 1)

        neighbour = (gray[y0c, x0c] * (1 - dy) * (1 - dx)
                   + gray[y0c, x1c] * (1 - dy) *      dx
                   + gray[y1c, x0c] *      dy  * (1 - dx)
                   + gray[y1c, x1c] *      dy  *      dx)

        # Set bit p if neighbour >= centre
        lbp_img += (neighbour >= gray).astype(np.int32) << p

    if method == "uniform":
        # A pattern is "uniform" if it has at most 2 transitions 0→1 or 1→0
        # in its circular bit string.  All non-uniform patterns are mapped to
        # one extra bin.
        n_bins = n_points + 2
        uniform_map = _build_uniform_map(n_points)
        codes = uniform_map[lbp_img.ravel()]
    else:
        n_bins = 2 ** n_points
        codes  = lbp_img.ravel()

    hist = np.bincount(codes, minlength=n_bins).astype(np.float64)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def _build_uniform_map(n_points: int) -> np.ndarray:
    """
    Pre-compute a mapping from all 2^n_points LBP codes to uniform indices.

    Uniform patterns (≤ 2 bitwise transitions) get indices 0 … n_points.
    All non-uniform patterns are mapped to index n_points+1.
    """
    n_codes = 2 ** n_points
    uniform_map = np.zeros(n_codes, dtype=np.int32)
    uniform_index = 0

    for code in range(n_codes):
        # Count 0→1 transitions in the circular bit string
        bits = [(code >> i) & 1 for i in range(n_points)]
        transitions = sum(bits[i] != bits[(i + 1) % n_points]
                          for i in range(n_points))
        if transitions <= 2:
            uniform_map[code] = uniform_index
            uniform_index += 1
        else:
            uniform_map[code] = n_points + 1   # non-uniform bucket

    return uniform_map
