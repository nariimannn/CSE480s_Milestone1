"""
minicv/transforms.py
====================
Geometric transformations: resize, rotation, and translation.

All functions operate on NumPy arrays (grayscale or RGB) and use
**inverse mapping** — for each output pixel we compute where it comes from
in the input — which avoids holes in the output image.

Functions
---------
resize     – Scale an image to a new size (nearest-neighbour or bilinear).
rotate     – Rotate about the image centre.
translate  – Shift the image by (dx, dy).
"""

import numpy as np
from .utils import validate_image, to_float, to_uint8


# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers for inverse-mapping (used by rotate & translate)
# ──────────────────────────────────────────────────────────────────────────────

def _bilinear_interpolate(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """
    Bilinear interpolation at floating-point coordinates (ys, xs).

    For each output position we find the four surrounding integer pixels
    (top-left, top-right, bottom-left, bottom-right) and blend them
    according to fractional distances::

         TL ──── TR
          |  *   |
         BL ──── BR

    Out-of-bounds coordinates are clamped to the image boundary.

    Parameters
    ----------
    img : np.ndarray
        Source image, 2-D or 3-D.
    ys  : np.ndarray
        Float y (row) coordinates, shape matching desired output.
    xs  : np.ndarray
        Float x (col) coordinates, same shape as ys.

    Returns
    -------
    np.ndarray
        Interpolated values, dtype float64.
    """
    H, W = img.shape[:2]
    img_f = img.astype(np.float64)

    # Integer parts (top-left corner of the 2×2 neighbourhood)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = y0 + 1
    x1 = x0 + 1

    # Fractional parts (distance from the top-left corner)
    dy = ys - y0
    dx = xs - x0

    # Clamp to valid indices
    y0 = np.clip(y0, 0, H - 1)
    y1 = np.clip(y1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1)
    x1 = np.clip(x1, 0, W - 1)

    if img.ndim == 2:
        # Grayscale: blend four neighbours
        out = (img_f[y0, x0] * (1 - dy) * (1 - dx)
             + img_f[y0, x1] * (1 - dy) *      dx
             + img_f[y1, x0] *      dy  * (1 - dx)
             + img_f[y1, x1] *      dy  *      dx)
    else:
        # RGB: blend per channel
        dy  = dy[:, :, np.newaxis]
        dx  = dx[:, :, np.newaxis]
        out = (img_f[y0, x0] * (1 - dy) * (1 - dx)
             + img_f[y0, x1] * (1 - dy) *      dx
             + img_f[y1, x0] *      dy  * (1 - dx)
             + img_f[y1, x1] *      dy  *      dx)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 5.1  Resize
# ──────────────────────────────────────────────────────────────────────────────

def resize(
    img: np.ndarray,
    new_h: int,
    new_w: int,
    method: str = "bilinear",
) -> np.ndarray:
    """
    Resize *img* to ``(new_h, new_w)`` pixels.

    Methods
    -------
    ``"nearest"``
        Each output pixel maps to the *nearest* source pixel by rounding.
        Very fast, but produces blocky results when up-scaling.

    ``"bilinear"``  *(default)*
        Each output pixel is a weighted average of the four surrounding
        source pixels.  Produces smooth results.  The weights depend on
        the fractional position within the source pixel grid.

    Parameters
    ----------
    img    : np.ndarray
        Grayscale or RGB image.
    new_h  : int
        Output height in pixels.
    new_w  : int
        Output width in pixels.
    method : str
        ``"nearest"`` or ``"bilinear"``.

    Returns
    -------
    np.ndarray
        Resized image, dtype uint8.

    Raises
    ------
    ValueError
        If *new_h* / *new_w* ≤ 0 or *method* is unknown.
    """
    validate_image(img)
    if new_h <= 0 or new_w <= 0:
        raise ValueError(f"new_h and new_w must be positive, got ({new_h}, {new_w}).")
    if method not in ("nearest", "bilinear"):
        raise ValueError(f"method must be 'nearest' or 'bilinear', got {method!r}.")

    H, W = img.shape[:2]

    # Build a grid of output pixel coordinates
    # For each output pixel (r, c) we find its source coordinate using the
    # scale ratio: src_y = r × (H / new_h)
    out_rows = np.arange(new_h, dtype=np.float64)
    out_cols = np.arange(new_w, dtype=np.float64)
    cc, rr   = np.meshgrid(out_cols, out_rows)   # shape (new_h, new_w)

    # Map output coords → source coords
    src_y = rr * (H / new_h)
    src_x = cc * (W / new_w)

    if method == "nearest":
        # Round to nearest integer source coordinate
        sy = np.clip(np.round(src_y).astype(int), 0, H - 1)
        sx = np.clip(np.round(src_x).astype(int), 0, W - 1)
        if img.ndim == 2:
            out = img[sy, sx]
        else:
            out = img[sy, sx, :]   # fancy indexing picks rows & cols
    else:  # bilinear
        out = _bilinear_interpolate(img, src_y, src_x)

    return to_uint8(out)


# ──────────────────────────────────────────────────────────────────────────────
# 5.2  Rotation
# ──────────────────────────────────────────────────────────────────────────────

def rotate(
    img: np.ndarray,
    angle: float,
    method: str = "bilinear",
    fill: int = 0,
) -> np.ndarray:
    """
    Rotate *img* about its centre by *angle* degrees.

    Inverse mapping
    ---------------
    For each output pixel (x_out, y_out) we apply the *inverse* rotation
    matrix to find the source coordinate (x_src, y_src)::

        [x_src]   [ cos θ   sin θ ] [x_out − cx]   [cx]
        [y_src] = [-sin θ   cos θ ] [y_out − cy] + [cy]

    where (cx, cy) is the image centre.  Pixels that map outside the source
    image are filled with *fill*.

    Parameters
    ----------
    img    : np.ndarray
        Grayscale or RGB image.
    angle  : float
        Counter-clockwise rotation in degrees.
    method : str
        ``"nearest"`` or ``"bilinear"``.
    fill   : int
        Value used for pixels outside the original boundary.

    Returns
    -------
    np.ndarray
        Rotated image, same size as input, dtype uint8.
    """
    validate_image(img)
    if method not in ("nearest", "bilinear"):
        raise ValueError(f"method must be 'nearest' or 'bilinear', got {method!r}.")

    H, W = img.shape[:2]
    cx, cy = W / 2.0, H / 2.0

    # Build output coordinate grid
    out_cols = np.arange(W, dtype=np.float64)
    out_rows = np.arange(H, dtype=np.float64)
    cc, rr   = np.meshgrid(out_cols, out_rows)  # shape (H, W)

    # Centre the coordinates
    xc = cc - cx
    yc = rr - cy

    # Inverse rotation (rotate back by -angle to find source)
    theta = np.radians(angle)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    src_x = cos_t * xc + sin_t * yc + cx   # back to pixel coordinates
    src_y = -sin_t * xc + cos_t * yc + cy

    # Mask for out-of-bound source pixels
    valid = (src_y >= 0) & (src_y < H) & (src_x >= 0) & (src_x < W)

    if img.ndim == 2:
        out = np.full((H, W), fill, dtype=np.float64)
    else:
        out = np.full((H, W, img.shape[2]), fill, dtype=np.float64)

    if method == "nearest":
        sy = np.clip(np.round(src_y).astype(int), 0, H - 1)
        sx = np.clip(np.round(src_x).astype(int), 0, W - 1)
        if img.ndim == 2:
            out[valid] = img[sy[valid], sx[valid]]
        else:
            out[valid] = img[sy[valid], sx[valid], :]
    else:
        interp = _bilinear_interpolate(img, src_y, src_x)
        out[valid] = interp[valid] if img.ndim == 2 else interp[valid]

    return to_uint8(out)


# ──────────────────────────────────────────────────────────────────────────────
# 5.3  Translation
# ──────────────────────────────────────────────────────────────────────────────

def translate(
    img: np.ndarray,
    dx: int,
    dy: int,
    fill: int = 0,
) -> np.ndarray:
    """
    Shift *img* by (*dx*, *dy*) pixels.

    Positive *dx* moves the image right; positive *dy* moves it down.
    Pixels that are shifted out of frame are discarded.  The vacated border
    is filled with *fill*.

    Parameters
    ----------
    img  : np.ndarray
        Grayscale or RGB image.
    dx   : int
        Horizontal shift in pixels (positive = right).
    dy   : int
        Vertical shift in pixels (positive = down).
    fill : int
        Fill value for the empty border.

    Returns
    -------
    np.ndarray
        Translated image, same size as input, dtype uint8.
    """
    validate_image(img)

    H, W = img.shape[:2]

    if img.ndim == 2:
        out = np.full((H, W), fill, dtype=np.float64)
    else:
        out = np.full((H, W, img.shape[2]), fill, dtype=np.float64)

    # Source region (what we copy FROM in the original image)
    src_row_start = max(0,  -dy)
    src_row_end   = min(H,   H - dy)
    src_col_start = max(0,  -dx)
    src_col_end   = min(W,   W - dx)

    # Destination region (where we paste TO in the output image)
    dst_row_start = max(0,   dy)
    dst_row_end   = dst_row_start + (src_row_end - src_row_start)
    dst_col_start = max(0,   dx)
    dst_col_end   = dst_col_start + (src_col_end - src_col_start)

    if (src_row_end > src_row_start) and (src_col_end > src_col_start):
        out[dst_row_start:dst_row_end, dst_col_start:dst_col_end] = \
            img[src_row_start:src_row_end, src_col_start:src_col_end]

    return to_uint8(out)
