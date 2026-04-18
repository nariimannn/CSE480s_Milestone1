"""
minicv/io.py
============
Image I/O and colour-space conversions.

Functions
---------
read_image       – Load an image file into a NumPy array.
export_image     – Save a NumPy array as a PNG or JPEG file.
to_grayscale     – Convert an RGB image to grayscale.
to_rgb           – Convert a grayscale image to 3-channel RGB.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from .utils import validate_image, to_uint8


# ──────────────────────────────────────────────────────────────────────────────
# 2.1  Read image
# ──────────────────────────────────────────────────────────────────────────────

def read_image(path: str, as_grayscale: bool = False) -> np.ndarray:
    """
    Load an image from *path* into a NumPy uint8 array.

    Uses Matplotlib's backend so it supports PNG natively and JPEG where
    Pillow / libjpeg is available.

    Parameters
    ----------
    path         : str
        File path to the image (PNG or JPEG recommended).
    as_grayscale : bool, optional
        If ``True``, convert the loaded image to grayscale automatically.
        Default ``False``.

    Returns
    -------
    np.ndarray
        * ``(H, W, 3)`` uint8 for a colour image.
        * ``(H, W)``    uint8 for a grayscale image.

    Raises
    ------
    TypeError
        If *path* is not a string.
    FileNotFoundError
        If the file does not exist.
    ValueError
        If Matplotlib cannot read the file.

    Notes
    -----
    Matplotlib returns float32 in [0, 1] for PNG files.  We rescale to
    uint8 [0, 255] so the whole library works in the same value range.
    JPEG files are already returned as uint8 – we keep them as-is.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image file not found: {path!r}")

    try:
        img = mpimg.imread(path)   # float32 [0,1] for PNG; uint8 for JPEG
    except Exception as e:
        raise ValueError(f"Could not read image at {path!r}: {e}") from e

    # ── Normalise to uint8 ──────────────────────────────────────────────────
    if img.dtype == np.float32 or img.dtype == np.float64:
        # PNG from matplotlib: range [0, 1]  →  [0, 255]
        img = (img * 255).clip(0, 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)

    # ── Drop alpha channel if present (RGBA → RGB) ─────────────────────────
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    if as_grayscale:
        img = to_grayscale(img)

    return img


# ──────────────────────────────────────────────────────────────────────────────
# 2.2  Export image
# ──────────────────────────────────────────────────────────────────────────────

def export_image(img: np.ndarray, path: str) -> None:
    """
    Save *img* (NumPy array) to disk as a PNG or JPEG file.

    Supports both grayscale ``(H, W)`` and RGB ``(H, W, 3)`` arrays.

    Parameters
    ----------
    img  : np.ndarray
        Image array.  Values are clipped to [0, 255] and cast to uint8
        automatically.
    path : str
        Destination file path.  The extension determines the format:
        ``.png`` or ``.jpg`` / ``.jpeg``.

    Raises
    ------
    TypeError
        If *img* is not a NumPy array, or *path* is not a string.
    ValueError
        If *img* has an unsupported shape.

    Notes
    -----
    Matplotlib's ``imsave`` is used.  For grayscale images we pass
    ``cmap='gray'`` so the file is saved as a proper greyscale PNG (not
    a false-colour one).
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}.")
    validate_image(img)

    img_u8 = to_uint8(img)   # ensure uint8

    if img_u8.ndim == 2:
        # Grayscale: pass cmap so matplotlib does not map intensities to colour
        plt.imsave(path, img_u8, cmap="gray", vmin=0, vmax=255)
    else:
        plt.imsave(path, img_u8)


# ──────────────────────────────────────────────────────────────────────────────
# 2.3  Colour conversions
# ──────────────────────────────────────────────────────────────────────────────

def to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to grayscale using the standard ITU-R BT.601
    luminance formula:

        Y = 0.299·R + 0.587·G + 0.114·B

    Parameters
    ----------
    img : np.ndarray
        RGB image of shape ``(H, W, 3)`` or a 2-D grayscale image
        ``(H, W)`` (returned unchanged).

    Returns
    -------
    np.ndarray
        Grayscale image, shape ``(H, W)``, dtype uint8.

    Raises
    ------
    TypeError / ValueError
        Via :func:`~minicv.utils.validate_image`.
    ValueError
        If *img* has 4 channels (RGBA).  Strip the alpha channel first.

    Notes
    -----
    The ITU weights are chosen because human vision is most sensitive to
    green, moderately to red, and least to blue.
    """
    validate_image(img, "img")

    # Already grayscale – just ensure uint8 output shape is (H, W)
    if img.ndim == 2:
        return img.astype(np.uint8)

    if img.shape[2] != 3:
        raise ValueError(
            f"to_grayscale expects a 3-channel RGB image, got {img.shape[2]} channels."
        )

    # ITU-R BT.601 weights applied with vectorised dot product
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    gray = (img.astype(np.float64) @ weights)   # shape (H, W)
    return to_uint8(gray)


def to_rgb(img: np.ndarray) -> np.ndarray:
    """
    Convert a grayscale image ``(H, W)`` to a 3-channel RGB image
    ``(H, W, 3)`` by stacking the single channel three times.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image ``(H, W)`` **or** already RGB ``(H, W, 3)``
        (returned unchanged).

    Returns
    -------
    np.ndarray
        RGB image of shape ``(H, W, 3)``, dtype uint8.

    Raises
    ------
    TypeError / ValueError
        Via :func:`~minicv.utils.validate_image`.

    Notes
    -----
    This is useful when you need to draw coloured primitives on top of a
    grayscale image.
    """
    validate_image(img, "img")

    if img.ndim == 3 and img.shape[2] == 3:
        return img.astype(np.uint8)   # nothing to do

    if img.ndim == 2:
        rgb = np.stack([img, img, img], axis=-1)
        return rgb.astype(np.uint8)

    raise ValueError(
        f"to_rgb expects a 2-D grayscale image, got shape {img.shape}."
    )
