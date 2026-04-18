"""
minicv/utils.py
===============
Shared helper functions used across all minicv modules.

Covers:
  - Image / kernel validation  (raises TypeError or ValueError with clear messages)
  - dtype conversion helpers   (float64 ↔ uint8)
  - Grayscale convenience      (is_grayscale, ensure_grayscale)
"""

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Validation helpers
# ──────────────────────────────────────────────────────────────────────────────

def validate_image(img, name: str = "image") -> None:
    """
    Raise an informative error if *img* is not a valid NumPy image array.

    Parameters
    ----------
    img  : any
        The object to validate.
    name : str
        Variable name used in error messages (default ``"image"``).

    Raises
    ------
    TypeError
        If *img* is not a ``numpy.ndarray``.
    ValueError
        If the array has wrong number of dimensions or an unsupported
        channel count.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(
            f"{name} must be a NumPy ndarray, got {type(img).__name__}."
        )
    if img.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be 2-D (grayscale) or 3-D (RGB/RGBA), "
            f"got shape {img.shape}."
        )
    if img.ndim == 3 and img.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"{name} with 3-D array must have 1, 3, or 4 channels, "
            f"got {img.shape[2]}."
        )


def validate_kernel(kernel, name: str = "kernel") -> None:
    """
    Raise an informative error if *kernel* is not a valid 2-D convolution kernel.

    Rules
    -----
    * Must be a 2-D NumPy array.
    * Both dimensions must be **odd** (so there is a well-defined centre).
    * Must be non-empty and have a numeric dtype.

    Parameters
    ----------
    kernel : any
    name   : str

    Raises
    ------
    TypeError
        Wrong type or non-numeric dtype.
    ValueError
        Wrong shape, even dimension, or empty kernel.
    """
    if not isinstance(kernel, np.ndarray):
        raise TypeError(
            f"{name} must be a NumPy ndarray, got {type(kernel).__name__}."
        )
    if kernel.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D, got shape {kernel.shape}."
        )
    if kernel.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError(
            f"{name} dimensions must both be odd for a centred kernel, "
            f"got {kernel.shape}."
        )
    if not np.issubdtype(kernel.dtype, np.number):
        raise TypeError(
            f"{name} must have a numeric dtype, got {kernel.dtype}."
        )


# ──────────────────────────────────────────────────────────────────────────────
# dtype conversion
# ──────────────────────────────────────────────────────────────────────────────

def to_float(img: np.ndarray) -> np.ndarray:
    """
    Return a float64 copy of *img* (safe for arithmetic).

    Parameters
    ----------
    img : np.ndarray

    Returns
    -------
    np.ndarray
        Same shape, dtype float64.
    """
    return img.astype(np.float64)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """
    Clip values to [0, 255], round, and cast to uint8.

    This is the standard final step before saving or displaying an image.

    Parameters
    ----------
    img : np.ndarray
        Floating-point or integer image.

    Returns
    -------
    np.ndarray
        dtype uint8.
    """
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
# Grayscale helpers
# ──────────────────────────────────────────────────────────────────────────────

def is_grayscale(img: np.ndarray) -> bool:
    """
    Return ``True`` if *img* is a 2-D array (single-channel grayscale).

    Parameters
    ----------
    img : np.ndarray

    Returns
    -------
    bool
    """
    return img.ndim == 2


def ensure_grayscale(img: np.ndarray) -> np.ndarray:
    """
    If *img* is shape ``(H, W, 1)``, squeeze the last axis to ``(H, W)``.

    Parameters
    ----------
    img : np.ndarray

    Returns
    -------
    np.ndarray
        Shape ``(H, W)`` for a single-channel input, unchanged otherwise.
    """
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    return img
