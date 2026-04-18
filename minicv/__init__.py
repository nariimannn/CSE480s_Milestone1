"""
minicv
======
A pure-NumPy image-processing library that emulates a subset of OpenCV.

Built with: NumPy, Matplotlib, and the Python standard library only.
Course: CSE480 Machine Vision — Ain Shams University, Spring 2026.

Modules
-------
io          – read_image, export_image, to_grayscale, to_rgb
core        – normalize, clip_pixels, pad, convolve2d, spatial_filter
filters     – mean_filter, gaussian_filter, median_filter,
              threshold_global, threshold_otsu, threshold_adaptive,
              sobel_gradients, bit_plane_slice, histogram,
              histogram_equalization, laplacian_filter, unsharp_mask
transforms  – resize, rotate, translate
features    – color_histogram, hu_moments, hog, lbp
drawing     – draw_point, draw_line, draw_rectangle, draw_polygon, draw_text

Quick start
-----------
>>> import minicv as cv
>>> img = cv.read_image("photo.jpg")
>>> gray = cv.to_grayscale(img)
>>> blurred = cv.gaussian_filter(gray, ksize=5, sigma=1.0)
>>> cv.export_image(blurred, "output.png")
"""

# ── I/O ───────────────────────────────────────────────────────────────────────
from .io import (
    read_image,
    export_image,
    to_grayscale,
    to_rgb,
)

# ── Core operations ───────────────────────────────────────────────────────────
from .core import (
    normalize,
    clip_pixels,
    pad,
    convolve2d,
    spatial_filter,
)

# ── Filters & image processing ────────────────────────────────────────────────
from .filters import (
    mean_filter,
    gaussian_kernel,
    gaussian_filter,
    median_filter,
    threshold_global,
    threshold_otsu,
    threshold_adaptive,
    sobel_gradients,
    bit_plane_slice,
    histogram,
    histogram_equalization,
    laplacian_filter,
    unsharp_mask,
)

# ── Geometric transformations ─────────────────────────────────────────────────
from .transforms import (
    resize,
    rotate,
    translate,
)

# ── Feature extractors ────────────────────────────────────────────────────────
from .features import (
    color_histogram,
    global_stats,
    hog,
    lbp,
)

# ── Drawing primitives ────────────────────────────────────────────────────────
from .drawing import (
    draw_point,
    draw_line,
    draw_rectangle,
    draw_polygon,
    draw_text,
)

__version__ = "1.0.0"
__author__  = "Milestone 1 — CSE480"
