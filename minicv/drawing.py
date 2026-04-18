"""
minicv/drawing.py
=================
Drawing primitives on NumPy arrays.

All functions modify (or return a copy of) the image IN-PLACE on the
pixel grid.  Coordinates outside the canvas are automatically clipped
so drawing never raises an IndexError.

Color conventions
-----------------
* Grayscale images ``(H, W)``    → colour is a scalar int in [0, 255].
* RGB images ``(H, W, 3)``       → colour is a tuple/list ``(R, G, B)``,
  each component in [0, 255].

Functions
---------
draw_point      – Draw a filled circle (single point or thick dot).
draw_line       – Bresenham's line algorithm.
draw_rectangle  – Axis-aligned rectangle (outline or filled).
draw_polygon    – Arbitrary polygon (outline; optionally filled).
draw_text       – Render text onto the image via Matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from io import BytesIO
from .utils import validate_image, to_uint8
from .io    import to_rgb


# ──────────────────────────────────────────────────────────────────────────────
# Internal helper: set a pixel safely (clipped to canvas)
# ──────────────────────────────────────────────────────────────────────────────

def _set_pixel(img: np.ndarray, y: int, x: int, color) -> None:
    """Set pixel (y, x) if it lies within the canvas; silently skip otherwise."""
    H, W = img.shape[:2]
    if 0 <= y < H and 0 <= x < W:
        img[y, x] = color


def _parse_color(color, is_gray: bool):
    """
    Normalise *color* to the right type for the image kind.

    For grayscale: return an integer.
    For RGB:       return a length-3 list of ints.
    """
    if is_gray:
        if isinstance(color, (list, tuple, np.ndarray)):
            # Accept (v,) or (R, G, B) – use first component as grey level
            return int(color[0])
        return int(color)
    else:
        if isinstance(color, (int, float)):
            return [int(color)] * 3
        return [int(c) for c in color[:3]]


# ──────────────────────────────────────────────────────────────────────────────
# Point
# ──────────────────────────────────────────────────────────────────────────────

def draw_point(
    img: np.ndarray,
    x: int,
    y: int,
    color=255,
    radius: int = 1,
) -> np.ndarray:
    """
    Draw a filled circle (disc) centred at ``(x, y)``.

    Parameters
    ----------
    img    : np.ndarray
        Target image (modified in-place).
    x, y   : int
        Centre coordinates (column, row).
    color  : int or (R, G, B)
        Drawing colour.
    radius : int
        Disc radius in pixels.  ``1`` = single pixel.

    Returns
    -------
    np.ndarray
        The modified image (same object as *img*).
    """
    validate_image(img)
    is_gray = img.ndim == 2
    c = _parse_color(color, is_gray)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                _set_pixel(img, y + dy, x + dx, c)
    return img


# ──────────────────────────────────────────────────────────────────────────────
# Line  (Bresenham's algorithm)
# ──────────────────────────────────────────────────────────────────────────────

def draw_line(
    img: np.ndarray,
    x0: int, y0: int,
    x1: int, y1: int,
    color=255,
    thickness: int = 1,
) -> np.ndarray:
    """
    Draw a straight line from ``(x0, y0)`` to ``(x1, y1)``
    using Bresenham's algorithm.

    Bresenham's algorithm
    ---------------------
    Works entirely with integer arithmetic.  At each step it decides
    whether the next pixel is to the right or diagonally up-right (for a
    line with slope ≤ 1) by tracking the accumulated error term.

    Thickness is achieved by drawing *thickness* parallel offset lines.

    Parameters
    ----------
    img            : np.ndarray
        Target image.
    x0, y0, x1, y1 : int
        Start and end pixel coordinates.
    color          : int or (R, G, B)
    thickness      : int
        Line width in pixels.  Default 1.

    Returns
    -------
    np.ndarray
    """
    validate_image(img)
    is_gray = img.ndim == 2
    c = _parse_color(color, is_gray)

    def _bresenham_line(img, x0, y0, x1, y1, c):
        """Core Bresenham loop for a 1-pixel-wide line."""
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            _set_pixel(img, y0, x0, c)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0  += sx
            if e2 <  dx:
                err += dx
                y0  += sy

    # For thickness > 1, draw multiple parallel lines offset perpendicular
    # to the main direction
    half = thickness // 2
    dx_main = x1 - x0
    dy_main = y1 - y0
    length  = max(1, np.hypot(dx_main, dy_main))
    # Perpendicular unit vector
    perp_x  = -dy_main / length
    perp_y  =  dx_main / length

    for t in range(-half, half + (1 if thickness % 2 == 1 else 0)):
        ox = round(t * perp_x)
        oy = round(t * perp_y)
        _bresenham_line(img, x0 + ox, y0 + oy, x1 + ox, y1 + oy, c)

    return img


# ──────────────────────────────────────────────────────────────────────────────
# Rectangle
# ──────────────────────────────────────────────────────────────────────────────

def draw_rectangle(
    img: np.ndarray,
    x0: int, y0: int,
    x1: int, y1: int,
    color=255,
    thickness: int = 1,
    filled: bool = False,
) -> np.ndarray:
    """
    Draw an axis-aligned rectangle with corners ``(x0, y0)`` and
    ``(x1, y1)``.

    Parameters
    ----------
    img            : np.ndarray
    x0, y0         : int
        Top-left corner (column, row).
    x1, y1         : int
        Bottom-right corner (column, row).
    color          : int or (R, G, B)
    thickness      : int
        Border width.  Ignored when *filled* is ``True``.
    filled         : bool
        If ``True``, fill the entire rectangle.

    Returns
    -------
    np.ndarray
    """
    validate_image(img)
    H, W = img.shape[:2]
    is_gray = img.ndim == 2
    c = _parse_color(color, is_gray)

    # Ensure top-left / bottom-right ordering
    rx0, rx1 = min(x0, x1), max(x0, x1)
    ry0, ry1 = min(y0, y1), max(y0, y1)

    if filled:
        # Clip rectangle to canvas, then slice-assign (vectorised)
        ry0c = max(0, ry0)
        ry1c = min(H, ry1 + 1)
        rx0c = max(0, rx0)
        rx1c = min(W, rx1 + 1)
        img[ry0c:ry1c, rx0c:rx1c] = c
    else:
        # Draw four edges
        draw_line(img, rx0, ry0, rx1, ry0, c, thickness)  # top
        draw_line(img, rx0, ry1, rx1, ry1, c, thickness)  # bottom
        draw_line(img, rx0, ry0, rx0, ry1, c, thickness)  # left
        draw_line(img, rx1, ry0, rx1, ry1, c, thickness)  # right

    return img


# ──────────────────────────────────────────────────────────────────────────────
# Polygon
# ──────────────────────────────────────────────────────────────────────────────

def draw_polygon(
    img: np.ndarray,
    points: list,
    color=255,
    thickness: int = 1,
    filled: bool = False,
) -> np.ndarray:
    """
    Draw a polygon defined by a list of vertex coordinates.

    Parameters
    ----------
    img      : np.ndarray
    points   : list of (x, y) tuples
        Vertices in order (the polygon is closed automatically).
    color    : int or (R, G, B)
    thickness : int
        Border width (used for outline).
    filled   : bool
        If ``True``, fill the polygon using a scanline algorithm.

    Returns
    -------
    np.ndarray
    """
    validate_image(img)
    if len(points) < 2:
        raise ValueError("A polygon needs at least 2 vertices.")

    is_gray = img.ndim == 2
    c = _parse_color(color, is_gray)

    if filled:
        _fill_polygon(img, points, c)

    # Always draw the outline on top (so edges are visible even when filled)
    n = len(points)
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        draw_line(img, int(x0), int(y0), int(x1), int(y1), c, thickness)

    return img


def _fill_polygon(img: np.ndarray, points: list, color) -> None:
    """
    Fill a polygon using a scanline algorithm.

    For each row (scanline) between y_min and y_max, find all edge
    intersections and fill between paired intersection x-values.
    """
    H, W = img.shape[:2]
    n = len(points)
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]

    y_min = max(0,     int(np.floor(min(ys))))
    y_max = min(H - 1, int(np.ceil(max(ys))))

    for y in range(y_min, y_max + 1):
        intersections = []
        for i in range(n):
            x0, y0 = xs[i], ys[i]
            x1, y1 = xs[(i + 1) % n], ys[(i + 1) % n]
            if y0 == y1:
                continue   # horizontal edge – skip
            if min(y0, y1) <= y < max(y0, y1):
                # x coordinate where this edge crosses row y
                t = (y - y0) / (y1 - y0)
                x_cross = x0 + t * (x1 - x0)
                intersections.append(x_cross)
        intersections.sort()
        for i in range(0, len(intersections) - 1, 2):
            x_start = max(0,     int(np.ceil(intersections[i])))
            x_end   = min(W - 1, int(np.floor(intersections[i + 1])))
            if img.ndim == 2:
                img[y, x_start:x_end + 1] = color
            else:
                img[y, x_start:x_end + 1] = color


# ──────────────────────────────────────────────────────────────────────────────
# Text placement
# ──────────────────────────────────────────────────────────────────────────────

def draw_text(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    font_scale: float = 1.0,
    color=255,
) -> np.ndarray:
    """
    Render *text* onto the image at position ``(x, y)`` (top-left corner).

    Implementation strategy
    -----------------------
    Matplotlib is used to render the text onto a small off-screen RGBA
    canvas via its Agg (raster) backend. The rendered luminance channel acts
    as a mask: wherever brightness > threshold, the text colour is blended
    into the image. This avoids embedding a bitmap font by hand while staying
    within the allowed library set.

    Parameters
    ----------
    img        : np.ndarray
        Target image (modified in-place).
    text       : str
        String to draw.
    x, y       : int
        Top-left position of the text bounding box.
    font_scale : float
        Font size multiplier.  ``1.0`` ≈ 12 pt.
    color      : int or (R, G, B)
        Text colour.

    Returns
    -------
    np.ndarray
        The modified image.
    """
    validate_image(img)
    H, W = img.shape[:2]
    is_gray = img.ndim == 2
    c = _parse_color(color, is_gray)

    # ── Render text to a small RGBA raster ────────────────────────────────
    font_size = max(6, int(12 * font_scale))

    dpi   = 100
    fig_w = max(1, (W - x) / dpi) + 0.5
    fig_h = max(0.3, font_size / dpi) + 0.2

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.set_axis_off()
    ax.text(
        0, 0.5, text,
        fontsize=font_size,
        va="center",
        ha="left",
        color="white",      # white on black → brightness = mask
        transform=ax.transAxes,
    )
    fig.patch.set_facecolor("black")

    # Render to a bytes buffer and read back
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="black")
    plt.close(fig)
    buf.seek(0)

    import matplotlib.image as mpimg
    rendered = mpimg.imread(buf)            # float32 in [0, 1]
    rendered_u8 = (rendered * 255).clip(0, 255).astype(np.uint8)

    # ── Use brightness as mask (white text on black bg) ───────────────────
    # ✅ Fix: alpha is useless here (all 255), use luminance instead
    if rendered_u8.ndim == 3:
        mask = rendered_u8[:, :, :3].mean(axis=2).astype(np.uint8)
    else:
        mask = rendered_u8

    th, tw = mask.shape[:2]

    # ── Paste into target image where mask > threshold ────────────────────
    for ry in range(th):
        for rx in range(tw):
            if mask[ry, rx] > 30:           # suppress background noise
                py, px = y + ry, x + rx
                if 0 <= py < H and 0 <= px < W:
                    img[py, px] = c

    return img