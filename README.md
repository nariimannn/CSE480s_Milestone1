# minicv — Milestone 1

**CSE480: Machine Vision — Ain Shams University, Spring 2026**

A pure-NumPy image-processing library that emulates a subset of OpenCV,
built from scratch using only NumPy, Matplotlib, and the Python standard library.

---

## Project Structure

```
milestone1/
├── minicv/                  ← The library package
│   ├── __init__.py          ← Public API (import everything from here)
│   ├── utils.py             ← Shared validation & dtype helpers
│   ├── io.py                ← read_image, export_image, to_grayscale, to_rgb
│   ├── core.py              ← normalize, clip_pixels, pad, convolve2d, spatial_filter
│   ├── filters.py           ← mean/gaussian/median filters, thresholding, Sobel,
│   │                           bit-plane slicing, histogram, laplacian, unsharp_mask
│   ├── transforms.py        ← resize, rotate, translate
│   ├── features.py          ← color_histogram, hu_moments, hog, lbp
│   └── drawing.py           ← draw_point, draw_line, draw_rectangle,
│                               draw_polygon, draw_text
├── notebooks/
│   └── milestone1_demo.ipynb ← Full demo of every function
├── test_images/             ← Created by the notebook
├── requirements.txt
└── README.md
```

---

## Setup in VS Code

### 1. Install dependencies

Open a terminal in VS Code (`Ctrl + `` ` ``) and run:

```bash
pip install numpy matplotlib pandas jupyter ipykernel
```

### 2. Select the Python interpreter

Press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose your environment.

### 3. Open the notebook

Open `notebooks/milestone1_demo.ipynb` in VS Code.
When prompted, select the same Python kernel you just configured.

### 4. Run all cells

Click **Run All** (▶▶) at the top of the notebook, or press `Shift+Enter`
to run cells one at a time.

---

## Quick usage

```python
import minicv as cv
import numpy as np

# Load an image
img = cv.read_image("photo.jpg")           # returns NumPy uint8 array

# Convert to grayscale
gray = cv.to_grayscale(img)

# Blur with a Gaussian filter
blurred = cv.gaussian_filter(gray, ksize=5, sigma=1.5)

# Detect edges with Sobel
edges = cv.sobel_gradients(gray)["magnitude"]

# Resize to 128×128
small = cv.resize(img, 128, 128, method="bilinear")

# Rotate 45 degrees
rotated = cv.rotate(img, angle=45)

# Extract HOG features
hog_vec = cv.hog(gray, cell_size=8, num_bins=9)

# Draw on the image
cv.draw_rectangle(img, 10, 10, 100, 100, color=(255, 0, 0), thickness=2)
cv.draw_text(img, "Hello!", x=10, y=120, font_scale=1.5, color=(255, 255, 0))

# Save result
cv.export_image(img, "result.png")
```

---

## Module reference

| Module | Key functions |
|---|---|
| `io` | `read_image`, `export_image`, `to_grayscale`, `to_rgb` |
| `core` | `normalize` (3 modes), `clip_pixels`, `pad` (3 modes), `convolve2d`, `spatial_filter` |
| `filters` | `mean_filter`, `gaussian_kernel`, `gaussian_filter`, `median_filter`, `threshold_global`, `threshold_otsu`, `threshold_adaptive`, `sobel_gradients`, `bit_plane_slice`, `histogram`, `histogram_equalization`, `laplacian_filter`, `unsharp_mask` |
| `transforms` | `resize` (nearest + bilinear), `rotate`, `translate` |
| `features` | `color_histogram`, `hu_moments`, `hog`, `lbp` |
| `drawing` | `draw_point`, `draw_line`, `draw_rectangle`, `draw_polygon`, `draw_text` |

---

## Math & Algorithms Notes

### Convolution
True 2-D convolution flips the kernel before the sliding dot-product:

```
out[y,x] = Σ_{i,j} K[kH-1-i, kW-1-j] · img_padded[y+i, x+j]
```

Implemented with NumPy `stride_tricks` (zero Python pixel loops).

### Gaussian Kernel
```
G(x,y) = exp(-(x²+y²) / 2σ²),  then normalise to sum=1
```
Rule of thumb: ksize ≈ 6σ to capture 99.7% of the mass.

### Otsu Thresholding
Maximise between-class variance over all thresholds t ∈ [0,255]:
```
σ²_B(t) = w₀(t)·w₁(t)·(μ₀(t) - μ₁(t))²
```
Vectorised over 256 bins in one NumPy operation.

### Bilinear Interpolation (resize/rotate)
Each output pixel is blended from the four surrounding source pixels
using fractional distances as weights.

### HOG
Cell → orientation histogram → block-wise L2 normalisation → concatenate.

### LBP
For each pixel, compare 8 circular neighbours. Encode comparisons as
binary bits. Histogram of uniform patterns (≤ 2 transitions) = descriptor.
