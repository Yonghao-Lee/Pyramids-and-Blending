# Multi-Resolution Image Blending & Hybrid Imaging

A Python implementation of Laplacian Pyramid Blending and Hybrid Image creation using NumPy and Scipy. This project demonstrates how to seamlessly merge images across multiple scales and create "hybrid" images that change appearance based on viewing distance.


## Features
* **Pyramid Blending:** Seamlessly blends two images using a mask, avoiding "seams" by blending across different frequency bands.
* **Hybrid Images:** Combines the high-frequency components of one image with the low-frequency components of another.
* **Visualization Tools:** Includes functions to export Gaussian/Laplacian pyramid levels and FFT magnitude spectrums.

## Requirements
* Python 3.x
* NumPy
* SciPy
* Pillow (PIL)
* Matplotlib

```bash
pip install numpy scipy pillow matplotlib
