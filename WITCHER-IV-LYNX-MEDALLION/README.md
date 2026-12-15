# The Witcher IV — Lynx Medallion (3D ASCII)

60 FPS standalone true-color 3D ASCII spinning illusion (`1080×1152`, `detailed` 70-char + Sobel directional outlines) of the School of the Lynx Medallion.

![Preview](images/preview.jpg)

## Features
- **Pure-NumPy GLB Surface Sampler (`glb_loader.py`):** Samples 75,000 area-weighted 3D surface points, normals, and embedded texture colors directly from `.glb` without external 3D libraries.
- **Detailed + Sobel Edge Pipeline:** 2×2 supersampled projection, Ordered Bayer 4×4 dithering, Sobel directional edge characters (`|`, `-`, `/`, `\`), persistence trail buffer, and dual-radius Gaussian bloom.
- **Seamless 360° Spin:** Continuous Y-axis rotation with front-surface crimson Lynx eyes, sweeping metallic key light, and drifting Witcher embers.

## Setup & Run

> **Note:** Third-party `.glb` models are not bundled in this repository. Place `lynx_witcher_medallion.glb` in `assets/`.

```bash
pip install -r requirements.txt
python lynx_medallion.py --duration 15.0 --fps 60
```

Output is saved to `output/lynx_medallion_ascii.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
