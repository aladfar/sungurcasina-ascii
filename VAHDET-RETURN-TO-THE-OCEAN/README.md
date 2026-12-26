# Vahdet — Return to the Ocean (60 FPS ASCII Art)

Seamless 15-second 60 FPS standalone ASCII-in-motion tribute (`1080×1152`, `pools` + Sobel directional outlines) of a single drop returning to the infinite ocean.

![Preview](images/preview.jpg)

## Features
- **3D Perspective Night Ocean:** Perspective-foreshortened multi-harmonic waves (`z_persp`) with starlight crest glints and an inverted teardrop reflection rising to meet the drop.
- **Gravity Drop & Water Crown:** Gravity-accelerated teardrop entry with physical surface clipping, a symmetric water crown splash, 16 arcing micro-droplets, and 5 concentric golden-cyan ripples.
- **Cosmos & Union:** Diagonal Milky Way band, 150 twinkling stars, 220 staggered rising starlight motes, a steady beacon star, and subtle audio-reactive glow breathing.
- **`pools` Pipeline:** 2×2 supersampling, Ordered Bayer 4×4 dithering, Sobel directional edge characters (`|`, `-`, `/`, `\`), persistence trail buffer, and dual-radius Gaussian bloom.

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required to encode `.mp4` video output):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python dependencies** (`pillow, numpy`) via `requirements.txt`

## Setup & Run

```bash
pip install -r requirements.txt
python vahdet_ocean.py --duration 15.0 --fps 60
```

Output is saved to `vahdet_ocean.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
