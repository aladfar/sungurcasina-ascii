# Atlas — Carry the World (3D ASCII)

60 FPS standalone true-color 3D ASCII seamless loop (`1080×1152`, `pools` + Sobel directional outlines) of Atlas carrying a rotating 3D Earth.

![Preview](images/preview.jpg)

## Features
- **True 3D Raycasted Earth:** Equirectangular landmask with continents, oceans, Phong/Fresnel atmospheric rim lighting, and a tilted orbital ring occluded behind Atlas's head and hands.
- **2–3% Lifelike Statue Motion:** Subtle breathing, chest expansion, and weight-balance sway synchronized with the Earth in his hands.
- **Deep Space Starfield & Shooting Stars:** `320` twinkling stars and `7` diagonal meteor streaks across the pure OLED black void.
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
python atlas_ascii.py --duration 12.0 --fps 60
```

Output is saved to `atlas_world_loop.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
