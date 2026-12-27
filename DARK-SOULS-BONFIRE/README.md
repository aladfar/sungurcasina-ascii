# Dark Souls Bonfire (ASCII)

60 FPS standalone ASCII animation (`1080×1152`, `detailed`) inspired by *Dark Souls*.

![Preview](images/preview.jpg)

## Features
- **Sword-Aware Fluid FBM Fire:** Extracts Euclidean distance fields (`scipy.ndimage.distance_transform_edt`) from the Coiled Sword silhouette and glowing ember bed so multi-octave advected FBM flames erupt from the coals and wrap organically around the spiral blade.
- **Ember Butterfly Ignition:** A glowing butterfly flutters onto screen from `t = 0.0s`, shedding golden dust motes until touching the Coiled Sword at `3.60s` to ignite the Bonfire in sync with the soundtrack swell.
- **Blackbody Fire & Ballistic Sparks:** 8-stop blackbody color ramp, 72 rising ember sparks, Sobel directional edge glyphs (`| - / \`), persistence trail buffer, and dual-radius Gaussian bloom fading out cleanly to OLED black.

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required to encode `.mp4` video output):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python dependencies** (`pillow`, `numpy`, `scipy`) via `requirements.txt`

## Setup & Run

```bash
pip install -r requirements.txt
python dark_souls_bonfire.py --duration 15.0 --fps 60
```

Output is saved to `output/dark_souls_bonfire.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
