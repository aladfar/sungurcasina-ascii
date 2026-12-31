# New Year 2027 — One World (ASCII)

60 FPS standalone ASCII animation (`1080×1152`, `pools` 4-layer character pool) celebrating **New Year 2027** across **16 languages**.

![Preview](images/preview.jpg)

## Features
- **3D Spinning ASCII Earth:** 512×256 FBM coastline relief, drifting white cloud layer, ocean specular glint, night-side city lights, and Fresnel atmospheric rim.
- **Ballistic Fireworks & Drop Shockwave:** Launching rocket trails, 84-spark comet-tail firework bursts with gravity droop, and a radial shockwave at `t = 4.0s`.
- **16-Language Celebration:** *Happy New Year* orbiting the spinning globe in Japanese, Chinese, Korean, Indonesian, Hindi, Bengali, Arabic, Turkish, Russian, Greek, French, German, Italian, Spanish, Portuguese, and English.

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
python new_year_2027.py --duration 16.0 --fps 60
```

Output is saved to `output/new_year_2027.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
