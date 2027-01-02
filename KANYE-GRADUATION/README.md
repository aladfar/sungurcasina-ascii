# Kanye West — Graduation (ASCII)

60 FPS standalone ASCII animation (`1080×1152`, `detailed`) inspired by *Graduation* (*I Wonder*).

![Preview](images/preview.jpg)

## Features
- **Normalized-Convolution Sky Inpainting & Real Cloud Wisps:** Separates Dropout Bear and Universe City cleanly, removes cover text & cap smudges, and scrolls the album's own painted cloud wisps diagonally down-right.
- **Monochrome-to-Drop Reveal:** Opens in a sleek violet-silver monochrome contour (`0–3.6s`) before unlocking full vibrant *Graduation* color on the `4.0s` drop.
- **Detailed + Sobel Directional Edges:** `216`-column 70-character luminance ramp with Sobel edge glyphs (`| - / \\`), persistence trail buffer, and dual-radius Gaussian bloom.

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
python kanye_graduation.py --duration 25.0 --fps 60
```

Output is saved to `output/kanye_graduation.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
