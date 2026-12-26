# Gojo Satoru — Infinite Void (ASCII in Motion)

1080×1152 · 60 FPS Python ASCII-art animation inspired by *Jujutsu Kaisen* — Gojo Satoru (Six Eyes & Infinite Void).

- **Detail Mode:** `pools` (4-layer character pool + Sobel directional edges, `180`-col crisp grid)
- **Effects:** Color-preserved foreground with dimmed sky, Six Eyes close-up electric-blue glow, logarithmic zoom through an iris fractal tunnel into an Infinite Void spiral galaxy & 360-star warp field, Persistence Trail Buffer, Ordered Bayer Dithering, and dual-radius Gaussian bloom.

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required to encode `.mp4` video output):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python dependencies** (`pillow, numpy`) via `requirements.txt`

## Usage

```bash
pip install -r requirements.txt
python gojo_infinite_void.py
```
