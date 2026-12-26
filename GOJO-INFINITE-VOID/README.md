# Gojo Satoru — Infinite Void (60 FPS ASCII)

A `1080×1152`, `60 FPS` Python ASCII-art animation inspired by *Jujutsu Kaisen* — Gojo Satoru (Six Eyes & Infinite Void), rendered in `pools` mode (4-layer character pool + Sobel directional edges, `180`-column crisp grid).  
Features color-preserved foreground with dimmed sky, Six Eyes close-up electric-blue glow, logarithmic zoom through an iris fractal tunnel into an Infinite Void spiral galaxy and 360-star warp field, Persistence Trail Buffer, Ordered Bayer Dithering, and dual-radius Gaussian bloom.

![Gojo Infinite Void Preview](images/01_preview.png)

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required to encode `.mp4` video output):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python dependencies** (`pillow`, `numpy`) via `requirements.txt`

## Quick Start

```bash
pip install -r requirements.txt
python gojo_infinite_void.py --src gojo_six_eyes.jpg --out gojo_infinite_void.mp4 --duration 15.0
```

### Options
- `--src`: path to source image (`gojo_six_eyes.jpg`)
- `--out`: output MP4 path (`gojo_infinite_void.mp4`)
- `--duration`: video duration in seconds (`15.0`)

## License
© 2026 Enis Sunguroğlu (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
