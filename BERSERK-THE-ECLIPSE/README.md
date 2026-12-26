# Berserk — The Eclipse (60 FPS ASCII)

A `1080×1152`, `60 FPS` Python ASCII-art animation inspired by *Berserk* (1997) — Griffith & The Eclipse, rendered in `detailed` mode (70-character luminance ramp + Sobel directional edges, `148`-column crisp grid).  
Features a golden sunset darkening into a deep blood-crimson Eclipse shadow, Black Sun corona, persistent Brand of Sacrifice seal, God Hand horizon silhouette, glowing Behelit, rising embers, and dual-radius Gaussian bloom.

![Berserk The Eclipse Preview](images/01_preview.png)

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
python berserk_eclipse.py --output berserk_eclipse.mp4 --duration 15.0 --fps 60
```

### Options
- `--output`: output MP4 path (`berserk_eclipse.mp4`)
- `--duration`: video duration in seconds (`15.0`)
- `--fps`: frames per second (`60`)

## License
© 2026 Enis Sunguroğlu (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
