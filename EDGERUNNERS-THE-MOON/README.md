# Edgerunners — The Moon (60 FPS ASCII)

A `1080×1152`, `60 FPS` Python ASCII-art animation inspired by *Cyberpunk: Edgerunners* (The Moon), rendered in `detailed` mode (70-character luminance ramp + Sobel directional edges).  
Features a chord-locked rotating Earth texture, David dissolving into rising golden starlight particles, Lucy turning her head with golden rim light, `1.00 → 1.07×` slow zoom, and dual-radius Gaussian bloom.

![Edgerunners The Moon Preview](images/01_preview.png)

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
python edgerunners_moon.py --ref edgerunners_moon_ref.jpg --output edgerunners_moon.mp4 --duration 15.0 --fps 60
```

### Options
- `--output`: output MP4 path (`edgerunners_moon.mp4`)
- `--ref`: path to reference image (`edgerunners_moon_ref.jpg`)
- `--duration`: video duration in seconds (`15.0`)
- `--fps`: frames per second (`60`)

## License
© 2026 Enis Sunguroğlu (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
