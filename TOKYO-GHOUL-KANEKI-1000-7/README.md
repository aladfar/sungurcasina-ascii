# Tokyo Ghoul — Kaneki 1000-7 (60 FPS ASCII)

A `1080×1152`, `60 FPS` Python ASCII-art animation inspired by *Tokyo Ghoul* — Kaneki Ken (`1000 - 7`), rendered in `detailed` mode (70-character luminance ramp + Sobel directional edges, `148`-column crisp grid).  
Features swaying hair tips, a darkening human-to-ghoul transition with organic radial emergence from the crimson *kakugan* eye, 4 curved *Rinkaku kagune* tentacles, high-contrast OLED drop, and dual-radius Gaussian bloom.

![Tokyo Ghoul Kaneki 1000-7 Preview](images/01_preview.png)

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
python kaneki_1000_7.py --output kaneki_1000_7.mp4 --duration 15.0 --fps 60
```

### Options
- `--output`: output MP4 path (`kaneki_1000_7.mp4`)
- `--duration`: video duration in seconds (`15.0`)
- `--fps`: frames per second (`60`)

## License
© 2026 Enis Sunguroğlu (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
