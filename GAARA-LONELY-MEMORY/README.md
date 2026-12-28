# Gaara — Lonely Memory (60 FPS ASCII)

A `1080×1152`, `60 FPS` Python ASCII-art animation inspired by *Naruto* (Young Gaara & Naruto), rendered in `detailed` mode (70-character luminance ramp + Sobel directional edges).  
Features a 4× high-resolution single-world projective camera dive into the Moon disc (`1.00 → 4.80×`), revealing the second scene hidden inside the Moon's glow, Ordered Bayer Dithering, and dual-radius Gaussian bloom.

![Gaara Lonely Memory Preview](images/01_preview.png)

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
python gaara_lonely_memory.py --teddy-ref gaara_teddy_ref.jpg --naruto-ref gaara_naruto_ref.jpg --output gaara_lonely_memory.mp4 --duration 25.0 --fps 60
```

### Options
- `--output`: output MP4 path (`gaara_lonely_memory.mp4`)
- `--teddy-ref`: path to Young Gaara & Teddy Bear reference image (`gaara_teddy_ref.jpg`)
- `--naruto-ref`: path to Gaara & Naruto reference image (`gaara_naruto_ref.jpg`)
- `--duration`: video duration in seconds (`25.0`)
- `--fps`: frames per second (`60`)

## License
© 2026 Enis Sunguroğlu (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
