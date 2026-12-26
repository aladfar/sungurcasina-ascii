# Blade Runner 2049 (60 FPS ASCII)

A `1080×1152`, `60 FPS` Python ASCII-art animation inspired by *Blade Runner 2049* ("You Look Lonely"), rendered in `detailed` mode (70-character luminance ramp + Sobel directional edges, `135`-column crisp grid).  
Features hologram scan-wave shimmer on Joi, diagonal neon rain, radial bridge mist glow and rim light on K, and Gaussian bloom.

![Blade Runner 2049 Preview](images/01_preview.png)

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
python blade_runner.py --ref blade_runner_ref.jpg --output blade_runner.mp4 --duration 15.0 --fps 60
```

### Options
- `--output`: output MP4 path (`blade_runner.mp4`)
- `--ref`: path to reference image (`blade_runner_ref.jpg`)
- `--duration`: video duration in seconds (`15.0`)
- `--fps`: frames per second (`60`)

## License
© 2026 Enis Sunguroğlu (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
