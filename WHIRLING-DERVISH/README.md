# Whirling Dervish — Oneness (60 FPS ASCII)

A 3D Whirling Sufi Dervish (*Semazen*) ASCII-in-motion artwork (`180` columns, `pools` mode, `60 FPS`).  
Morphs from Niyaz stillness and Sema spin into dual logarithmic spiral arms, pulls out to a JWST deep field of 320 3D galaxies, and converges back into one luminous point of Oneness.

![Whirling Dervish Preview](images/01_sema.png)

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required to encode `.mp4` video output):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python dependencies** (`pillow, numpy`) via `requirements.txt`

## Quick Start

```bash
pip install -r requirements.txt
python whirling_dervish.py --output whirling_dervish.mp4 --fps 60 --duration 14.0
```

### Options
- `--detail`: `pools` (default), `detailed`, `classic`, `braille`, `dots`
- `--fps`: `60`
- `--duration`: video duration in seconds

## License
© 2026 Enis Sungur (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
