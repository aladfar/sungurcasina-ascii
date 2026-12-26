# From Entropy to Singularity (60 FPS ASCII)

A 3D procedural ASCII-in-motion artwork transitioning from scattered noise to a single point of focus.  
Sequences jittering 3D hexagonal tunnel gates, a swirling particle swarm, a procedural sapphire-amber eye core, and a beat-synced golden shockwave (`pools` mode, `60 FPS`).

![Entropy to Singularity Preview](images/01_preview.png)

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
python neon_core_tunnel.py --output neon_core_tunnel.mp4 --fps 60 --duration 14.0
```

### Options
- `--detail`: `pools` (default), `detailed`, `classic`, `braille`, `dots`
- `--fps`: `60`
- `--duration`: video duration in seconds

## License
© 2026 Enis Sungur (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
