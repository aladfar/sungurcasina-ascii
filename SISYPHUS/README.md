# Sisyphus — Eternal Climb (60 FPS 3D ASCII)

A procedural 3D ASCII art renderer inspired by the myth of Sisyphus.  
Combines a Blender-baked Mixamo motion-capture point cloud (`22,000` points, limb `part_ids`, and surface normals) with a rolling craggy 3D boulder, moving mountain slope, and dust particles — rendered at 60 FPS in Python using 4-pool character density and dual-layer Gaussian bloom.

![Sisyphus 3D ASCII Preview](images/01_climbing.png)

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
python sisyphus_3d.py --output sisyphus_3d.mp4 --fps 60 --duration 15.0
```

### Options
- `--detail`: `pools` (default), `detailed`, `classic`, `braille`, `dots`
- `--fps`: `60` (default `30`)
- `--duration`: video duration in seconds
- `--split-screen`: enable 9:16 split-screen live code panel

## License
© 2026 Enis Sungur (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
