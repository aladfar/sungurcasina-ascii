# Doctor Doom — Latverian Throne (60 FPS ASCII)

A dynamic high-resolution ASCII-in-motion renderer featuring Doctor Doom on the Latverian throne.  
Combines slow-motion wind sway on the green cloak, amber torchlight flares, cold-steel specular glints, dynamic viewport zoom (`1.00x -> 3.40x`), and dual-radius Gaussian bloom.

![Doctor Doom Preview](images/01_preview.png)

## Quick Start

```bash
pip install -r requirements.txt
python dr_doom_throne.py --input dr_doom_source.jpg --output dr_doom_throne.mp4
```

### Options
- `--input`: path to source image (`dr_doom_source.jpg`)
- `--output`: output MP4 path
- `--fps`: `60`
- `--duration`: video duration in seconds

## License
© 2026 Enis Sungur (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
