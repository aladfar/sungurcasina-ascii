# Creation Hands (60 FPS ASCII)

A procedural ASCII supernova & disintegration renderer inspired by Michelangelo's *The Creation of Adam*.  
Separates both hands with sub-pixel bilinear motion, an off-screen elbow/wrist pivot arc, directional Sobel edge glyphs, and a cosmic lavender-to-indigo supernova that dissolves the hands into drifting ASCII dust.

![Creation Hands Preview](images/01_preview.png)

## Quick Start

```bash
pip install -r requirements.txt
python creation_hands.py --output creation_hands.mp4 --fps 60 --duration 12.0
```

### Options
- `--detail`: `detailed` (default), `pools`, `classic`, `braille`, `dots`
- `--palette`: `ice`, `sistine`, `currents`
- `--motion`: `horizontal`, `diagonal`
- `--fps`: `60`
- `--duration`: video duration in seconds

## License
© 2026 Enis Sungur (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
