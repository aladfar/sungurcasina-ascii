# Musashi — Stance Water (60 FPS ASCII)

A generative ASCII & dot-matrix code-art renderer inspired by Takehiko Inoue's *Vagabond* (Miyamoto Musashi).  
Combines a rainy night sky, wind-fluttering hair & hakama, a smooth close-up eye focus, a rigid 3-tone katana slash, chaotic gravity-driven water droplets, and landing-synced surface ripples.

![Musashi Preview](images/01_preview.png)

## Quick Start

```bash
pip install -r requirements.txt
python musashi_slash.py --output musashi_water_slash.mp4 --detail dots --fps 60
```

### Options
- `--detail`: `dots` (recommended), `detailed`, `pools`, `braille`, `classic`
- `--fps`: `60`
- `--duration`: video duration in seconds
- `--no-audio`: disable synthesized audio track

## License
© 2026 Enis Sungur (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
