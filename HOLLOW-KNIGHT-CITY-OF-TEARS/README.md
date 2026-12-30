# Hollow Knight — City of Tears (ASCII)

60 FPS standalone ASCII animation (`1080×1152`, `detailed`) inspired by *Hollow Knight*.

![Preview](images/preview.jpg)

## Features
- **City of Tears Bench & Lumafly Lantern:** Aspect-ratio-locked close-up framing of The Knight resting beside its Nail on an ornate Hallownest bench, lit by a softly breathing amber Lumafly lantern.
- **Slanted Rain & Cobblestone Splashes:** Advected FBM cavern mist, slanted silver-blue rain streaks, and animated ring splashes across the stone floor.
- **Rising Sibling / Shade Silhouettes:** Horned Void Sibling shades with glowing pale eyes and tattered shadow tendrils drifting upward behind the foreground scene, rendered with Sobel directional edge glyphs (`| - / \`), persistence trail buffer, and Gaussian bloom.

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required to encode `.mp4` video output):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python dependencies** (`pillow`, `numpy`, `scipy`) via `requirements.txt`

## Setup & Run

```bash
pip install -r requirements.txt
python hollow_knight_city_of_tears.py --duration 15.0 --fps 60
```

Output is saved to `output/hollow_knight_city_of_tears.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
