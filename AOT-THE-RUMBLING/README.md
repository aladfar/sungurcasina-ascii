# Attack on Titan — The Rumbling (ASCII)

60 FPS standalone ASCII animation (`1080×1152`, `detailed`) inspired by *Attack on Titan*.

![Preview](images/preview.jpg)

## Features
- **Parallax March & Seismic Footsteps:** Foreground Colossal Titans bob in a heavy alternating march cadence while the towering Founding Titan looms behind, synced with damped vertical footstep slams and ground dust kicks.
- **2× Supersampled Titan Lightning & Sky Scatter:** Recursive midpoint-displacement lightning bolts with branching forks illuminate the clouds and Founding Titan ribcage, paired with chromatic impact glitch.
- **Billowing FBM Steam & Heat Shimmer:** Two-stage domain-warped FBM steam plumes rise from the marching Colossals with subtle heat-haze refraction, Sobel directional edge glyphs (`| - / \`), persistence trail buffer, and Gaussian bloom.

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
python aot_rumbling.py --duration 15.0 --fps 60
```

Output is saved to `output/aot_rumbling.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
