# Red Dead Redemption II — Final Sunrise (ASCII)

60 FPS standalone ASCII animation (`1080×1152`, `detailed`) inspired by *Red Dead Redemption II*.

![Preview](images/preview.jpg)

## Features
- **Pulsing Sunrise & Volumetric God Rays:** Breathing golden-amber sun core and multi-lobed god rays fanning across the misty pine valley toward Arthur Morgan.
- **Drifting Valley Mist & Dust Motes:** Tileable FBM mountain fog and 44 floating golden dust motes in the warm ridge air.
- **High Honor Buck Zoom Finale:** Smooth camera push-in (`9.2s → 16.0s`) onto the luminous golden *High Honor* buck before fading out to OLED black, rendered with Sobel directional edge glyphs (`| - / \`), persistence trail buffer, and Gaussian bloom.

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
python rdr2_final_sunrise.py --duration 16.0 --fps 60
```

Output is saved to `output/rdr2_final_sunrise.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
