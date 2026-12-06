# Creation Hands — ASCII in Motion

A Python/NumPy split-screen (`9:16`) ASCII animation renderer inspired by Michelangelo's *The Creation of Adam*.

- **Top Canvas (60%):** High-density (`128`-column) ASCII rendering with sub-pixel bilinear motion, an off-screen elbow/wrist pivot arc (`diagonal` mode), a pre-impact repelling energy barrier, and a cosmic lavender-to-violet-to-indigo supernova that disintegrates the hands into drifting ASCII dust.
- **Bottom Pane (40%):** Live-scrolling, syntax-highlighted `creation_hands.py` source code synced with the animation.

## Features

- **60 FPS Sub-Pixel Motion:** Uses affine bilinear sampling (`PIL.Image.Transform.AFFINE`) so ASCII edges glide smoothly instead of jumping column-by-column.
- **Supernova & Synchronized Disintegration:** At impact, a multi-octave asymmetric blast front erodes and detaches the exact hand pixels into turbulent glowing dust particles.
- **Multi-Hue Plasma Gradient:** Smooth spatial transition across lavender, electric violet, and deep cosmic indigo.
- **Fast Direct FFmpeg Piping:** Pre-renders a glyph atlas in NumPy and pipes raw `rgb24` frames straight to `ffmpeg` (no temporary PNG files).

## Requirements

- Python 3.10+
- `ffmpeg` available in your `PATH`
- Python packages in `requirements.txt` (`pillow`, `numpy`)

## Quick Start

```bash
git clone https://github.com/aladfar/creation_hands_ascii.git
cd creation_hands_ascii

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
python creation_hands.py
```

The rendered `1080x1920` 60 FPS video will be saved to `output/creation_hands_in_motion.mp4`.

## CLI Options

```bash
python creation_hands.py \
  --input assets/creation_hands_source.jpg \
  --output output/creation_hands_in_motion.mp4 \
  --motion diagonal \
  --palette ice \
  --duration 12.0 \
  --fps 60 \
  --cols 128
```

| Flag | Options / Default | Description |
| --- | --- | --- |
| `--motion` | `diagonal` / `horizontal` | Hand approach trajectory (`diagonal` uses an elbow-pivot arc) |
| `--palette` | `ice` / `sistine` / `currents` | Base color palette for the hands and HUD |
| `--duration` | `12.0` | Total video duration in seconds |
| `--fps` | `60` | Output frame rate |
| `--cols` | `128` | Horizontal ASCII character grid width |
