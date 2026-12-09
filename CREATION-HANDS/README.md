# Creation Hands — ASCII in Motion

A Python/NumPy split-screen (9:16) ASCII animation renderer inspired by Michelangelo's *The Creation of Adam*.

- **Top Canvas (60%):** High-density (160-column) ASCII rendering with sub-pixel bilinear motion, an off-screen elbow/wrist pivot arc (diagonal mode), Sobel directional edge characters (`|`, `-`, `/`, `\`), optional 2x4 Braille sub-pixel stippling, dual-radius Gaussian bloom, and a cosmic lavender-to-violet-to-indigo supernova that disintegrates the hands into drifting ASCII dust.
- **Bottom Pane (40%):** Live-scrolling, syntax-highlighted `creation_hands.py` source code synced with the animation.

## Features

- **Edge-Aware 70-Char & Braille Modes:** Supports `classic` (10-char), `detailed` (70-char + Sobel directional edges), and `braille` (2x4 sub-pixel Bayer dithering).
- **True-Color RGB & Stylized Palettes:** Preserves source RGB colors or maps luminance across smooth 256-entry LUTs (`ice`, `sistine`, `currents`).
- **Dual-Radius Bloom:** Fast 4x-downsampled Gaussian glow pass for cinematic highlights.
- **Direct FFmpeg Piping:** Pipes raw `rgb24` frames straight to `ffmpeg` without intermediate PNG files.

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required for `.mp4` video encoding):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python packages** in `requirements.txt` (`pillow`, `numpy`)

## Run

```bash
git clone https://github.com/aladfar/sungurcasina-ascii.git
cd sungurcasina-ascii/CREATION-HANDS

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
# Make sure ffmpeg is installed and available on PATH
ffmpeg -version

python creation_hands.py
```

The rendered 1080x1920 video will be saved to `output/creation_hands_in_motion.mp4`.

## CLI Options

```bash
python creation_hands.py \
  --input assets/creation_hands_source.jpg \
  --output output/creation_hands_in_motion.mp4 \
  --detail detailed \
  --color-mode rgb \
  --motion diagonal \
  --palette ice \
  --bloom 0.55 \
  --duration 12.0 \
  --fps 60 \
  --cols 160
```

| Flag | Options / Default | Description |
| --- | --- | --- |
| `--detail` | `detailed` / `classic` / `braille` | Character detail mode (70-char, 10-char, or 2x4 Braille) |
| `--color-mode` | `rgb` / `palette` | Source true-color RGB or stylized palette LUT |
| `--no-edge-aware` | flag | Disable Sobel directional edge glyphs (`\|`, `-`, `/`, `\`) |
| `--bloom` | `0.55` | Gaussian bloom strength (`0.0` disables) |
| `--motion` | `horizontal` / `diagonal` | Hand approach trajectory (diagonal uses an elbow-pivot arc) |
| `--palette` | `ice` / `sistine` / `currents` | Base color palette for particles, HUD, and palette mode |
| `--duration` | `12.0` | Total video duration in seconds |
| `--fps` | `60` | Output frame rate |
| `--cols` | `160` | Horizontal ASCII character grid width |

## License & Credit

© 2026 Enis Sunguroğlu (`@sungurcasina`). Personal study only — do not copy, sell, or repost without credit. See [LICENSE.txt](LICENSE.txt).
