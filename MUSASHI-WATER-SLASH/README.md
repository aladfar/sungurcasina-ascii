# Musashi — Stance Water (ASCII / Dot-Matrix in Motion)

A Python/NumPy split-screen (9:16, 60 FPS) generative code-art video inspired by Takehiko Inoue's *Vagabond* (Miyamoto Musashi).

- **Top Canvas (60%):** Rainy midnight sky, twinkling stars, wind-fluttering hair & hakama, a smooth zoom-in to Musashi's closed-eyes close-up focus (`focus` stillness), and a rigid 3-tone katana slash that atomizes the water arc into chaotic gravity-driven droplets with landing-synced surface ripples and blade-tip (*kissaki*) drips.
- **Bottom Pane (40%):** Scene-synced, syntax-highlighted `musashi_slash.py` source code jumping to the active physics/rendering section at a constant 2.5 lines/sec scroll speed.

## Features

- **5 Detail Modes:** `dots` (square-cell LED/CRT dot matrix with Bayer dithering & dual-radius bloom — recommended at 180–220 cols), `detailed` (70-char + Sobel directional edges), `pools` (4-tier character shimmer), `braille` (2x4 sub-pixel), and `classic` (10-char).
- **Rigid Katana Layer & Cutout Masking:** Separates Musashi's silhouette (`musashi_cutout.png`) and rotates the 3-tone curved katana (`mune`, `shinogi`, `ha`, `habaki`, `tsuba`) rigidly around the shoulder/elbow pivot so the blade never tears.
- **Chaotic Water Breakup & Synced Ripples:** Diagonal turbulent cut boundary, varied droplet drag/gravity, and surface ripples triggered only when falling droplets reach the water line.
- **Optional Synthesized Far-East Audio (`musashi_audio.py`):** Stereo rain, Zen drone + Hirajoshi koto plucks, katana whoosh, and water splash (`--no-audio` to disable for external music).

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
cd sungurcasina-ascii/MUSASHI-WATER-SLASH

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
# Make sure ffmpeg is installed and available on PATH
ffmpeg -version

python musashi_slash.py --detail dots --cols 180 --bloom 0.65 --duration 12.0 --fps 60
```

The rendered 1080x1920 video will be saved to `output/musashi_water_slash.mp4`.

## CLI Options

| Flag | Options / Default | Description |
| --- | --- | --- |
| `--detail` | `detailed` / `dots` / `pools` / `braille` / `classic` | Rendering mode (`dots` at 180 cols used for the release) |
| `--cols` | `300` (`180` recommended for `dots`) | Horizontal grid column count |
| `--bloom` | `0.45` (`0.65` for `dots`) | Dual-radius Gaussian bloom strength |
| `--trail` | `0.22` | Persistence trail decay (`0.0` disables) |
| `--dither` | `0.06` | Ordered Bayer dither strength |
| `--no-audio` | flag | Disable built-in synthesized soundtrack |
| `--duration` | `12.0` | Total video duration in seconds |
| `--fps` | `60` | Output frame rate |

## License & Credit

© 2026 Enis Sunguroğlu (`@sungurcasina`). Personal study only — do not copy, sell, or repost without credit. See [LICENSE.txt](LICENSE.txt).
