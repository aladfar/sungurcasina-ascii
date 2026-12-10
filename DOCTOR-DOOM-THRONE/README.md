# Doctor Doom — Latverian Throne (60 FPS ASCII)

Dynamic high-resolution ASCII-in-motion renderer in pure Python (`NumPy` + `Pillow` + `FFmpeg`).

- **Detail mode:** `detailed` (70-level character ramp + Sobel directional edge glyphs)
- **Effects:**
  - Slow-motion wind sway on Doom's green cloak
  - Choir-hit amber torchlight flare & cold-steel specular glint
  - Dynamic per-frame high-res viewport resampling (`1.00x -> 3.40x` mask close-up)
  - Ordered Bayer dithering, persistence trail buffer, and dual-radius Gaussian bloom

## Usage

```bash
pip install numpy pillow
python dr_doom_throne.py --input dr_doom_source.jpg --output dr_doom_throne.mp4
```
