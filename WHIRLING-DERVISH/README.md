# Whirling Dervish — Oneness

A 9:16 split-screen **3D Whirling Sufi Dervish (*Semazen*)** ASCII-in-motion artwork written in Python (`JIN2 pools` mode, `180` columns, `60 FPS`).

> *From stillness, to galaxies, to one.*

---

## Choreography

1. **Niyaz (`0–2s`)** — Stillness before the turn, arms crossed across the chest.
2. **Sema (`2–5s`)** — Arms open (right palm skyward, left palm earthward) as the 14-pleated *tennure* flares into a calm `2.4 r/s` spin.
3. **Spiral Core (`5–9s`)** — Two logarithmic spiral arms emerge directly from the dervish's outstretched arms (`0` & `π`), while the figure warms and compacts into a peach-gold galactic bulge.
4. **JWST Deep Field (`9–12s`)** — Camera pulls out to reveal 320 colorful 3D-tilted galaxies and 9,500 stars across deep space.
5. **Oneness (`12–14s`)** — All galaxies and stars stream inward along staggered spiral paths into one single luminous point at the center of the screen.

---

## Preview

| Sema | Deep Field | Oneness |
| :---: | :---: | :---: |
| ![Sema](images/01_sema.png) | ![Deep Field](images/02_deep_field.png) | ![Oneness](images/03_oneness.png) |

---

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required for `.mp4` video encoding):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python packages** in `requirements.txt` (`pillow`, `numpy`)

---

## Run

```bash
git clone https://github.com/aladfar/sungurcasina-ascii.git
cd sungurcasina-ascii/WHIRLING-DERVISH

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
# Make sure ffmpeg is installed and available on PATH
ffmpeg -version

python whirling_dervish.py --output whirling_dervish.mp4 --cols 180 --duration 14.0 --fps 60
```

---

## License

© 2026 Enis Sunguroğlu ([@sungurcasina](https://instagram.com/sungurcasina)). See [LICENSE.txt](LICENSE.txt).
