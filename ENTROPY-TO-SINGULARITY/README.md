# From Entropy to Singularity

A 9:16 split-screen **Entropy-to-Singularity** ASCII-in-motion artwork written in Python (`JIN2 pools` mode, `60 FPS`).

> *From chaos and noise to a single point of focus.*

---

## Choreography

1. **01 // ENTROPY** — Scattered 3D noise particles and unaligned jittering hexagonal gates.
2. **02 // ALIGNMENT** — Gates lock into concentric 3D tunnel perspective as the chaotic swarm spirals inward.
3. **03 // CLARITY** — Procedural sapphire-amber eye opens at the core with crisp sclera and iris detail.
4. **04 // SINGULARITY** — Beat-synced golden shockwave and luminous convergence at the center.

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
cd sungurcasina-ascii/ENTROPY-TO-SINGULARITY

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
# Make sure ffmpeg is installed and available on PATH
ffmpeg -version

python neon_core_tunnel.py --detail pools --fps 60 --duration 23.0 --output singularity.mp4
```

---

## License

© 2026 Enis Sunguroğlu ([@sungurcasina](https://instagram.com/sungurcasina)). See [LICENSE.txt](LICENSE.txt).
