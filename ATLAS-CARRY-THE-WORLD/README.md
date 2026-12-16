# Atlas — Carry the World (60 FPS ASCII Art)

Seamless 12-second 60 FPS ASCII-in-motion artwork (`1080x1152`) built in Python:
- **True 3D Rotating Earth** with continents, oceans, Phong/Fresnel atmospheric rim lighting, and a tilted orbital ring behind Atlas's head.
- **2–3% Lifelike Statue Motion** (subtle breathing, chest expansion, and weight balance).
- **Deep Space Starfield & Shooting Stars** across the pure OLED black void (`320` twinkling stars + `7` meteor streaks).
- **JIN2 `pools` Mode** with `2x2` supersampling, Ordered Bayer dithering, Sobel edge-aware characters, persistence trail buffer, and dual-radius Gaussian bloom.

## Run

```bash
pip install -r requirements.txt
python atlas_ascii.py
```

Requires **FFmpeg** on your `PATH`.
