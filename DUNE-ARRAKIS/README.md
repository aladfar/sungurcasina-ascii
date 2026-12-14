# Dune — Arrakis Sands with Shai Hulud (60 FPS ASCII / LED-Dots)

A generative Arrakis desert standoff rendered at 60 FPS in Python (`216`-column LED/CRT dot-matrix by default, with `pools` and `detailed` ASCII modes).  
Features a living breathing Shai-Hulud sandworm behind a static contour-rippled dune ridge, slow downward-sliding sand grains, wind-blown crest streamers, airborne spice dust, twin Arrakis moons, a cloaked Fremen with glowing Ibad blue eyes, and a gleaming Ornithopter — paired with synthesized desert wind & sub-bass drone audio.

![Dune Arrakis Dots Preview](images/01_preview.png)

## Quick Start

```bash
pip install -r requirements.txt
python dune_arrakis.py --output dune_arrakis.mp4 --fps 60 --duration 14.0
```

### Options
- `--detail`: `dots` (default), `pools`, `detailed`
- `--cols`: grid columns (default `216`)
- `--fps`: frames per second (default `60`)
- `--duration`: video duration in seconds (default `14.0`)
- `--preview`: render a single PNG frame and exit (e.g. `--preview images/01_preview.png`)

## License
© 2026 Enis Sunguroğlu (`@sungurcasina`). See [LICENSE.txt](LICENSE.txt).
