# Big Mouth Billy Bass — Christmas Edition (3D ASCII)

60 FPS standalone true-color 3D ASCII animation (`1080×1152`, `detailed` 70-char + geometric outlines) driven by a GLB 3D mesh and audio-synced lip-sync.

![Preview](images/preview.jpg)

## Features
- **Pure-NumPy GLB Surface Sampler (`glb_loader.py`):** Samples dense area-weighted 3D surface points, normals, embedded 1K texture RGB colors, and `JOINTS_0`/`WEIGHTS_0` skin weights with zero external 3D libraries.
- **Audio-Driven Lip-Sync & Beat-Sync (`billy_bass_audio.py`):** Extracts vocal-band (`340–2900 Hz`) envelope for hinged jaw lip-sync and bass-band (`55–180 Hz`) energy for tail swing and string-light pulsing, plus synthesized button click and plastic servo whir SFX.
- **3D Rigged Animation:** Press the red button → green status LED lights up → head and Santa hat turn `65°` outward toward the viewer → jaw drops downward on vocals while the tail swings to the beat.
- **Christmas Scene:** Oval walnut plaque wrapped in a twisted pine garland with golden ribbon and holly berries, sculpted 3D red ribbon bow with hanging tails, hanging glass baubles, catenary string lights with glowing white-hot filament cores and halo particles, slouched Santa hat, and falling 3D snow.
- **Detail Modes:** Supports `detailed` (default), `pools`, `classic`, `braille`, and `dots`.

## Setup & Run

> **Note:** Third-party `.glb` models and copyrighted `.mp3` music are not bundled in this repository. Place your own copies in `assets/`:
> - `assets/singing_fish_from_the_sopranos.glb`
> - `assets/music/Brenda Lee - Rockin' Around The Christmas Tree (Official Music Video).mp3` (optional — runs with a demo lip-sync curve if omitted or with `--no-audio`)

```bash
pip install -r requirements.txt
python billy_bass_ascii.py --detail detailed --duration 22.0 --fps 60
```

Output is saved to `output/billy_bass_xmas_3d.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
