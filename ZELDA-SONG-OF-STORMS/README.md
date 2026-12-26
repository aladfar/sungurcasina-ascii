# Zelda — Song of Storms (3D ASCII)

60 FPS standalone ASCII animation (`1080×1152`, `pools`) inspired by *The Legend of Zelda: Ocarina of Time*.

![Preview](images/preview.jpg)

## Features
- **Pure-NumPy Linear Blend Skinning (LBS):** Poses Young Link's `Armature` skeleton directly in Python with a 2-stage staggered arm lift (elbows → shoulders, right hand leading left) to hold the Ocarina at his mouth right as the first note plays.
- **Hand-Locked Ocarina:** Anchored directly to the posed mouth/wrist coordinates and rotated with Link's yaw.
- **Procedural Kakariko Village Night:** Canyon cliff framing, Death Mountain silhouette, lookout tower beacon, glowing village house windows, central pine tree, lantern post, cobblestone path, crescent moon with moonlit clouds, progressive drizzle → heavy storm, branching lightning bolts, and spinning windmill blades.
- **Audio:** Built-in NumPy synthesizer (`song_of_storms_audio.py`) fallback, or place your own `.mp3` inside `assets/music/`.

## Requirements

- **Python 3.10+**
- **FFmpeg** available on your `PATH` (required to encode `.mp4` video output):
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux (Ubuntu/Debian): `sudo apt install ffmpeg`
- **Python dependencies** (`pillow, numpy`) via `requirements.txt`

## Setup & Run

> **Note:** Third-party `.glb` models are not bundled in this repository. Place your own copies in `assets/`:
> - `assets/TLOZ - Ocarina Of Time - REMAKE - Young Link (3D Model) 2.glb`
> - `assets/zelda_ocarina_of_time_-_ocarina_of_time.glb`
> - `assets/zelda_-_ocarina_of_time_-_kakariko_windmill.glb`

```bash
pip install -r requirements.txt
python zelda_song_of_storms.py --detail pools --duration 16.0 --fps 60
```

Output is saved to `output/shorts/zelda_song_of_storms.mp4` (`1080×1152` standalone ASCII canvas, no split-screen code pane).
