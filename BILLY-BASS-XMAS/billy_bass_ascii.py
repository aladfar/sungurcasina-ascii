"""Standalone 3D True-Color ASCII Big Mouth Billy Bass (Christmas Edition) driven by a GLB mesh.

Renders a 1080x1152 standalone ASCII animation (no split-screen code pane) with Z-buffering,
geometric outlines, glowing Christmas string lights, falling snow, and audio-driven lip-sync.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from ascii_3d_raster import (
    AT,
    CHARS,
    FILL,
    make_camera,
    outline_letter,
    rot_x,
    rot_y,
    rot_z,
    smoothstep,
)
from ascii_animator import (
    DENSE_CHARS,
    DETAILED_CHARS,
    EDGE_CHARS,
    _apply_bloom,
    _build_braille_mask_atlas,
    _build_dot_mask,
    _build_glyph_mask_atlas,
    find_monospace_font,
)
from billy_bass_audio import BillyBassAudioTrack, prepare_billy_bass_audio
from glb_loader import load_glb_point_clouds

DEFAULT_GLB = Path("assets/singing_fish_from_the_sopranos.glb")
DEFAULT_MP3 = Path(
    "assets/music/Brenda Lee - Rockin' Around The Christmas Tree (Official Music Video).mp3"
)

LIGHT_DIR = np.array([-0.38, 0.55, 0.74], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)
_RNG = np.random.default_rng(2026)


def _shade_normals(normals: np.ndarray, ambient: float = 0.34) -> np.ndarray:
    ndotl = np.clip(normals @ LIGHT_DIR, 0.0, 1.0)
    rim = np.clip(1.0 - np.abs(normals[:, 2]), 0.0, 1.0) ** 2.0 * 0.20
    return np.clip(ambient + (1.0 - ambient) * ndotl + rim, 0.0, 1.0).astype(np.float32)


def _make_sphere(
    cx: float, cy: float, cz: float, r: float, n_pts: int, rgb: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    nx = np.sin(phi) * np.cos(theta)
    ny = np.cos(phi)
    nz = np.sin(phi) * np.sin(theta)
    pts = np.stack([cx + r * nx, cy + r * ny, cz + r * nz], axis=1)
    nrm = np.stack([nx, ny, nz], axis=1)
    col = np.tile(np.array(rgb, dtype=np.float32), (n_pts, 1))
    return pts, nrm, col


def _load_billy_scene(glb_path: Path) -> dict[str, tuple]:
    """Load and orient the GLB Billy Bass meshes + procedural Christmas decor."""
    samples = {
        "Cube_Material.001_0": 26000,
        "Cube_FishEye1_0": 1500,
        "Cube_FishEye2_0": 1200,
        "Cube.001_Material.004_0": 2400,
        "FishStand_FishStand1_0": 16000,
        "FishStand_FishStand2_0": 7000,
    }
    meshes = load_glb_point_clouds(glb_path, samples_per_mesh=samples, default_samples=3000)

    stand_pts, stand_nrm, stand_col, stand_part = [], [], [], []
    fish_pts, fish_nrm, fish_col, fish_joints = [], [], [], []

    for m in meshes:
        if m.name.startswith("FishStand") or m.name.startswith("Cube.001"):
            col = m.colors.copy()
            if m.name == "FishStand_FishStand2_0":
                col[:] = np.array([156.0, 88.0, 38.0], dtype=np.float32)
            elif m.name == "FishStand_FishStand1_0":
                col = np.clip(col * 0.95 + np.array([22.0, 10.0, 4.0]), 0.0, 255.0)
            else:
                col = np.clip(col * 1.65 + np.array([50.0, 36.0, 14.0]), 0.0, 255.0)
            stand_pts.append(m.points)
            stand_nrm.append(m.normals)
            stand_col.append(col)
            pid = 2 if m.name.startswith("Cube.001") else 1
            stand_part.append(np.full(len(m.points), pid, dtype=np.int32))
        else:
            pts = rot_x(m.points, math.pi / 2.0)
            pts[:, 2] += 0.22
            pts[:, 1] += 0.08
            nrm = rot_x(m.normals, math.pi / 2.0)
            col = m.colors.copy()
            if m.name == "Cube_FishEye1_0":
                col = np.clip(col * 1.8 + 40.0, 0.0, 255.0)
            elif m.name == "Cube_FishEye2_0":
                col[:] = np.array([28.0, 32.0, 36.0], dtype=np.float32)
            else:
                col = np.clip(col * 1.25 + np.array([8.0, 18.0, 6.0]), 0.0, 255.0)
            dom_j = m.joints[np.arange(len(m.joints)), np.argmax(m.weights, axis=1)]
            fish_pts.append(pts)
            fish_nrm.append(nrm)
            fish_col.append(col)
            fish_joints.append(dom_j)

    # Twisted pine garland with golden ribbon & holly berries wrapping the oval plaque
    n_g = 7500
    g_t = np.concatenate([
        np.linspace(math.radians(12), math.radians(168), int(n_g * 0.65)),
        np.linspace(math.radians(198), math.radians(342), int(n_g * 0.35)),
    ])
    twig_r = 0.065 * np.sin(g_t * 28.0) + _RNG.normal(0.0, 0.025, size=len(g_t))
    g_pts = np.stack([
        (1.72 + twig_r) * np.cos(g_t),
        (1.16 + twig_r) * np.sin(g_t),
        _RNG.normal(0.02, 0.035, size=len(g_t)) + 0.03 * np.cos(g_t * 18.0),
    ], axis=1)
    g_nrm = np.stack([
        np.cos(g_t) * 0.45,
        np.sin(g_t) * 0.45,
        np.full(len(g_t), 0.78),
    ], axis=1)
    g_nrm /= np.linalg.norm(g_nrm, axis=1, keepdims=True)
    is_gold_ribbon = np.abs(np.sin(g_t * 9.0)) > 0.90
    g_col = np.where(
        is_gold_ribbon[:, None],
        np.array([255.0, 212.0, 72.0], dtype=np.float32),
        np.where(
            (twig_r > 0.0)[:, None],
            np.array([48.0, 198.0, 82.0], dtype=np.float32),
            np.array([18.0, 96.0, 38.0], dtype=np.float32),
        ),
    )
    stand_pts.append(g_pts)
    stand_nrm.append(g_nrm)
    stand_col.append(g_col)
    stand_part.append(np.full(len(g_t), 3, dtype=np.int32))

    for deg in (28, 60, 120, 152, 224, 316):
        hx = 1.72 * math.cos(math.radians(deg))
        hy = 1.16 * math.sin(math.radians(deg))
        for ox, oy in ((-0.035, 0.0), (0.035, 0.015), (0.0, -0.028)):
            sp, sn, sc = _make_sphere(hx + ox, hy + oy, 0.07, 0.032, 80, (245.0, 36.0, 50.0))
            stand_pts.append(sp)
            stand_nrm.append(sn)
            stand_col.append(sc)
            stand_part.append(np.full(len(sp), 4, dtype=np.int32))

    # Sculpted 3D ribbon bow (loops + hanging tails)
    n_bow = 1800
    bt = _RNG.uniform(0.0, 2.0 * math.pi, size=n_bow)
    bv = _RNG.uniform(-1.0, 1.0, size=n_bow)
    bx = 0.28 * np.sin(bt) / (1.0 + 0.45 * np.cos(bt) ** 2)
    by = 1.22 + 0.14 * np.sin(bt) * np.cos(bt) + bv * 0.045
    bz = 0.09 + 0.04 * np.cos(bt)
    stand_pts.append(np.stack([bx, by, bz], axis=1))
    stand_nrm.append(np.tile([0.0, 0.25, 0.96], (n_bow, 1)))
    stand_col.append(np.tile(np.array([242.0, 34.0, 48.0], dtype=np.float32), (n_bow, 1)))
    stand_part.append(np.full(n_bow, 5, dtype=np.int32))

    for side in (-1.0, 1.0):
        tu = _RNG.uniform(0.0, 1.0, size=450)
        tw = _RNG.uniform(-0.035, 0.035, size=450)
        t_pts = np.stack([side * (0.06 + tu * 0.14) + tw, 1.18 - tu * 0.28, np.full(450, 0.08)], axis=1)
        stand_pts.append(t_pts)
        stand_nrm.append(np.tile([0.0, 0.0, 1.0], (450, 1)))
        stand_col.append(np.tile(np.array([218.0, 24.0, 38.0], dtype=np.float32), (450, 1)))
        stand_part.append(np.full(450, 5, dtype=np.int32))

    # Hanging 3D glass ornaments with gold caps & cords
    for ox, oy, ocol in (
        (-1.78, -0.35, (238.0, 36.0, 52.0)),
        (1.78, -0.35, (248.0, 198.0, 52.0)),
    ):
        cy_cord = np.linspace(oy + 0.12, oy + 0.42, 60)
        stand_pts.append(np.stack([np.full(60, ox), cy_cord, np.full(60, -0.04)], axis=1))
        stand_nrm.append(np.tile([0.0, 0.0, 1.0], (60, 1)))
        stand_col.append(np.tile(np.array([220.0, 195.0, 110.0], dtype=np.float32), (60, 1)))
        stand_part.append(np.full(60, 6, dtype=np.int32))
        cap_p, cap_n, cap_c = _make_sphere(ox, oy + 0.12, -0.04, 0.045, 90, (242.0, 205.0, 88.0))
        stand_pts.append(cap_p)
        stand_nrm.append(cap_n)
        stand_col.append(cap_c)
        stand_part.append(np.full(len(cap_p), 6, dtype=np.int32))
        sp, sn, sc = _make_sphere(ox, oy, -0.04, 0.125, 550, ocol)
        stand_pts.append(sp)
        stand_nrm.append(sn)
        stand_col.append(sc)
        stand_part.append(np.full(len(sp), 6, dtype=np.int32))

    # Slouched 3D Santa Hat anchored on top of the fish head
    n_hat = 3800
    hu = _RNG.uniform(0.0, 1.0, size=n_hat)
    hang = _RNG.uniform(0.0, 2.0 * math.pi, size=n_hat)
    hr = (1.0 - hu) * 0.28
    hx = -1.55 + 0.38 * (hu ** 1.5) + hr * np.cos(hang)
    hy = 0.56 + 0.62 * hu - 0.20 * (hu ** 2.5)
    hz = 0.48 + hr * np.sin(hang)
    hat_pts = np.stack([hx, hy, hz], axis=1)
    hat_nrm = np.stack([np.cos(hang) * 0.85, np.full(n_hat, 0.45), np.sin(hang) * 0.85], axis=1)
    hat_nrm /= np.linalg.norm(hat_nrm, axis=1, keepdims=True)
    hat_col = np.where(
        (hu < 0.20)[:, None],
        np.array([255.0, 255.0, 255.0], dtype=np.float32),
        np.array([255.0, 28.0, 40.0], dtype=np.float32),
    )
    pom_p, pom_n, pom_c = _make_sphere(-1.17, 0.98, 0.48, 0.105, 360, (255.0, 255.0, 255.0))

    return {
        "stand": (
            np.vstack(stand_pts),
            np.vstack(stand_nrm),
            np.vstack(stand_col),
            np.concatenate(stand_part),
        ),
        "fish": (
            np.vstack(fish_pts),
            np.vstack(fish_nrm),
            np.vstack(fish_col),
            np.concatenate(fish_joints),
        ),
        "hat": (
            np.vstack([hat_pts, pom_p]),
            np.vstack([hat_nrm, pom_n]),
            np.vstack([hat_col, pom_c]),
        ),
    }


def _raster_truecolor_3d(
    t: float,
    cols: int,
    rows: int,
    aspect: float,
    points: np.ndarray,
    shade: np.ndarray,
    colors: np.ndarray,
    part_ids: np.ndarray,
    look,
    fov: float = 2.25,
    depth_gap: float = 0.045,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z, _ = look(points)
    zz = np.maximum(z, 0.2)
    sx = (0.5 + (x / zz) * fov * 0.5) * cols
    sy = (0.5 - (y / zz) * fov * 0.5 * aspect) * rows

    order = np.argsort(-z)
    sx, sy, z = sx[order], sy[order], z[order]
    shade_s, col_s, parts_s = shade[order], colors[order], part_ids[order]

    ix = sx.astype(np.int32)
    iy = sy.astype(np.int32)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (z > 0.2)

    part = np.full((rows, cols), -1, dtype=np.int32)
    depth = np.full((rows, cols), 99.0, dtype=np.float32)
    lum = np.zeros((rows, cols), dtype=np.float32)
    rgb = np.zeros((rows, cols, 3), dtype=np.float32)

    solid = ok & (parts_s >= 0)
    if np.any(solid):
        si, sj = iy[solid], ix[solid]
        part[si, sj] = parts_s[solid]
        depth[si, sj] = z[solid]
        lum[si, sj] = shade_s[solid]
        rgb[si, sj] = col_s[solid]
    body = part >= 0

    pp = np.pad(part, 1, constant_values=-1)
    pd = np.pad(depth, 1, constant_values=99.0)
    edge = np.zeros_like(body)
    gx = np.zeros((rows, cols), dtype=np.float32)
    gy = np.zeros((rows, cols), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = pp[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
            nz = pd[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
            out = body & ((nb < 0) | ((nb != part) & (nz > depth + depth_gap)))
            gx += dx * out
            gy += dy * out
            if dx == 0 or dy == 0:
                edge |= out

    rr, cc = np.mgrid[0:rows, 0:cols]
    cell_hash = (rr * 7919 + cc * 104729) % 9973
    level = np.clip((lum * 3.2).astype(np.int32), 0, 3)
    fill = FILL[level, (cell_hash + (t * 4.0 + (cell_hash % 11)).astype(np.int32)) % 12]
    char = np.where(body, np.where(edge, outline_letter(gx, gy), fill), AT[" "])
    lum_out = np.where(body, np.where(edge, np.maximum(0.85, lum), np.clip(0.42 + 0.58 * lum, 0.42, 1.0)), 0.0)

    fx = ok & (parts_s < 0)
    if np.any(fx):
        hidden = body[iy[fx], ix[fx]] & (depth[iy[fx], ix[fx]] < z[fx])
        fi, fj = iy[fx][~hidden], ix[fx][~hidden]
        fc = col_s[fx][~hidden]
        fs = shade_s[fx][~hidden]
        keep = ~body[fi, fj]
        fi, fj, fc, fs = fi[keep], fj[keep], fc[keep], fs[keep]
        if len(fi) > 0:
            char[fi, fj] = np.where(fs > 0.9, AT["*"], np.where(fs > 0.55, AT["+"], AT["."]))
            lum_out[fi, fj] = np.clip(fs, 0.35, 1.45)
            rgb[fi, fj] = fc

    return char, lum_out, rgb


def render_billy_bass_standalone(
    glb_path: Path,
    mp3_path: Path | None,
    output_video: Path,
    duration: float = 22.0,
    fps: int = 60,
    song_offset: float = 6.2,
    cols: int = 160,
    detail: str = "detailed",
    no_audio: bool = False,
) -> Path:
    """Render a standalone 1080x1152 3D Christmas Big Mouth Billy Bass ASCII video."""
    if not glb_path.exists():
        raise FileNotFoundError(
            f"GLB model not found: {glb_path}\n"
            "Download a Big Mouth Billy Bass .glb and place it in assets/ (see README.md)."
        )

    scene = _load_billy_scene(glb_path)
    n_snow = 150
    snow_x = _RNG.uniform(-2.4, 2.4, size=n_snow)
    snow_y = _RNG.uniform(-1.6, 1.6, size=n_snow)
    snow_z = _RNG.uniform(-0.3, 1.0, size=n_snow)
    snow_spd = _RNG.uniform(0.35, 0.70, size=n_snow)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    width, height = 1080, 1152
    cell_w = max(4, width // cols)
    cell_h = max(8, int(round(cell_w * 1.67)))
    rows = max(1, height // cell_h)
    grid_w, grid_h = cols * cell_w, rows * cell_h
    pad_x, pad_y = (width - grid_w) // 2, (height - grid_h) // 2
    aspect = grid_w / max(1, grid_h)

    font_bold = find_monospace_font(root, bold=True)
    dot_mask = None
    if detail == "pools":
        mask_atlas = _build_glyph_mask_atlas(CHARS, font_bold, cell_w, cell_h)
    elif detail == "braille":
        mask_atlas = _build_braille_mask_atlas(cell_w, cell_h)
    elif detail == "dots":
        mask_atlas = np.empty((0, cell_h, cell_w), dtype=np.uint8)
        dot_mask = _build_dot_mask(cell_w, cell_h)
    elif detail == "detailed":
        mask_atlas = _build_glyph_mask_atlas(DETAILED_CHARS + "".join(EDGE_CHARS), font_bold, cell_w, cell_h)
    else:
        mask_atlas = _build_glyph_mask_atlas(DENSE_CHARS + "".join(EDGE_CHARS), font_bold, cell_w, cell_h)

    t_button, t_song_start = 1.9, 3.1
    t_song_end = max(t_song_start + 2.0, duration - 2.2)
    total_frames = int(round(duration * fps))

    audio_wav: Path | None = None
    audio_track: BillyBassAudioTrack | None = None
    if not no_audio and mp3_path is not None and mp3_path.exists():
        audio_wav = output_video.with_suffix(".tmp_audio.wav")
        audio_track = prepare_billy_bass_audio(
            mp3_path=mp3_path,
            wav_out=audio_wav,
            duration=duration,
            fps=fps,
            song_offset=song_offset,
            t_button=t_button,
            t_song_start=t_song_start,
            t_song_end=t_song_end,
        )

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
    ]
    if audio_wav is not None:
        ffmpeg_cmd.extend(["-i", str(audio_wav)])
    ffmpeg_cmd.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"])
    if audio_wav is not None:
        ffmpeg_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    ffmpeg_cmd.extend(["-movflags", "+faststart", str(output_video)])

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    bayer_4x2 = np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0
    bayer_cell = np.tile(bayer_4x2, ((rows + 3) // 4, (cols + 1) // 2))[:rows, :cols]
    bits = np.array([1, 8, 2, 16, 4, 32, 64, 128], dtype=np.int32)
    ramp = DETAILED_CHARS if detail == "detailed" else DENSE_CHARS
    n_levels = len(ramp)
    frame_rgb = np.zeros((height, width, 3), dtype=np.uint8)

    stand_p, stand_n, stand_c, stand_part = scene["stand"]
    f_pts, f_nrm, f_col, f_j = scene["fish"]
    hat_p, hat_n, hat_c = scene["hat"]
    neck_pivot = np.array([-0.82, 0.18, 0.36], dtype=np.float64)
    jaw_pivot = np.array([-1.52, 0.14, 0.41], dtype=np.float64)
    tail_pivot = np.array([0.20, 0.12, 0.36], dtype=np.float64)
    wire_x = np.linspace(-1.82, 1.82, 220)
    wire_y = 1.56 - 0.14 * np.abs(np.sin(wire_x * 1.9))
    wire_p = np.stack([wire_x, wire_y, np.full_like(wire_x, 0.08)], axis=1)
    wire_n = np.tile([0.0, 0.0, 1.0], (len(wire_x), 1))
    wire_c = np.tile(np.array([38.0, 72.0, 42.0], dtype=np.float32), (len(wire_x), 1))
    bulb_x = np.linspace(-1.68, 1.68, 11)
    bulb_y = 1.56 - 0.14 * np.abs(np.sin(bulb_x * 1.9)) - 0.06
    bulb_cols = [
        (255.0, 72.0, 78.0),
        (82.0, 255.0, 130.0),
        (255.0, 232.0, 88.0),
        (108.0, 222.0, 255.0),
    ]
    halo_offsets = np.array([
        (-0.10, 0.0, 0.0), (0.10, 0.0, 0.0), (0.0, 0.11, 0.0), (0.0, -0.11, 0.0),
        (-0.07, 0.08, 0.0), (0.07, 0.08, 0.0), (-0.07, -0.08, 0.0), (0.07, -0.08, 0.0),
    ], dtype=np.float64)

    try:
        for f_idx in range(total_frames):
            t_sec = f_idx / fps
            if audio_track is not None:
                mouth_open = float(audio_track.mouth_env[f_idx])
                beat_env = float(audio_track.beat_env[f_idx])
                light_pulse = float(audio_track.light_pulse[f_idx])
            else:
                # Subtle demo lip-sync when running without an MP3 track
                active = t_song_start <= t_sec <= t_song_end
                mouth_open = (0.5 + 0.5 * math.sin(t_sec * 9.5)) * (0.85 if active else 0.0)
                beat_env = (0.5 + 0.5 * math.sin(t_sec * 4.7)) * (0.8 if active else 0.0)
                light_pulse = 0.4 + 0.5 * (0.5 + 0.5 * math.sin(t_sec * 4.7))

            if t_sec < t_button + 0.12:
                head_turn = 0.0
            elif t_sec < t_song_start:
                head_turn = float(smoothstep((t_sec - (t_button + 0.12)) / max(0.1, t_song_start - t_button - 0.22)))
            elif t_sec <= t_song_end + 0.15:
                head_turn = 1.0
            else:
                head_turn = 1.0 - float(smoothstep((t_sec - (t_song_end + 0.15)) / max(0.1, duration - t_song_end - 0.8)))

            yaw = head_turn * math.radians(65.0)
            jaw_ang = mouth_open * math.radians(36.0)
            tail_ang = math.sin(t_sec * 16.0) * (0.06 + 0.26 * beat_env) if head_turn > 0.1 else 0.0

            is_jaw = f_j == 6
            is_tail = np.isin(f_j, [8, 9])
            fp, fn = f_pts.copy(), f_nrm.copy()

            if np.any(is_tail):
                tp = fp[is_tail] - tail_pivot
                t_weight = np.clip(tp[:, 0] / 1.4, 0.0, 1.0)
                fp[is_tail] = rot_y(tp, tail_ang * t_weight.mean()) + tail_pivot
                fn[is_tail] = rot_y(fn[is_tail], tail_ang * t_weight.mean())
            if np.any(is_jaw):
                jp = fp[is_jaw] - jaw_pivot
                fp[is_jaw] = rot_z(jp, jaw_ang) + jaw_pivot
                fn[is_jaw] = rot_z(fn[is_jaw], jaw_ang)

            head_mask = fp[:, 0] < -0.82
            if np.any(head_mask) and abs(yaw) > 1e-4:
                hp = fp[head_mask] - neck_pivot
                bend = np.clip((-0.82 - fp[head_mask, 0]) / 0.42, 0.0, 1.0)
                bend = bend * bend * (3.0 - 2.0 * bend)
                fp[head_mask] = hp * (1.0 - bend[:, None]) + rot_y(hp, yaw) * bend[:, None] + neck_pivot
                fn[head_mask] = rot_y(fn[head_mask], yaw)

            hat_p_rig = rot_y(hat_p - neck_pivot, yaw) + neck_pivot
            hat_n_rig = rot_y(hat_n, yaw)

            button_press = 1.0 if (t_button <= t_sec <= t_button + 0.22) else 0.0
            led_on = (t_sec >= t_button) and (t_sec <= t_song_end + 0.25)
            btn_z = -0.02 - (0.03 if button_press > 0.2 else 0.0)
            btn_p, btn_n, btn_c = _make_sphere(1.05, -0.72, btn_z, 0.085, 220, (242.0, 42.0, 48.0))
            led_col = (110.0, 255.0, 145.0) if led_on else (75.0, 28.0, 28.0)
            led_p, led_n, led_c = _make_sphere(0.80, -0.72, -0.04, 0.052, 120, led_col)

            bp_l, bn_l, bc_l, bs_l = [wire_p], [wire_n], [wire_c], [np.full(len(wire_p), 0.45, dtype=np.float32)]
            halo_pts_l, halo_col_l, halo_sh_l = [], [], []
            for i, (bx, by) in enumerate(zip(bulb_x, bulb_y)):
                bcol = bulb_cols[i % 4]
                sp, sn, sc = _make_sphere(float(bx), float(by), 0.08, 0.064, 150, bcol)
                sp[:, 1] = float(by) + (sp[:, 1] - float(by)) * 1.40
                twinkle = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(t_sec * 4.4 + i * 0.85))
                glow_val = min(1.45, twinkle * (0.85 + 0.65 * light_pulse))
                if glow_val > 0.95:
                    sc = np.clip(sc * 0.65 + np.array([95.0, 95.0, 95.0], dtype=np.float32), 0.0, 255.0)
                bp_l.append(sp)
                bn_l.append(sn)
                bc_l.append(sc)
                bs_l.append(np.full(len(sp), glow_val, dtype=np.float32))
                if glow_val > 0.65:
                    hp = halo_offsets * (0.85 + 0.45 * glow_val) + np.array([float(bx), float(by), 0.08])
                    halo_pts_l.append(hp)
                    halo_col_l.append(np.tile(np.array(bcol, dtype=np.float32), (len(hp), 1)))
                    halo_sh_l.append(np.full(len(hp), glow_val * 0.75, dtype=np.float32))

            sy_now = 1.6 - ((1.6 - snow_y + t_sec * snow_spd) % 3.2)
            sx_now = snow_x + np.sin(t_sec * 1.4 + snow_y * 3.0) * 0.10
            snow_pts = np.stack([sx_now, sy_now, snow_z], axis=1)
            snow_col = np.tile(np.array([232.0, 246.0, 255.0], dtype=np.float32), (n_snow, 1))
            fx_pts = np.vstack([snow_pts, *halo_pts_l]) if halo_pts_l else snow_pts
            fx_col = np.vstack([snow_col, *halo_col_l]) if halo_col_l else snow_col
            fx_sh = (
                np.concatenate([np.full(n_snow, 0.80, dtype=np.float32), *halo_sh_l])
                if halo_sh_l
                else np.full(n_snow, 0.80, dtype=np.float32)
            )

            all_pts = np.vstack([stand_p, fp, hat_p_rig, btn_p, led_p, *bp_l, fx_pts])
            all_col = np.vstack([stand_c, f_col, hat_c, btn_c, led_c, *bc_l, fx_col])
            all_shade = np.concatenate([
                _shade_normals(stand_n, 0.28),
                _shade_normals(fn, 0.36),
                _shade_normals(hat_n_rig, 0.36),
                _shade_normals(btn_n, 0.35),
                np.full(len(led_p), 1.35 if led_on else 0.2, dtype=np.float32),
                *bs_l,
                fx_sh,
            ])
            n_bulbs_pts = sum(len(x) for x in bp_l)
            all_parts = np.concatenate([
                stand_part,
                np.where(head_mask, 11, 10).astype(np.int32),
                np.full(len(hat_p_rig), 12, dtype=np.int32),
                np.full(len(btn_p), 13, dtype=np.int32),
                np.full(len(led_p), 14, dtype=np.int32),
                np.full(n_bulbs_pts, 15, dtype=np.int32),
                np.full(len(fx_pts), -1, dtype=np.int32),
            ])

            cam_x = -0.18 + 0.28 * math.sin(t_sec * 0.35)
            cam_y = 0.16 + 0.08 * math.cos(t_sec * 0.4)
            look = make_camera((cam_x, cam_y, 5.15), (0.0, 0.12, 0.08))
            char_idx, lum_grid, rgb_grid = _raster_truecolor_3d(
                t_sec, cols, rows, aspect, all_pts, all_shade, all_col, all_parts, look,
            )

            if detail == "pools":
                indices = char_idx
            elif detail == "dots":
                indices = None
            elif detail == "braille":
                lum_n = np.clip(lum_grid, 0.0, 1.0)
                indices = np.zeros((rows, cols), dtype=np.int32)
                for k, bv in enumerate(bits):
                    thresh = ((k + 0.5) / 8.0) * 0.85 + (bayer_cell - 0.5) * 0.25
                    indices += np.where(lum_n > thresh, bv, 0)
            else:
                lum_n = np.clip(lum_grid, 0.0, 1.0)
                indices = np.where(
                    lum_n <= 0.02, 0, np.clip(1 + (lum_n * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1)
                )

            if detail == "dots" and dot_mask is not None:
                cell_rgb_f = np.clip(rgb_grid * np.clip(lum_grid, 0.0, 1.0)[:, :, None], 0.0, 255.0)
                tiles = np.clip(cell_rgb_f[:, :, None, None, :] * dot_mask[None, None, :, :, None], 0.0, 255.0).astype(np.uint8)
            else:
                cell_rgb_u16 = np.clip(rgb_grid * np.clip(0.35 + 0.90 * lum_grid, 0.0, 1.25)[:, :, None], 0.0, 255.0).astype(np.uint16)
                g_masks = mask_atlas[indices][:, :, :, :, None].astype(np.uint16)
                tiles = ((g_masks * cell_rgb_u16[:, :, None, None, :]) >> 8).astype(np.uint8)

            rendered = _apply_bloom(tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3), 0.62)
            frame_rgb[:] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered
            proc.stdin.write(frame_rgb.tobytes())
            if (f_idx + 1) % 150 == 0 or (f_idx + 1) == total_frames:
                print(f"Progress: {f_idx + 1}/{total_frames} frames", flush=True)

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg error (code {ret}): {stderr_out}")
    except Exception:
        proc.kill()
        raise
    finally:
        if audio_wav is not None and audio_wav.exists():
            audio_wav.unlink(missing_ok=True)

    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render standalone 3D ASCII Christmas Big Mouth Billy Bass.")
    parser.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    parser.add_argument("--mp3", type=Path, default=DEFAULT_MP3)
    parser.add_argument("--output", type=Path, default=Path("output/billy_bass_xmas_3d.mp4"))
    parser.add_argument("--duration", type=float, default=22.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--song-offset", type=float, default=6.2)
    parser.add_argument("--cols", type=int, default=160)
    parser.add_argument("--detail", choices=["classic", "detailed", "pools", "braille", "dots"], default="detailed")
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()

    out = render_billy_bass_standalone(
        glb_path=args.glb,
        mp3_path=args.mp3,
        output_video=args.output,
        duration=args.duration,
        fps=args.fps,
        song_offset=args.song_offset,
        cols=args.cols,
        detail=args.detail,
        no_audio=args.no_audio,
    )
    print(f"Standalone Billy Bass Christmas ASCII video created: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
