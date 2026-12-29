"""Standalone 60 FPS detailed-mode (70-char + Sobel edge) Attack on Titan: The Rumbling ASCII animation (1080x1152)."""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ascii_animator import (
    DETAILED_CHARS,
    EDGE_CHARS,
    _apply_bloom,
    _apply_chromatic_glitch,
    _apply_edge_chars,
    _bilinear_warp,
    _build_glyph_mask_atlas,
    find_monospace_font,
)

ROOT = Path(__file__).resolve().parent
RUMBLING_REF = ROOT / "assets" / "aot_rumbling_ref.png"


def _build_tileable_fbm(size: int = 256, seed: int = 99) -> np.ndarray:
    """Pre-compute seamless tileable multi-octave FBM noise for billowing Colossal steam."""
    rng = np.random.default_rng(seed)
    n1 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=12.0, mode="wrap")
    n2 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=5.0, mode="wrap")
    n3 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=2.2, mode="wrap")
    fbm = 0.55 * (n1 / max(1e-6, n1.std())) + 0.30 * (n2 / max(1e-6, n2.std())) + 0.15 * (n3 / max(1e-6, n3.std()))
    fbm = (fbm - fbm.min()) / max(1e-6, fbm.max() - fbm.min())
    return fbm.astype(np.float32)


FBM_TEX = _build_tileable_fbm(256, seed=99)


@dataclass(frozen=True)
class RumblingConfig:
    """Configuration for standalone 1080x1152 60 FPS Attack on Titan: The Rumbling ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 180
    trail: float = 0.28
    bloom: float = 0.60
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _rumbling_envelope(t_sec: float, duration: float) -> tuple[float, float, float, float, float]:
    """Return (intensity, lightning_flash, quake_y, quake_x, master_fade) locked to beats."""
    step_times = (0.10, 1.30, 1.90, 3.40, 4.60, 5.10, 6.70, 7.00, 8.80, 9.60, 11.70, 12.10)
    quake_y = 0.0
    quake_x = 0.0
    for idx, st in enumerate(step_times):
        if st <= t_sec < st + 0.55:
            dt = t_sec - st
            decay = math.exp(-dt * 5.8)
            quake_y += decay * math.sin(dt * 28.0)
            quake_x += decay * math.cos(dt * 21.0 + idx)

    lightning = 0.0
    for lt, amp in ((0.10, 0.85), (5.10, 1.00), (6.70, 1.05), (8.80, 0.72), (11.70, 0.68)):
        if lt <= t_sec < lt + 0.55:
            u = (t_sec - lt) / 0.55
            lightning = max(lightning, math.sin(u * math.pi) ** 1.15 * amp)

    if 4.15 <= t_sec < 4.58:
        intensity = 0.22
    elif 6.45 <= t_sec < 6.68:
        intensity = 0.28
    elif t_sec < 4.15:
        intensity = 0.45 + 0.25 * _smoothstep(t_sec / 3.40)
    elif t_sec < 12.4:
        intensity = 0.72 + 0.28 * _smoothstep((t_sec - 5.10) / 1.6)
    else:
        intensity = max(0.05, 1.0 - _smoothstep((t_sec - 12.4) / max(0.1, duration - 12.4)))

    master_fade = 1.0 if t_sec < 12.6 else 1.0 - _smoothstep((t_sec - 12.6) / max(0.1, duration - 12.6))
    return intensity, lightning, quake_y, quake_x, master_fade


def _draw_jagged_segment(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    rng: np.random.Generator,
    disp: float,
    depth: int,
    intensity: float,
) -> None:
    """Recursively subdivide and draw an anti-aliased midpoint-displacement lightning bolt."""
    if depth <= 0:
        rows, cols = canvas.shape
        x0, y0 = p0[0] * cols, p0[1] * rows
        x1, y1 = p1[0] * cols, p1[1] * rows
        steps = max(3, int(math.hypot(x1 - x0, y1 - y0) * 2.5))
        ts = np.linspace(0.0, 1.0, steps)
        xs = x0 + (x1 - x0) * ts
        ys = y0 + (y1 - y0) * ts
        for x, y in zip(xs, ys):
            ix, iy = int(round(x)), int(round(y))
            if 0 <= iy < rows and 0 <= ix < cols:
                canvas[iy, ix] = max(canvas[iy, ix], intensity)
        return

    mx = 0.5 * (p0[0] + p1[0]) + float(rng.uniform(-disp, disp))
    my = 0.5 * (p0[1] + p1[1]) + float(rng.uniform(-disp * 0.22, disp * 0.22))
    mid = (mx, my)
    _draw_jagged_segment(canvas, p0, mid, rng, disp * 0.56, depth - 1, intensity)
    _draw_jagged_segment(canvas, mid, p1, rng, disp * 0.56, depth - 1, intensity)
    if depth >= 2 and rng.random() < 0.55:
        bx = mx + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.05, 0.13))
        by = my + float(rng.uniform(0.07, 0.17))
        _draw_jagged_segment(canvas, mid, (bx, by), rng, disp * 0.45, depth - 2, intensity * 0.58)


def _titan_lightning_rgb(un: np.ndarray, vn: np.ndarray, t_sec: float, lightning: float) -> tuple[np.ndarray, np.ndarray]:
    """Render high-res anti-aliased Titan lightning bolts + volumetric sky cloud illumination."""
    rows, cols = vn.shape[0], un.shape[1]
    if lightning <= 0.02:
        return np.zeros((rows, cols, 3), dtype=np.float32), np.zeros((rows, cols), dtype=np.float32)

    hr_bolt = np.zeros((rows * 2, cols * 2), dtype=np.float32)
    seed = int(t_sec * 14.0) + 707
    rng = np.random.default_rng(seed)
    strikes = [
        ((0.49 + float(rng.uniform(-0.04, 0.04)), 0.01), (0.52 + float(rng.uniform(-0.05, 0.05)), 0.68), 1.25),
        ((0.25 + float(rng.uniform(-0.05, 0.05)), 0.02), (0.30 + float(rng.uniform(-0.05, 0.05)), 0.56), 0.78),
        ((0.73 + float(rng.uniform(-0.04, 0.04)), 0.03), (0.69 + float(rng.uniform(-0.04, 0.04)), 0.52), 0.65),
    ]
    for p0, p1, amp in strikes:
        _draw_jagged_segment(hr_bolt, p0, p1, rng, disp=0.050, depth=5, intensity=amp * lightning)

    bolt = 0.5 * hr_bolt.reshape(rows, 2, cols, 2).mean(axis=(1, 3)) + 0.5 * hr_bolt.reshape(rows, 2, cols, 2).max(axis=(1, 3))
    inner_halo = gaussian_filter(bolt, sigma=1.1)
    sky_scatter = gaussian_filter(bolt, sigma=7.5) * np.clip((0.72 - vn) / 0.55, 0.0, 1.0)

    core = np.clip(bolt, 0.0, 1.2)
    rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    rgb[:, :, 0] = np.clip(core * 255.0 + inner_halo * 245.0 + sky_scatter * 210.0, 0.0, 255.0)
    rgb[:, :, 1] = np.clip(core * 245.0 + inner_halo * 175.0 + sky_scatter * 105.0, 0.0, 255.0)
    rgb[:, :, 2] = np.clip(core * 215.0 + inner_halo * 55.0 + sky_scatter * 32.0, 0.0, 240.0)
    return rgb, np.clip(sky_scatter * 1.4, 0.0, 1.0)


def _billowing_steam_and_embers(
    un: np.ndarray,
    vn: np.ndarray,
    rows: int,
    cols: int,
    t_sec: float,
    duration: float,
    intensity: float,
    lightning: float,
    quake_mag: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic curling Colossal Titan steam plumes, ground dust kick & volcanic embers."""
    sz = FBM_TEX.shape[0]
    wx = ((un * 1.3 + t_sec * 0.04) * sz) % sz
    wy = ((vn * 1.2 + t_sec * 0.22) * sz) % sz
    warp = _bilinear_warp(FBM_TEX, wx, wy) - 0.5

    fx = ((un * 2.8 + warp * 0.28) * sz) % sz
    fy = ((vn * 2.4 + t_sec * 0.45 + warp * 0.18) * sz) % sz
    fbm_a = _bilinear_warp(FBM_TEX, fx, fy)

    fx2 = ((un * 4.5 - warp * 0.22) * sz) % sz
    fy2 = ((vn * 3.8 + t_sec * 0.65) * sz) % sz
    fbm_b = _bilinear_warp(FBM_TEX, fx2, fy2)

    clouds = np.clip((fbm_a * 0.65 + fbm_b * 0.35 - 0.34) * 2.1, 0.0, 1.0)
    plumes = (
        np.exp(-(((un - 0.24) / 0.11) ** 2)) * np.exp(-(((vn - 0.68) / 0.26) ** 2))
        + np.exp(-(((un - 0.50) / 0.15) ** 2)) * np.exp(-(((vn - 0.72) / 0.24) ** 2))
        + np.exp(-(((un - 0.78) / 0.11) ** 2)) * np.exp(-(((vn - 0.68) / 0.26) ** 2))
    )
    ground_dust = np.exp(-(((vn - 0.90) / 0.11) ** 2)) * (0.45 + 0.95 * quake_mag)
    steam_dens = np.clip(clouds * (plumes * 0.72 + ground_dust * 0.65) * (0.45 + 0.65 * intensity + 0.35 * lightning), 0.0, 0.88)

    heat_from_below = np.clip((vn - 0.42) / 0.52, 0.0, 1.0)
    steam_rgb = np.zeros(steam_dens.shape + (3,), dtype=np.float32)
    steam_rgb[:, :, 0] = steam_dens * (195.0 + 55.0 * heat_from_below)
    steam_rgb[:, :, 1] = steam_dens * (135.0 - 45.0 * heat_from_below + 55.0 * lightning)
    steam_rgb[:, :, 2] = steam_dens * (115.0 - 65.0 * heat_from_below + 45.0 * lightning)

    embers = np.zeros((rows, cols, 3), dtype=np.float32)
    phase_base = t_sec / duration
    for k in range(84):
        speed = 1.0 + (k % 3) * 0.5
        life = (phase_base * speed + k * 0.149) % 1.0
        su = ((k * 0.6180339887) % 0.84) + 0.08 + 0.028 * math.sin(life * 8.0 * math.pi + k)
        sv = 0.94 - life * (0.76 + 0.10 * quake_mag)
        c = int(round(su * (cols - 1)))
        r = int(round(sv * (rows - 1)))
        if 1 <= r < rows - 1 and 1 <= c < cols - 1:
            br = math.sin(life * math.pi) * (0.42 + 0.78 * intensity + 0.35 * quake_mag)
            embers[r, c, 0] = min(255.0, 255.0 * br)
            embers[r, c, 1] = min(255.0, 145.0 * br)
            embers[r, c, 2] = min(255.0, 38.0 * br)
    return steam_rgb + embers, steam_dens


def _build_frame(
    src_arr: np.ndarray,
    t_sec: float,
    duration: float,
    cols: int,
    rows: int,
    atlas: np.ndarray,
    n_levels: int,
    trail_buf: np.ndarray | None,
    trail_decay: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite Founding Titan + Colossals + steam + Titan lightning into detailed Sobel ASCII."""
    src_h, src_w, _ = src_arr.shape
    intensity, lightning, quake_y, quake_x, master_fade = _rumbling_envelope(t_sec, duration)
    quake_mag = min(1.0, abs(quake_y))

    un = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    vn = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]

    march_bob = np.where(vn > 0.55, np.clip((vn - 0.55) / 0.25, 0.0, 1.0), 0.0)
    bob_y = march_bob * (0.008 * abs(math.sin(t_sec * math.pi / 0.75))) * src_h
    heat_wave = march_bob * (0.003 * np.sin(vn * 36.0 - t_sec * 12.0) * (0.4 + 0.6 * intensity)) * src_w

    zoom = 1.02 + 0.06 * _smoothstep(min(1.0, t_sec / duration)) + 0.015 * quake_mag
    shake_u = 0.008 * quake_x + 0.007 * lightning * math.sin(t_sec * 42.0)
    shake_v = 0.018 * quake_y + 0.007 * lightning * math.cos(t_sec * 37.0)
    view_w = src_w / zoom
    view_h = src_h / zoom
    x0 = (src_w - view_w) * 0.5 + shake_u * src_w
    y0 = (src_h - view_h) * 0.45 + shake_v * src_h

    xs = np.linspace(x0, x0 + view_w - 1.0, cols, dtype=np.float32)[None, :] + heat_wave
    ys = np.linspace(y0, y0 + view_h - 1.0, rows, dtype=np.float32)[:, None] + bob_y
    gx = np.broadcast_to(xs, (rows, cols)).astype(np.float32)
    gy = np.broadcast_to(ys, (rows, cols)).astype(np.float32)
    base_rgb = np.stack([_bilinear_warp(src_arr[:, :, c], gx, gy) for c in range(3)], axis=2)

    edge_x = np.clip(1.0 - np.power(np.abs(un - 0.5) / 0.50, 3.2), 0.0, 1.0)
    edge_y = np.clip(1.0 - np.power(np.maximum(0.0, 0.14 - vn) / 0.14, 2.0), 0.0, 1.0)
    vignette = edge_x * edge_y

    steam_rgb, steam_dens = _billowing_steam_and_embers(un, vn, rows, cols, t_sec, duration, intensity, lightning, quake_mag)
    bolt_rgb, sky_scatter = _titan_lightning_rgb(un, vn, t_sec, lightning)

    lit_gain = (0.68 + 0.48 * intensity + 0.90 * lightning + 0.85 * sky_scatter) * vignette
    lit_base = np.clip(base_rgb * lit_gain[:, :, None], 0.0, 255.0)

    u_src = gx / float(src_w)
    v_src = gy / float(src_h)
    eye_d1 = np.hypot((u_src - 0.608) / 0.0085, (v_src - 0.453) / 0.0085)
    eye_d2 = np.hypot((u_src - 0.625) / 0.0085, (v_src - 0.453) / 0.0085)
    eye_glow = np.clip((np.exp(-eye_d1 * eye_d1) + np.exp(-eye_d2 * eye_d2)) * (0.50 + 0.75 * intensity), 0.0, 1.2)
    eye_rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    eye_rgb[:, :, 0] = eye_glow * 75.0
    eye_rgb[:, :, 1] = eye_glow * 255.0
    eye_rgb[:, :, 2] = eye_glow * 135.0

    comp_rgb = np.clip(
        (lit_base * (1.0 - steam_dens[:, :, None] * 0.48) + steam_rgb * vignette[:, :, None] + bolt_rgb + eye_rgb) * master_fade,
        0.0,
        255.0,
    ).astype(np.float32)

    grid_lum = (0.299 * comp_rgb[:, :, 0] + 0.587 * comp_rgb[:, :, 1] + 0.114 * comp_rgb[:, :, 2]).astype(np.float32)
    if trail_buf is not None:
        grid_lum = np.maximum(grid_lum, trail_buf * trail_decay * master_fade)
    next_trail = grid_lum.copy()

    indices = np.where(
        grid_lum <= 12.0,
        0,
        np.clip((grid_lum / 255.0 * (n_levels - 1)).astype(np.int32), 1, n_levels - 1),
    )
    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels, edge_threshold=38.0)

    cell_rgb = np.clip(comp_rgb, 0, 255).astype(np.uint8)
    glyph_masks = atlas[indices].astype(np.float32) / 255.0
    tiles = (cell_rgb[:, :, None, None, :] * glyph_masks[:, :, :, :, None]).astype(np.uint8)
    cell_h, cell_w = atlas.shape[1], atlas.shape[2]
    frame = tiles.transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)

    canvas = np.zeros((1152, 1080, 3), dtype=np.uint8)
    hh = min(1152, frame.shape[0])
    ww = min(1080, frame.shape[1])
    canvas[:hh, :ww] = frame[:hh, :ww]
    if lightning > 0.35:
        canvas = _apply_chromatic_glitch(canvas, amount=lightning * 0.45, seed=int(t_sec * 60))
    canvas = _apply_bloom(canvas, strength=(0.48 + 0.24 * intensity + 0.32 * lightning) * master_fade)
    return canvas, next_trail


def render_standalone_video(cfg: RumblingConfig, out_path: Path, audio_path: Path | None = None) -> Path:
    """Render standalone 1080x1152 60 FPS Attack on Titan: The Rumbling ASCII video."""
    font_bold = find_monospace_font(ROOT, bold=True)
    with Image.open(RUMBLING_REF) as im:
        src_arr = np.asarray(im.convert("RGB"), dtype=np.float32)

    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    cell_w = max(3, cfg.width // cfg.cols)
    cell_h = 10
    rows = cfg.height // cell_h
    atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{cfg.width}x{cfg.height}", "-pix_fmt", "rgb24", "-r", str(cfg.fps),
        "-i", "-",
    ]
    if audio_path and audio_path.exists():
        fade_start = max(0.0, cfg.duration - 2.4)
        cmd += ["-ss", "0.85", "-i", str(audio_path), "-af", f"afade=t=out:st={fade_start:.2f}:d=2.30", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf), "-pix_fmt", "yuv420p", str(out_path)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    n_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    for f_idx in range(n_frames):
        t_sec = f_idx / cfg.fps
        frame, trail_buf = _build_frame(
            src_arr, t_sec, cfg.duration, cfg.cols, rows, atlas, len(DETAILED_CHARS), trail_buf, cfg.trail,
        )
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render standalone 1080x1152 60 FPS Attack on Titan: The Rumbling ASCII video.")
    parser.add_argument("--out", type=Path, default=Path("output/aot_rumbling.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--audio", type=Path, default=None)
    args = parser.parse_args()

    cfg = RumblingConfig(duration=args.duration, fps=args.fps)
    res = render_standalone_video(cfg, ROOT / args.out, audio_path=args.audio)
    print(f"Created: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
