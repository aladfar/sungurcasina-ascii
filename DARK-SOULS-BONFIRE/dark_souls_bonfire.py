"""Standalone 60 FPS detailed-mode (70-char + Sobel edge) Dark Souls Bonfire ASCII animation (1080x1152)."""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter

from ascii_animator import (
    DETAILED_CHARS,
    EDGE_CHARS,
    _apply_bloom,
    _apply_edge_chars,
    _bilinear_warp,
    _build_glyph_mask_atlas,
    _palette_lut,
    find_monospace_font,
)

ROOT = Path(__file__).resolve().parent
BONFIRE_REF = ROOT / "assets" / "dark_souls_bonfire_ref.png"

FIRE_LUT = _palette_lut([
    (0, 0, 0),
    (135, 10, 2),
    (225, 34, 4),
    (255, 82, 8),
    (255, 136, 18),
    (255, 188, 46),
    (255, 228, 128),
    (255, 248, 215),
])


def _build_tileable_fbm(size: int = 256, seed: int = 77) -> np.ndarray:
    """Pre-compute a seamless tileable multi-octave FBM noise texture for fluid fire advection."""
    rng = np.random.default_rng(seed)
    n1 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=11.0, mode="wrap")
    n2 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=5.0, mode="wrap")
    n3 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=2.2, mode="wrap")
    fbm = 0.55 * (n1 / max(1e-6, n1.std())) + 0.30 * (n2 / max(1e-6, n2.std())) + 0.15 * (n3 / max(1e-6, n3.std()))
    fbm = (fbm - fbm.min()) / max(1e-6, fbm.max() - fbm.min())
    return fbm.astype(np.float32)


FBM_TEX = _build_tileable_fbm(256, seed=77)


@dataclass(frozen=True)
class BonfireConfig:
    """Configuration for 1080x1152 standalone 60 FPS Dark Souls Bonfire ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 180
    trail: float = 0.28
    bloom: float = 0.64
    hud_brand: str = "@sungurcasina"
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _extract_bonfire_geometry(src_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact Coiled Sword mask, normalized sword distance field, and ember coal distance field."""
    h, w, _ = src_arr.shape
    lum = 0.299 * src_arr[:, :, 0] + 0.587 * src_arr[:, :, 1] + 0.114 * src_arr[:, :, 2]
    yy, xx = np.mgrid[0:h, 0:w]
    un = xx / float(w)
    vn = yy / float(h)

    sword_mask = (lum > 18.0) & (vn >= 0.18) & (vn <= 0.74) & (un >= 0.42) & (un <= 0.65)
    ember_mask = (vn > 0.66) & (src_arr[:, :, 0] > 65.0) & (src_arr[:, :, 0] > src_arr[:, :, 2] * 1.6)

    sword_dist = distance_transform_edt(~sword_mask).astype(np.float32) / float(w)
    ember_dist = distance_transform_edt(~ember_mask).astype(np.float32) / float(w)
    return sword_mask, sword_dist, ember_dist


def _ignition_curve(t_sec: float, duration: float) -> tuple[float, float, float]:
    """Return (fire_intensity [0..1], flash_burst [0..1], master_fade [0..1])."""
    if t_sec < 3.55:
        return 0.05, 0.0, 1.0
    if t_sec < 4.35:
        u = (t_sec - 3.55) / 0.80
        flash = math.sin(u * math.pi) ** 1.3
        return 0.12 + 0.88 * _smoothstep(u), flash, 1.0
    if t_sec < 12.2:
        pulse = 0.92 + 0.08 * math.sin((t_sec - 4.35) * 3.5)
        return pulse, 0.0, 1.0
    fire_fade = 1.0 - _smoothstep((t_sec - 12.2) / max(0.1, duration - 12.6))
    master_fade = 1.0 - _smoothstep((t_sec - 12.6) / max(0.1, duration - 12.6))
    return 0.02 + 0.90 * fire_fade, 0.0, master_fade


def _sample_advected_fbm(un: np.ndarray, vn: np.ndarray, t_sec: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample upward-advected, domain-warped FBM noise fields for realistic fluid fire."""
    sz = FBM_TEX.shape[0]
    wx_coord = (un * 1.4 * sz) % sz
    wy_coord = ((vn * 1.6 + t_sec * 0.22) * sz) % sz
    warp = _bilinear_warp(FBM_TEX, wx_coord, wy_coord) - 0.5

    fx_coord = ((un * 2.6 + warp * 0.18) * sz) % sz
    fy_coord = ((vn * 2.2 + t_sec * 0.42 + warp * 0.12) * sz) % sz
    fbm_main = _bilinear_warp(FBM_TEX, fx_coord, fy_coord)
    return fbm_main, warp


def _sword_aware_fire(
    sword_dist: np.ndarray,
    ember_dist: np.ndarray,
    un: np.ndarray,
    vn: np.ndarray,
    t_sec: float,
    fire_int: float,
    flash: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic fire erupting from the coals and hugging the exact Coiled Sword geometry."""
    fbm, _ = _sample_advected_fbm(un, vn, t_sec)

    sword_envelope = np.exp(-((sword_dist / (0.042 + 0.036 * fire_int + 0.03 * flash)) ** 2))
    height_profile = np.clip((0.78 - vn) / (0.22 + 0.36 * fire_int + 0.08 * flash), 0.0, 1.0)
    height_taper = np.where(vn <= 0.78, np.power(np.maximum(0.0, 1.0 - height_profile * 0.85), 0.70), 0.0)
    sword_fire = sword_envelope * height_taper * (vn > (0.64 - 0.42 * fire_int))

    coal_fire = np.exp(-((ember_dist / (0.045 + 0.040 * fire_int)) ** 2)) * np.clip((0.82 - vn) / 0.25, 0.0, 1.0)

    fuel = np.maximum(sword_fire, coal_fire)
    turbulent = fuel * (0.45 + 0.95 * fbm) * (0.26 + 0.94 * fire_int + 0.65 * flash)
    core_boost = np.exp(-((ember_dist / 0.035) ** 2)) * (0.25 + 0.60 * fire_int)
    density = np.clip(np.power(np.maximum(turbulent, core_boost), 0.82) * 1.15, 0.0, 1.0)

    lut_idx = np.clip((density * 255.0).astype(np.int32), 0, 255)
    fire_rgb = FIRE_LUT[lut_idx].astype(np.float32)
    return fire_rgb, density


def _butterfly_path(t_sec: float) -> tuple[float, float]:
    """Graceful S-curve flight from upper-left (t=0.0s) to Coiled Sword (t=3.60s)."""
    prog = _smoothstep(min(1.0, max(0.0, t_sec / 3.60)))
    u = 0.22 + (0.518 - 0.22) * prog + 0.055 * math.sin(prog * math.pi * 2.0)
    v = 0.28 + (0.455 - 0.28) * prog - 0.045 * math.sin(prog * math.pi)
    return u, v


def _ember_butterfly_rgb(un: np.ndarray, vn: np.ndarray, t_sec: float) -> np.ndarray:
    """Render an ethereal glowing butterfly visible from t=0.0s until it touches the sword at t=3.60s."""
    if t_sec > 3.75:
        return np.zeros(un.shape + (3,), dtype=np.float32)

    fade_out = 1.0 if t_sec <= 3.55 else max(0.0, 1.0 - (t_sec - 3.55) / 0.20)
    bu, bv = _butterfly_path(t_sec)

    flap = 0.30 + 0.70 * abs(math.sin(t_sec * 12.5))
    ang = -0.35 + 0.20 * math.cos(t_sec * 3.0)
    ca, sa = math.cos(ang), math.sin(ang)
    dx = (un - bu) * ca - (vn - bv) * sa
    dy = (un - bu) * sa + (vn - bv) * ca

    ax = np.abs(dx) / max(0.008, 0.038 * flap)
    up_wing = np.exp(-(((ax - 0.55) / 0.48) ** 2 + ((dy + 0.014) / 0.018) ** 2))
    lo_wing = np.exp(-(((ax - 0.42) / 0.36) ** 2 + ((dy - 0.014) / 0.014) ** 2))
    body = np.exp(-((dx / 0.0045) ** 2 + (dy / 0.020) ** 2))
    wing_glow = np.clip(np.maximum.reduce([up_wing, lo_wing * 0.85, body * 1.25]) * fade_out, 0.0, 1.2)

    rgb = np.zeros(wing_glow.shape + (3,), dtype=np.float32)
    rgb[:, :, 0] = np.clip(wing_glow * 290.0, 0.0, 255.0)
    rgb[:, :, 1] = np.clip(wing_glow * 210.0, 0.0, 245.0)
    rgb[:, :, 2] = np.clip((wing_glow - 0.35) * 240.0, 0.0, 195.0)

    for k in range(1, 18):
        tb = max(0.0, t_sec - k * 0.065)
        tu, tv = _butterfly_path(tb)
        tu += 0.006 * math.sin(k * 2.3 + t_sec * 6.0)
        tv += 0.005 * math.cos(k * 1.7 + t_sec * 5.0)
        d_mote = np.hypot((un - tu) / 0.006, (vn - tv) / 0.006)
        mote = np.exp(-d_mote * d_mote) * (1.0 - k / 18.0) * 0.75 * fade_out
        rgb[:, :, 0] = np.maximum(rgb[:, :, 0], mote * 255.0)
        rgb[:, :, 1] = np.maximum(rgb[:, :, 1], mote * 170.0)
        rgb[:, :, 2] = np.maximum(rgb[:, :, 2], mote * 55.0)

    return rgb


def _spark_splashes(rows: int, cols: int, t_sec: float, duration: float, fire_int: float, flash: float) -> np.ndarray:
    """Render ballistic rising sparks & ignition splash droplets."""
    sparks = np.zeros((rows, cols, 3), dtype=np.float32)
    n_sparks = 72
    phase_base = t_sec / duration
    for k in range(n_sparks):
        speed = 1.0 + (k % 4) * 0.5
        life = (phase_base * speed + k * 0.137) % 1.0
        seed = ((k * 0.6180339887) % 1.0) - 0.5
        su = 0.515 + seed * (0.10 + 0.34 * life) + 0.022 * math.sin(life * 9.0 * math.pi + k)
        sv = 0.74 - life * (0.36 + 0.36 * fire_int)
        c = int(round(su * (cols - 1)))
        r = int(round(sv * (rows - 1)))
        if 2 <= r < rows - 2 and 2 <= c < cols - 2:
            bright = math.sin(life * math.pi) * (0.28 + 0.88 * fire_int + 0.50 * flash)
            sparks[r, c, 0] = max(sparks[r, c, 0], min(255.0, 255.0 * bright))
            sparks[r, c, 1] = max(sparks[r, c, 1], min(255.0, 145.0 * bright))
            sparks[r, c, 2] = max(sparks[r, c, 2], min(255.0, 32.0 * bright))
            sparks[r + 1, c, 0] = max(sparks[r + 1, c, 0], min(255.0, 220.0 * bright * 0.45))
            sparks[r + 1, c, 1] = max(sparks[r + 1, c, 1], min(255.0, 72.0 * bright * 0.45))
    return sparks


def _build_frame(
    src_arr: np.ndarray,
    sword_mask_src: np.ndarray,
    sword_dist_src: np.ndarray,
    ember_dist_src: np.ndarray,
    t_sec: float,
    duration: float,
    cols: int,
    rows: int,
    atlas: np.ndarray,
    n_levels: int,
    trail_buf: np.ndarray | None,
    trail_decay: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite Coiled Sword + sword-aware fluid FBM fire + butterfly into detailed Sobel ASCII."""
    src_h, src_w, _ = src_arr.shape
    fire_int, flash, master_fade = _ignition_curve(t_sec, duration)

    zoom = 0.98 + 0.04 * math.sin(math.pi * min(1.0, t_sec / duration))
    shake_u = 0.003 * flash * math.sin(t_sec * 44.0)
    shake_v = 0.003 * flash * math.cos(t_sec * 39.0)
    view_w = src_w / zoom
    view_h = src_h / zoom
    x0 = (src_w - view_w) * 0.5 + shake_u * src_w
    y0 = (src_h - view_h) * 0.42 + shake_v * src_h

    xs = np.linspace(x0, x0 + view_w - 1.0, cols, dtype=np.float32)
    ys = np.linspace(y0, y0 + view_h - 1.0, rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    base_rgb = np.stack([_bilinear_warp(src_arr[:, :, c], gx, gy) for c in range(3)], axis=2)
    sword_dist = _bilinear_warp(sword_dist_src, gx, gy)
    ember_dist = _bilinear_warp(ember_dist_src, gx, gy)
    sword_mask = _bilinear_warp(sword_mask_src.astype(np.float32), gx, gy) > 0.35

    un = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    vn = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]

    flicker = 1.0 + 0.18 * math.sin(t_sec * 11.5) + 0.12 * math.cos(t_sec * 18.7)
    rad_light = np.exp(-((ember_dist / 0.24) ** 2)) * 0.75 + np.exp(-((sword_dist / 0.14) ** 2)) * 0.45
    lit_gain = 1.10 + rad_light * (0.40 + 1.10 * fire_int * flicker + 0.80 * flash)
    warm_tint = np.stack([
        1.0 + 0.22 * fire_int * rad_light,
        1.0 + 0.06 * fire_int * rad_light,
        1.0 - 0.12 * fire_int * rad_light,
    ], axis=2)
    lit_base = np.clip(base_rgb * lit_gain[:, :, None] * warm_tint, 0.0, 255.0)

    fire_rgb, fire_dens = _sword_aware_fire(sword_dist, ember_dist, un, vn, t_sec, fire_int, flash)
    sparks_rgb = _spark_splashes(rows, cols, t_sec, duration, fire_int, flash)
    butterfly_rgb = _ember_butterfly_rgb(un, vn, t_sec)

    fire_alpha = np.where(sword_mask, np.clip(fire_dens * 0.56, 0.0, 0.76), np.clip(fire_dens * 0.94, 0.0, 1.0))

    comp_rgb = np.clip(
        (lit_base * (1.0 - fire_alpha[:, :, None] * 0.42) + fire_rgb * fire_alpha[:, :, None] + sparks_rgb + butterfly_rgb) * master_fade,
        0.0,
        255.0,
    ).astype(np.float32)

    grid_lum = (0.299 * comp_rgb[:, :, 0] + 0.587 * comp_rgb[:, :, 1] + 0.114 * comp_rgb[:, :, 2]).astype(np.float32)
    if trail_buf is not None:
        grid_lum = np.maximum(grid_lum, trail_buf * trail_decay * master_fade)
    next_trail = grid_lum.copy()

    indices = np.where(
        grid_lum <= 10.0,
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
    canvas = _apply_bloom(canvas, strength=(0.56 + 0.26 * fire_int + 0.24 * flash) * master_fade)
    return canvas, next_trail


def render_standalone_video(cfg: BonfireConfig, out_path: Path, audio_path: Path | None = None) -> Path:
    """Render standalone 1080x1152 60 FPS Dark Souls Bonfire ASCII animation."""
    font_bold = find_monospace_font(ROOT, bold=True)
    with Image.open(BONFIRE_REF) as im:
        src_arr = np.asarray(im.convert("RGB"), dtype=np.float32)

    sword_mask_src, sword_dist_src, ember_dist_src = _extract_bonfire_geometry(src_arr)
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
        cmd += ["-ss", "37.25", "-i", str(audio_path), "-af", f"afade=t=in:st=0:d=0.4,afade=t=out:st={fade_start:.2f}:d=2.30", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf), "-pix_fmt", "yuv420p", str(out_path)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    n_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    for f_idx in range(n_frames):
        t_sec = f_idx / cfg.fps
        frame, trail_buf = _build_frame(
            src_arr, sword_mask_src, sword_dist_src, ember_dist_src,
            t_sec, cfg.duration, cfg.cols, rows, atlas, len(DETAILED_CHARS), trail_buf, cfg.trail,
        )
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render standalone 1080x1152 60 FPS Dark Souls Bonfire ASCII video.")
    parser.add_argument("--out", type=Path, default=Path("output/dark_souls_bonfire.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--audio", type=Path, default=None)
    args = parser.parse_args()

    cfg = BonfireConfig(duration=args.duration, fps=args.fps)
    res = render_standalone_video(cfg, ROOT / args.out, audio_path=args.audio)
    print(f"Created: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
