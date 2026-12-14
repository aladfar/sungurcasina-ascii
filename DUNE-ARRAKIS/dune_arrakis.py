"""Arrakis / Dune ASCII & LED-Dots animation renderer (Shai-Hulud Standoff).

Renders a 1080x1152 generative dot-matrix / ASCII animation featuring:
- Static Arrakis foreground dune with contour-following rightward sand ripples
- Slow downward-sliding grains, wind-blown crest streamers, and airborne spice dust
- Twin moons, distant dune horizon haze, Fremen with glowing Ibad eyes & Ornithopter
- Living breathing Shai-Hulud sandworm behind the dune ridge
- Synthesized desert wind, sub-bass Arrakis drone, and thumper pulse audio
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ascii_animator import (
    DETAILED_CHARS,
    EDGE_CHARS,
    CHAR_POOLS,
    _apply_bloom,
    _apply_edge_chars,
    _apply_pool_shimmer,
    _build_dot_mask,
    _build_glyph_mask_atlas,
    find_monospace_font,
)

ROOT = Path(__file__).resolve().parent
WORM_CUTOUT = ROOT / "assets" / "dune_sandworm_cutout.png"


@dataclass(frozen=True)
class DuneConfig:
    """Configuration for 1080x1152 Arrakis / Dune ASCII-in-motion renderer."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 14.0
    cols: int = 216
    detail: str = "dots"  # dots | pools | detailed
    dither: float = 0.08
    trail: float = 0.22
    bloom: float = 0.22
    crf: int = 17
    preset: str = "medium"


def _generate_arrakis_audio(wav_path: Path, duration: float = 14.0, sr: int = 44100) -> Path:
    """Synthesize desert wind, sub-bass Arrakis drone, thumper pulse, and Shai-Hulud roar."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(1965)

    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    wind = np.zeros(n, dtype=np.float32)
    lp = 0.0
    for i in range(n):
        lp = lp * 0.965 + noise[i] * 0.035
        wind[i] = lp
    wind /= max(1e-6, float(np.max(np.abs(wind))))
    wind_swell = 0.55 + 0.45 * np.sin(2.0 * math.pi * 0.25 * t)

    drone = (
        0.48 * np.sin(2.0 * math.pi * 36.71 * t)
        + 0.28 * np.sin(2.0 * math.pi * 55.00 * t + 0.3)
        + 0.18 * np.sin(2.0 * math.pi * 73.42 * t + 0.1 * np.sin(2.0 * math.pi * 0.4 * t))
    )

    thumps = np.zeros(n, dtype=np.float32)
    for beat_t in np.arange(0.8, min(6.2, duration - 1.0), 1.1):
        i0 = int(round(beat_t * sr))
        b_len = min(int(0.45 * sr), n - i0)
        if b_len <= 0:
            continue
        bt = np.arange(b_len, dtype=np.float32) / sr
        f_drop = 92.0 * np.exp(-bt * 12.0) + 32.0
        phase = 2.0 * math.pi * np.cumsum(f_drop) / sr
        thumps[i0 : i0 + b_len] += np.sin(phase) * np.exp(-bt * 8.5) * 0.42

    breach_t = duration * 0.57
    breach_env = np.clip((t - breach_t) / 0.9, 0.0, 1.0)
    roar = (wind * 0.72 + np.sin(2.0 * math.pi * 28.0 * t) * 0.55) * breach_env

    env = np.minimum(1.0, t / 0.5) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 0.6))
    mix_l = (wind * wind_swell * 0.22 + drone * 0.28 + thumps + roar * 0.38) * env
    mix_r = (wind * wind_swell * 0.20 + drone * 0.28 + thumps * 0.95 + roar * 0.40) * env

    peak = max(1e-6, float(max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r)))))
    scale = 0.88 / peak
    pcm = np.stack([mix_l * scale, mix_r * scale], axis=-1)
    pcm_i16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())
    return wav_path


def _dune_ridge_y(x_norm: np.ndarray) -> np.ndarray:
    """Compute the static Arrakis dune ridge (lowered on the right so Shai-Hulud looms clearly)."""
    base = 0.73 - 0.10 * np.tanh((x_norm - 0.50) * 2.8)
    crest = 0.032 * np.sin(x_norm * 4.0 + 0.6) - 0.014 * np.cos(x_norm * 8.2 - 0.4)
    return base + crest


def _draw_twin_moons(
    ss_lum: np.ndarray,
    ss_rgb: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    ss_w: int,
    ss_h: int,
    cell_aspect: float,
) -> None:
    """Render the two iconic moons of Arrakis in the night sky."""
    moons = [
        (ss_w * 0.76, ss_h * 0.20, ss_w * 0.105, (-0.52, -0.28), (246.0, 212.0, 152.0), 182.0),
        (ss_w * 0.24, ss_h * 0.26, ss_w * 0.044, (0.48, -0.35), (168.0, 214.0, 236.0), 148.0),
    ]
    for cx, cy, rad, phase_dir, col, max_l in moons:
        dx = xx - cx
        dy = (yy - cy) / cell_aspect
        dist = np.hypot(dx, dy)
        inside = dist <= rad
        if not np.any(inside):
            continue
        nx = dx[inside] / rad
        ny = dy[inside] / rad
        nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
        ldot = nx * phase_dir[0] + ny * phase_dir[1] + nz * 0.72
        crater = 0.08 * np.sin(nx * 14.0 + ny * 9.0) * np.cos(ny * 17.0 - nx * 6.0)
        lit = np.clip((ldot + crater) * 1.35, 0.0, 1.0)
        lum = np.where(lit > 0.04, 18.0 + lit * max_l, 8.0)
        np.maximum.at(ss_lum, (yy[inside], xx[inside]), lum)
        ss_rgb[yy[inside], xx[inside]] = col


def _draw_fremen_and_ornithopter(
    ss_lum: np.ndarray,
    ss_rgb: np.ndarray,
    ss_w: int,
    ss_h: int,
    cell_aspect: float,
    t_sec: float,
    duration: float,
) -> None:
    """Render the cloaked Fremen with crisp Ibad blue eyes and a gleaming dragonfly ornithopter."""
    fx_norm = 0.22
    fy_norm = float(_dune_ridge_y(np.array([fx_norm], dtype=np.float32))[0])
    fx = int(round(fx_norm * ss_w))
    fy = int(round(fy_norm * ss_h))

    h_fig = max(24, int(ss_h * 0.105))
    for dy in range(-h_fig, 2):
        rel = -dy / h_fig
        half_w = 2.4 + (1.0 - rel) * 5.2 + (1.8 if rel < 0.75 else 0.0)
        wind_sway = int(round(math.sin(t_sec * 8.0 + rel * 4.5) * (1.0 - rel) * 4.0 - (1.0 - rel) * 2.8))
        py = fy + dy
        if not (0 <= py < ss_h):
            continue
        x0 = max(0, int(fx - half_w + wind_sway))
        x1 = min(ss_w, int(fx + half_w + wind_sway * 0.3 + 1))
        if x1 > x0:
            ss_lum[py, x0:x1] = np.maximum(ss_lum[py, x0:x1], 24.0)
            ss_rgb[py, x0:x1] = (16.0, 12.0, 10.0)
            for rx in range(max(x0, x1 - 2), x1):
                ss_lum[py, rx] = max(ss_lum[py, rx], 235.0)
                ss_rgb[py, rx] = (255.0, 208.0, 132.0)

    eye_y = fy - int(h_fig * 0.80)
    for ey in (eye_y, eye_y + 1):
        if 0 <= ey < ss_h:
            for ex in (fx + 1, fx + 2, fx + 3):
                if 0 <= ex < ss_w:
                    ss_lum[ey, ex] = 255.0
                    ss_rgb[ey, ex] = (90.0, 236.0, 255.0)

    t0, t1 = duration * 0.22, duration * 0.68
    if t0 <= t_sec <= t1:
        p = (t_sec - t0) / max(0.1, t1 - t0)
        ox = (-0.08 + p * 1.16) * ss_w
        oy = (0.33 - 0.06 * math.sin(p * math.pi)) * ss_h
        flap = math.sin(t_sec * 64.0)
        for dx_i in range(-11, 12):
            bx = int(round(ox + dx_i))
            by = int(round(oy + dx_i * 0.10))
            for by_off in (0, 1):
                if 0 <= bx < ss_w and 0 <= by + by_off < ss_h:
                    ss_lum[by + by_off, bx] = max(ss_lum[by + by_off, bx], 245.0)
                    ss_rgb[by + by_off, bx] = (255.0, 215.0, 160.0)
        for side in (-1.0, 1.0):
            for wing_off in (-3.0, 3.5):
                for s in np.linspace(0.0, 1.0, 14):
                    wx = int(round(ox + wing_off + s * 16.0 * side * 0.45))
                    wy = int(round(oy + s * 13.0 * flap * side * cell_aspect * 0.55))
                    if 0 <= wx < ss_w and 0 <= wy < ss_h:
                        ss_lum[wy, wx] = max(ss_lum[wy, wx], 225.0)
                        ss_rgb[wy, wx] = (255.0, 234.0, 192.0)


def _load_sandworm_cutout(cutout_path: Path, ss_w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Load pre-cleaned RGBA sandworm cutout and scale cleanly to fit behind the Arrakis dune."""
    im = Image.open(cutout_path).convert("RGBA")
    target_w = int(round(ss_w * 0.96))
    target_h = int(round(target_w * (im.height / float(im.width))))
    im_rs = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.asarray(im_rs, dtype=np.float32)
    alpha = arr[:, :, 3] > 100.0
    rgb = arr[:, :, :3]
    lum = 0.30 * rgb[:, :, 0] + 0.58 * rgb[:, :, 1] + 0.12 * rgb[:, :, 2]
    lum = np.clip((lum - 12.0) * 1.18, 0.0, 255.0)
    return alpha, lum, rgb, target_w, target_h


def _draw_cutout_sandworm(
    worm_cutout: tuple[np.ndarray, np.ndarray, np.ndarray, int, int],
    ss_lum: np.ndarray,
    ss_rgb: np.ndarray,
    ss_w: int,
    ss_h: int,
    fg_ridge: np.ndarray,
    t_sec: float,
) -> None:
    """Composite the 2D sandworm illustration with base-locked living breathing & subtle sway."""
    alpha, w_lum, w_rgb, tw, th = worm_cutout
    breath_dx = int(round(math.cos(t_sec * 1.45) * 2.8))
    breath_dy = int(round(math.sin(t_sec * 1.95) * 3.8))
    x0 = int(round(ss_w * 0.10)) + breath_dx
    y0 = int(round(ss_h * 0.41)) + breath_dy
    x1 = min(ss_w, x0 + tw)
    y1 = min(ss_h, y0 + th)
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    cw = x1 - dx0
    ch = y1 - dy0
    if cw <= 0 or ch <= 0:
        return

    a_crop = alpha[sy0 : sy0 + ch, sx0 : sx0 + cw]
    yy_crop = np.arange(dy0, dy0 + ch, dtype=np.float32)[:, None]
    ridge_crop = fg_ridge[dx0 : dx0 + cw][None, :] * (ss_h - 1)
    vis = a_crop & (yy_crop < ridge_crop + 1.0)
    dist_above = np.maximum(0.0, ridge_crop - yy_crop)
    sand_blend = np.clip(dist_above / 12.0, 0.15, 1.0)

    lum_dst = ss_lum[dy0 : dy0 + ch, dx0 : dx0 + cw]
    rgb_dst = ss_rgb[dy0 : dy0 + ch, dx0 : dx0 + cw]
    lum_src = w_lum[sy0 : sy0 + ch, sx0 : sx0 + cw] * sand_blend + lum_dst * (1.0 - sand_blend)
    rgb_src = w_rgb[sy0 : sy0 + ch, sx0 : sx0 + cw] * sand_blend[:, :, None] + rgb_dst * (1.0 - sand_blend[:, :, None])

    lum_dst[vis] = lum_src[vis]
    rgb_dst[vis] = rgb_src[vis]


def render_dune_arrakis_video(
    output_video: Path,
    config: DuneConfig | None = None,
    preview_path: Path | None = None,
) -> Path:
    """Render 1080x1152 standalone Dune Arrakis ASCII/Dots video (and optional preview PNG)."""
    if config is None:
        config = DuneConfig()

    font_path = find_monospace_font(ROOT, bold=False)

    if config.detail == "dots":
        cell_w = max(5, config.width // config.cols)
        cell_h = cell_w
    else:
        cell_w = max(4, config.width // config.cols)
        cell_h = max(8, int(round(cell_w * 2.0)))

    rows = max(20, config.height // cell_h)
    grid_w = config.cols * cell_w
    grid_h = rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = (config.height - grid_h) // 2
    cell_aspect = cell_w / float(cell_h)

    ss_w, ss_h = config.cols * 2, rows * 2
    worm_cutout = _load_sandworm_cutout(WORM_CUTOUT, ss_w)
    yy_ss, xx_ss = np.mgrid[0:ss_h, 0:ss_w]
    x_norm_ss = xx_ss.astype(np.float32) / max(1, ss_w - 1)
    y_norm_ss = yy_ss.astype(np.float32) / max(1, ss_h - 1)

    if config.detail == "dots":
        dot_mask = _build_dot_mask(cell_w, cell_h, radius_ratio=0.45)
        pool_bounds = (0, 0, 0, 0, 0)
    elif config.detail == "detailed":
        charset = DETAILED_CHARS + "".join(EDGE_CHARS)
        mask_atlas = _build_glyph_mask_atlas(charset, font_path, cell_w, cell_h)
        n_levels = len(DETAILED_CHARS)
        pool_bounds = (0, 0, 0, 0, n_levels)
    else:
        pool_chars = "".join(CHAR_POOLS)
        charset = pool_chars + "".join(EDGE_CHARS)
        mask_atlas = _build_glyph_mask_atlas(charset, font_path, cell_w, cell_h)
        n_levels = len(pool_chars)
        pool_bounds = (
            (0, len(CHAR_POOLS[0])),
            (len(CHAR_POOLS[0]), len(CHAR_POOLS[0]) + len(CHAR_POOLS[1])),
            (len(CHAR_POOLS[0]) + len(CHAR_POOLS[1]), len(CHAR_POOLS[0]) + len(CHAR_POOLS[1]) + len(CHAR_POOLS[2])),
            (len(CHAR_POOLS[0]) + len(CHAR_POOLS[1]) + len(CHAR_POOLS[2]), n_levels),
        )

    bayer4 = (
        np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)
        / 16.0
    )
    bayer_cell = np.tile(bayer4, (rows // 4 + 1, config.cols // 4 + 1))[:rows, :config.cols]
    yy_g, xx_g = np.mgrid[0:rows, 0:config.cols]

    rng = np.random.default_rng(2026)
    n_stars = 95
    star_x = rng.integers(0, ss_w, n_stars)
    star_y = rng.integers(0, int(ss_h * 0.56), n_stars)
    star_phase = rng.uniform(0.0, 2.0 * math.pi, n_stars)

    n_plume = 1200
    plume_x = rng.uniform(0.0, 1.0, n_plume).astype(np.float32)
    plume_y = rng.uniform(0.42, 0.76, n_plume).astype(np.float32)
    plume_age = rng.uniform(0.0, 1.0, n_plume).astype(np.float32)
    plume_life = rng.uniform(1.4, 2.8, n_plume).astype(np.float32)
    plume_spice = rng.random(n_plume) < 0.16

    n_air = 900
    air_x = rng.uniform(0.0, 1.0, n_air).astype(np.float32)
    air_y = rng.uniform(0.06, 0.72, n_air).astype(np.float32)
    air_vx = rng.uniform(0.08, 0.22, n_air).astype(np.float32)
    air_phase = rng.uniform(0.0, 2.0 * math.pi, n_air).astype(np.float32)
    air_spice = rng.random(n_air) < 0.22

    n_maw_dust = 260
    md_x = rng.normal(0.26, 0.04, n_maw_dust).astype(np.float32)
    md_y = rng.normal(0.50, 0.04, n_maw_dust).astype(np.float32)
    md_age = rng.uniform(0.0, 1.0, n_maw_dust).astype(np.float32)
    md_spice = rng.random(n_maw_dust) < 0.28

    n_ejecta = 2400
    ej_x = rng.uniform(0.0, 1.0, n_ejecta).astype(np.float32)
    ej_y = rng.uniform(0.60, 0.98, n_ejecta).astype(np.float32)
    ej_vx = rng.uniform(0.04, 0.16, n_ejecta).astype(np.float32)
    ej_vy = rng.uniform(0.01, 0.08, n_ejecta).astype(np.float32)
    ej_age = rng.uniform(0.0, 1.0, n_ejecta).astype(np.float32)
    ej_spice = rng.random(n_ejecta) < 0.22

    def _step_frame(frame_idx: int, dt: float, trail_buf: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        nonlocal plume_x, plume_y, plume_age, ej_x, ej_y, ej_vx, ej_vy, ej_age, air_x, air_y, md_x, md_y, md_age
        t_sec = frame_idx / float(config.fps)

        ss_lum = np.zeros((ss_h, ss_w), dtype=np.float32)
        ss_rgb = np.zeros((ss_h, ss_w, 3), dtype=np.float32)

        twinkle = 70.0 + 75.0 * np.sin(t_sec * 2.4 + star_phase)
        ss_lum[star_y, star_x] = np.maximum(ss_lum[star_y, star_x], twinkle)
        ss_rgb[star_y, star_x] = (210.0, 224.0, 245.0)

        _draw_twin_moons(ss_lum, ss_rgb, yy_ss, xx_ss, ss_w, ss_h, cell_aspect)

        bg_ridge = 0.62 + 0.05 * np.sin(x_norm_ss[0] * 3.1 + 1.8)
        bg_mask = y_norm_ss >= bg_ridge[None, :]
        bg_depth = np.clip((y_norm_ss - bg_ridge[None, :]) * 8.0, 0.0, 1.0)
        bg_flow = 5.0 * np.sin((x_norm_ss - t_sec * 0.035) * 34.0 + y_norm_ss * 14.0)
        ss_lum = np.where(bg_mask, np.maximum(ss_lum, 38.0 - bg_depth * 24.0 + bg_flow), ss_lum)
        ss_rgb[bg_mask] = (130.0, 68.0, 28.0)

        fg_ridge = _dune_ridge_y(x_norm_ss[0])
        _draw_cutout_sandworm(worm_cutout, ss_lum, ss_rgb, ss_w, ss_h, fg_ridge, t_sec)

        haze_band = np.exp(-((y_norm_ss - 0.62) / 0.08) ** 2) * (y_norm_ss < fg_ridge[None, :])
        haze_wave = 0.65 + 0.35 * np.sin((x_norm_ss - t_sec * 0.018) * 10.0 + y_norm_ss * 18.0)
        haze_lum = 28.0 * haze_band * haze_wave
        ss_lum = np.maximum(ss_lum, haze_lum)
        haze_mask = haze_lum > ss_lum - 1.0
        if np.any(haze_mask):
            ss_rgb[haze_mask] = ss_rgb[haze_mask] * 0.65 + np.array([215.0, 145.0, 78.0], dtype=np.float32) * 0.35

        ridge_slope = np.gradient(fg_ridge)
        lit_factor = np.clip(0.5 + 0.5 * np.tanh((-ridge_slope[None, :] - 0.0004) * 420.0), 0.0, 1.0)
        fg_mask = y_norm_ss >= fg_ridge[None, :]
        dist_from_crest = y_norm_ss - fg_ridge[None, :]
        flow_x = x_norm_ss - t_sec * 0.024
        contour_warp = 0.035 * np.sin(y_norm_ss * 14.0)
        ripple = 10.5 * np.sin((flow_x + contour_warp) * 58.0 + dist_from_crest * 24.0)
        grain_tex = 11.0 * np.sin(flow_x * 168.0 + y_norm_ss * 92.0) * np.cos(flow_x * 114.0 - y_norm_ss * 146.0)
        ripple_fade = np.exp(-np.maximum(0.0, dist_from_crest) * 3.4)
        crest_glow = 242.0 * np.exp(-np.maximum(0.0, dist_from_crest) * 62.0)
        lit_lum = np.clip(146.0 - dist_from_crest * 180.0 + (ripple + grain_tex) * ripple_fade, 24.0, 226.0)
        shad_lum = np.clip(40.0 - dist_from_crest * 65.0 + (ripple * 0.35 + grain_tex * 0.5) * ripple_fade, 10.0, 92.0)
        slope_lum = lit_lum * lit_factor + shad_lum * (1.0 - lit_factor)
        dune_lum = np.maximum(crest_glow, slope_lum)
        ss_lum = np.where(fg_mask, dune_lum, ss_lum)
        lit_rgb = np.array([246.0, 162.0, 64.0], dtype=np.float32)
        shad_rgb = np.array([134.0, 58.0, 22.0], dtype=np.float32)
        dune_rgb = np.broadcast_to(
            lit_rgb * lit_factor[:, :, None] + shad_rgb * (1.0 - lit_factor[:, :, None]),
            (ss_h, ss_w, 3),
        )
        ss_rgb[fg_mask] = dune_rgb[fg_mask]

        plume_age += dt / plume_life
        respawn_p = plume_age >= 1.0
        if np.any(respawn_p):
            n_rp = int(np.sum(respawn_p))
            plume_x[respawn_p] = rng.uniform(0.05, 0.92, n_rp).astype(np.float32)
            plume_y[respawn_p] = _dune_ridge_y(plume_x[respawn_p])
            plume_age[respawn_p] = 0.0
        wind_gust = 0.18 + 0.10 * np.sin(t_sec * 1.6 + plume_x * 6.0)
        plume_x += wind_gust * dt
        plume_y += (-0.075 * (1.0 - plume_age * 0.5) + 0.025 * np.sin(t_sec * 6.5 + plume_x * 18.0)) * dt
        px_i = np.rint(plume_x * (ss_w - 1)).astype(np.int32)
        py_i = np.rint(plume_y * (ss_h - 1)).astype(np.int32)
        ok_p = (px_i >= 1) & (px_i < ss_w) & (py_i >= 0) & (py_i < ss_h)
        if np.any(ok_p):
            fade_p = np.sin(np.clip(plume_age[ok_p], 0.0, 1.0) * math.pi)
            p_lum = 192.0 * fade_p
            px_v, py_v = px_i[ok_p], py_i[ok_p]
            sp_p = plume_spice[ok_p]
            np.maximum.at(ss_lum, (py_v, px_v), p_lum)
            np.maximum.at(ss_lum, (py_v, px_v - 1), p_lum * 0.62)
            ss_rgb[py_v[~sp_p], px_v[~sp_p]] = (255.0, 208.0, 124.0)
            ss_rgb[py_v[~sp_p], px_v[~sp_p] - 1] = (235.0, 178.0, 96.0)
            ss_rgb[py_v[sp_p], px_v[sp_p]] = (90.0, 228.0, 255.0)
            ss_rgb[py_v[sp_p], px_v[sp_p] - 1] = (70.0, 185.0, 225.0)

        ej_age += dt * 0.35
        respawn_e = (ej_age >= 1.0) | (ej_y > 1.01)
        if np.any(respawn_e):
            n_re = int(np.sum(respawn_e))
            ej_x[respawn_e] = rng.uniform(0.06, 0.94, n_re).astype(np.float32)
            ej_y[respawn_e] = _dune_ridge_y(ej_x[respawn_e]) + rng.uniform(0.0, 0.22, n_re).astype(np.float32)
            ej_vx[respawn_e] = rng.uniform(0.014, 0.038, n_re).astype(np.float32)
            ej_vy[respawn_e] = rng.uniform(0.012, 0.032, n_re).astype(np.float32)
            ej_age[respawn_e] = 0.0
        ej_vy += 0.008 * dt
        ej_x += ej_vx * dt
        ej_y += ej_vy * dt
        ex_i = np.rint(ej_x * (ss_w - 1)).astype(np.int32)
        ey_i = np.rint(ej_y * (ss_h - 1)).astype(np.int32)
        ok_e = (ex_i >= 0) & (ex_i < ss_w) & (ey_i >= 0) & (ey_i < ss_h)
        if np.any(ok_e):
            fade_e = np.sin(np.clip(ej_age[ok_e], 0.0, 1.0) * math.pi)
            e_lum = 195.0 * fade_e
            np.maximum.at(ss_lum, (ey_i[ok_e], ex_i[ok_e]), e_lum)
            sp_e = ej_spice[ok_e]
            ss_rgb[ey_i[ok_e][~sp_e], ex_i[ok_e][~sp_e]] = (255.0, 198.0, 104.0)
            ss_rgb[ey_i[ok_e][sp_e], ex_i[ok_e][sp_e]] = (85.0, 222.0, 255.0)

        air_x = (air_x + (air_vx + 0.04 * np.sin(t_sec * 1.4 + air_phase)) * dt) % 1.0
        air_y = (air_y + (-0.012 + 0.024 * np.sin(t_sec * 2.2 + air_phase + air_x * 5.0)) * dt) % 0.74
        ax_i = np.rint(air_x * (ss_w - 1)).astype(np.int32)
        ay_i = np.rint(air_y * (ss_h - 1)).astype(np.int32)
        ok_a = (ax_i >= 0) & (ax_i < ss_w) & (ay_i >= 0) & (ay_i < ss_h)
        if np.any(ok_a):
            a_lum = 110.0 + 95.0 * np.sin(t_sec * 3.8 + air_phase[ok_a])
            np.maximum.at(ss_lum, (ay_i[ok_a], ax_i[ok_a]), a_lum)
            sp_a = air_spice[ok_a]
            ss_rgb[ay_i[ok_a][~sp_a], ax_i[ok_a][~sp_a]] = (248.0, 194.0, 114.0)
            ss_rgb[ay_i[ok_a][sp_a], ax_i[ok_a][sp_a]] = (85.0, 222.0, 255.0)

        md_age += dt * 0.65
        respawn_m = md_age >= 1.0
        if np.any(respawn_m):
            n_rm = int(np.sum(respawn_m))
            md_x[respawn_m] = rng.normal(0.26, 0.035, n_rm).astype(np.float32)
            md_y[respawn_m] = rng.normal(0.50, 0.035, n_rm).astype(np.float32)
            md_age[respawn_m] = 0.0
        md_x += (0.09 + 0.03 * np.sin(t_sec * 3.0 + md_y * 12.0)) * dt
        md_y += (-0.018 + 0.015 * np.cos(t_sec * 4.0 + md_x * 10.0)) * dt
        mx_i = np.rint(md_x * (ss_w - 1)).astype(np.int32)
        my_i = np.rint(md_y * (ss_h - 1)).astype(np.int32)
        ok_m = (mx_i >= 0) & (mx_i < ss_w) & (my_i >= 0) & (my_i < ss_h)
        if np.any(ok_m):
            m_lum = 145.0 * np.sin(np.clip(md_age[ok_m], 0.0, 1.0) * math.pi)
            np.maximum.at(ss_lum, (my_i[ok_m], mx_i[ok_m]), m_lum)
            sp_m = md_spice[ok_m]
            ss_rgb[my_i[ok_m][~sp_m], mx_i[ok_m][~sp_m]] = (242.0, 186.0, 108.0)
            ss_rgb[my_i[ok_m][sp_m], mx_i[ok_m][sp_m]] = (85.0, 222.0, 255.0)

        _draw_fremen_and_ornithopter(ss_lum, ss_rgb, ss_w, ss_h, cell_aspect, t_sec, config.duration)

        grid_lum = ss_lum.reshape(rows, 2, config.cols, 2).mean(axis=(1, 3))
        grid_rgb = ss_rgb.reshape(rows, 2, config.cols, 2, 3).mean(axis=(1, 3))
        dither_lum = np.clip(grid_lum + (bayer_cell - 0.5) * (255.0 * config.dither), 0.0, 255.0)

        if config.detail == "dots":
            norm = np.clip((dither_lum - 6.0) / 249.0, 0.0, 1.0)
            dot_amp = np.where(dither_lum <= 6.0, 0.0, norm)
            cell_rgb = np.clip(grid_rgb * (0.25 + 0.95 * dot_amp[:, :, None]), 0.0, 255.0)
            tiles = (dot_mask[None, None, :, :, None] * cell_rgb[:, :, None, None, :]).astype(np.uint8)
            rendered = tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)
        else:
            norm = np.clip((dither_lum - 8.0) / 247.0, 0.0, 1.0)
            indices = np.where(
                dither_lum <= 8.0,
                0,
                np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1),
            )
            if config.detail == "pools":
                indices = _apply_pool_shimmer(indices, grid_lum, yy_g, xx_g, frame_idx, n_levels, pool_bounds)
            indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)
            cell_rgb_u16 = np.clip(grid_rgb * 1.12, 0.0, 255.0).astype(np.uint16)
            glyph_masks = mask_atlas[indices][:, :, :, :, None].astype(np.uint16)
            tiles = ((glyph_masks * cell_rgb_u16[:, :, None, None, :]) >> 8).astype(np.uint8)
            rendered = tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

        if config.trail > 0.0:
            cur_f = rendered.astype(np.float32)
            if trail_buf is None:
                trail_buf = cur_f
            else:
                np.maximum(trail_buf * config.trail, cur_f, out=trail_buf)
            rendered = np.clip(trail_buf, 0.0, 255.0).astype(np.uint8)
        if config.bloom > 0.0:
            rendered = _apply_bloom(rendered, config.bloom)
        return rendered, trail_buf

    if preview_path is not None:
        preview_idx = int(round(config.fps * min(config.duration * 0.35, 4.2)))
        dt = 1.0 / float(config.fps)
        trail_buf: np.ndarray | None = None
        rendered = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        for idx in range(preview_idx + 1):
            rendered, trail_buf = _step_frame(idx, dt, trail_buf)
        canvas = np.zeros((config.height, config.width, 3), dtype=np.uint8)
        canvas[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas).save(preview_path, optimize=True)
        return preview_path

    output_video.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        ffmpeg_log = tmp_path / "ffmpeg.log"
        audio_wav = _generate_arrakis_audio(tmp_path / "arrakis.wav", duration=config.duration)
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{config.width}x{config.height}", "-pix_fmt", "rgb24",
            "-r", str(config.fps), "-i", "-",
            "-i", str(audio_wav),
            "-c:v", "libx264", "-preset", config.preset, "-crf", str(config.crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(output_video),
        ]
        log_fh = ffmpeg_log.open("wb")
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=log_fh)
        assert proc.stdin is not None

        total_frames = int(round(config.duration * config.fps))
        trail_buf = None
        frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)
        dt = 1.0 / float(config.fps)

        try:
            for frame_idx in range(total_frames):
                if frame_idx % 60 == 0 or frame_idx == total_frames - 1:
                    print(f"Rendering frame {frame_idx + 1}/{total_frames}", flush=True)
                rendered, trail_buf = _step_frame(frame_idx, dt, trail_buf)
                frame_rgb.fill(0)
                frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered
                proc.stdin.write(frame_rgb.tobytes())

            proc.stdin.close()
            ret = proc.wait()
            log_fh.close()
            if ret != 0:
                stderr_out = ffmpeg_log.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"FFmpeg error (code {ret}): {stderr_out}")
        except Exception:
            proc.kill()
            log_fh.close()
            raise

    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 1080x1152 Dune Arrakis ASCII/Dots video.")
    parser.add_argument("--output", type=Path, default=Path("dune_arrakis.mp4"))
    parser.add_argument("--preview", type=Path, default=None, help="Render a single PNG preview frame and exit.")
    parser.add_argument("--detail", choices=("dots", "pools", "detailed"), default="dots")
    parser.add_argument("--cols", type=int, default=216)
    parser.add_argument("--duration", type=float, default=14.0)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()

    cfg = DuneConfig(detail=args.detail, cols=args.cols, duration=args.duration, fps=args.fps)
    out = render_dune_arrakis_video(args.output, cfg, preview_path=args.preview)
    print(f"Created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
