"""Standalone 60 FPS detailed-mode (70-char + Sobel edge) Hollow Knight: City of Tears ASCII animation."""

from __future__ import annotations

import argparse
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ascii_animator import (
    DETAILED_CHARS,
    EDGE_CHARS,
    _apply_bloom,
    _apply_edge_chars,
    _bilinear_warp,
    _build_glyph_mask_atlas,
    find_monospace_font,
)

ROOT = Path(__file__).resolve().parent
HK_REF = ROOT / "assets" / "hollow_knight_ref.png"


def _build_tileable_fbm(size: int = 256, seed: int = 108) -> np.ndarray:
    """Pre-compute seamless tileable FBM noise for City of Tears rain mist."""
    rng = np.random.default_rng(seed)
    n1 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=11.0, mode="wrap")
    n2 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=5.0, mode="wrap")
    n3 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=2.2, mode="wrap")
    fbm = 0.55 * (n1 / max(1e-6, n1.std())) + 0.30 * (n2 / max(1e-6, n2.std())) + 0.15 * (n3 / max(1e-6, n3.std()))
    fbm = (fbm - fbm.min()) / max(1e-6, fbm.max() - fbm.min())
    return fbm.astype(np.float32)


FBM_TEX = _build_tileable_fbm(256, seed=108)


@dataclass(frozen=True)
class HollowKnightConfig:
    """Configuration for standalone 1080x1152 60 FPS Hollow Knight ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 216
    trail: float = 0.12
    bloom: float = 0.22
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _generate_rain_audio(wav_path: Path, duration: float = 15.0, sr: int = 44100) -> Path:
    """Synthesize City of Tears rain ambience with smooth fade-in and fade-out."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    fade_env = np.minimum(1.0, t / 0.35) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 2.2))

    rng = np.random.default_rng(2017)
    w = rng.normal(0.0, 1.0, n).astype(np.float32)
    rain_bed = np.zeros(n, dtype=np.float32)
    acc = 0.0
    for i in range(n):
        acc = acc * 0.94 + w[i] * 0.06
        rain_bed[i] = acc
    rain_bed /= max(1e-6, float(np.max(np.abs(rain_bed))))

    stereo = np.clip(np.stack([rain_bed * 0.22 * fade_env, rain_bed * 0.22 * fade_env], axis=1), -0.95, 0.95)
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return wav_path


def _focus_envelope(t_sec: float, duration: float) -> tuple[float, float, float]:
    """Return (soul_intensity [0..1], aura_breath [0..1], master_fade [0..1])."""
    breath = 0.35 + 0.30 * math.sin(t_sec * 1.7 - 0.6)
    for bt in (3.70, 7.80):
        if bt - 0.4 <= t_sec < bt + 1.8:
            u = (t_sec - (bt - 0.4)) / 2.2
            breath = max(breath, 0.35 + 0.65 * (math.sin(u * math.pi) ** 1.4))

    if t_sec < 3.2:
        soul = 0.25 + 0.18 * _smoothstep(t_sec / 3.2)
    elif t_sec < 3.7:
        soul = 0.20 + 0.10 * _smoothstep((t_sec - 3.2) / 0.5)
    elif t_sec < 12.2:
        soul = 0.62 + 0.38 * _smoothstep((t_sec - 3.7) / 1.6)
    else:
        soul = max(0.08, 1.0 - _smoothstep((t_sec - 12.2) / max(0.1, duration - 12.2)))

    master_fade = 1.0 if t_sec < 12.6 else 1.0 - _smoothstep((t_sec - 12.6) / max(0.1, duration - 12.6))
    return soul, breath, master_fade


def _city_of_tears_and_siblings(
    u_src: np.ndarray,
    v_src: np.ndarray,
    un: np.ndarray,
    vn: np.ndarray,
    rows: int,
    cols: int,
    t_sec: float,
    duration: float,
    soul: float,
    aura: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render City of Tears rain, cobblestone splashes, Lumafly lantern glow & Sibling shades."""
    cx, cy = 0.50, 0.58
    dist = np.hypot(u_src - cx, v_src - cy)

    sz = FBM_TEX.shape[0]
    wx = ((un * 1.4 + t_sec * 0.03) * sz) % sz
    wy = ((vn * 1.4 + t_sec * 0.16) * sz) % sz
    warp = _bilinear_warp(FBM_TEX, wx, wy) - 0.5
    fx = ((un * 2.4 + warp * 0.25) * sz) % sz
    fy = ((vn * 2.0 + t_sec * 0.28) * sz) % sz
    fbm = _bilinear_warp(FBM_TEX, fx, fy)

    bg_mist = (0.05 + 0.04 * np.clip(1.0 - vn, 0.0, 1.0)) * (0.45 + 0.55 * fbm)

    l_dist = np.hypot(u_src - 0.34, v_src - 0.50)
    lantern_glow = np.exp(-((l_dist / 0.16) ** 2)) * (0.32 + 0.18 * aura)

    rain_u = (un * 72.0 + vn * 8.0 + t_sec * 0.4) % 1.0
    rain_v = (vn * 10.0 - t_sec * 6.8 + np.sin(un * 47.0) * 0.35) % 1.0
    rain_streak = np.exp(-(((rain_u - 0.5) / 0.048) ** 2)) * np.exp(-(((rain_v - 0.5) / 0.25) ** 2))
    rain_mask = np.clip((vn - 0.06) / 0.12, 0.0, 1.0) * (0.50 + 0.50 * fbm)
    rain = rain_streak * rain_mask * 0.48

    splash = np.zeros_like(dist)
    for k in range(18):
        su = 0.08 + ((k * 0.173) % 0.84)
        sv = 0.86 + ((k * 0.079) % 0.11)
        phase = (t_sec * 2.4 + k * 0.37) % 1.0
        sd = np.hypot(un - su, (vn - sv) * 2.2)
        sr_ring = phase * 0.032
        splash += np.exp(-(((sd - sr_ring) / 0.005) ** 2)) * (1.0 - phase) * 0.55

    shade_glow = np.zeros_like(dist)
    shade_rim = np.zeros_like(dist)
    shade_wisp = np.zeros_like(dist)
    siblings = (
        (0.79, 0.042, 0.2, 1.15),
        (0.24, 0.046, 1.6, 1.02),
        (0.65, 0.038, 3.0, 0.94),
    )
    for k, (sx_base, speed, delay, scale) in enumerate(siblings):
        if t_sec < delay:
            continue
        life = ((t_sec - delay) * speed * 1.9) % 1.0
        fade_s = math.sin(life * math.pi) * min(1.0, (t_sec - delay) / 1.0)
        sx = sx_base + 0.018 * math.sin(t_sec * 1.0 + k * 2.1)
        sy = 0.44 - life * 0.25

        du = (un - sx) / scale
        dv = (vn - sy) / scale
        head_r = np.hypot(du * 1.05, dv * 1.35)
        head_rim = np.exp(-(((head_r - 0.030) / 0.0065) ** 2))
        head_body = np.exp(-((head_r / 0.032) ** 2))

        horn_v = np.clip((-dv - 0.012) / 0.034, 0.0, 1.0)
        horn_mask = (dv < -0.010) & (dv > -0.048)
        horn_off = 0.024 - 0.008 * np.sin(horn_v * math.pi * 0.85)
        hl = np.where(horn_mask, np.exp(-(((du + horn_off) / 0.0055) ** 2)), 0.0)
        hr = np.where(horn_mask, np.exp(-(((du - horn_off) / 0.0055) ** 2)), 0.0)

        e1 = np.exp(-((np.hypot((du + 0.011) * 1.2, (dv - 0.002) * 1.0) / 0.0058) ** 2))
        e2 = np.exp(-((np.hypot((du - 0.011) * 1.2, (dv - 0.002) * 1.0) / 0.0058) ** 2))

        t_mask = (dv > 0.018) & (dv < 0.095)
        t_sway = 0.008 * np.sin(dv * 70.0 - t_sec * 3.2 + k)
        tend = np.where(
            t_mask,
            np.exp(-(((du - t_sway) / 0.020) ** 2)) * np.clip(1.0 - (dv - 0.018) / 0.080, 0.0, 1.0),
            0.0,
        )

        shade_rim += (head_rim + hl + hr) * fade_s * 0.82
        shade_glow += (e1 + e2) * fade_s * 1.0
        shade_wisp += (head_body * 0.45 + tend * 0.65) * fade_s

    rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    cool_tot = np.clip(bg_mist + rain + splash, 0.0, 1.0)
    rgb[:, :, 0] = np.clip(cool_tot * 95.0 + shade_wisp * 95.0 + shade_rim * 185.0 + shade_glow * 245.0, 0.0, 255.0)
    rgb[:, :, 1] = np.clip(cool_tot * 148.0 + shade_wisp * 115.0 + shade_rim * 215.0 + shade_glow * 250.0, 0.0, 255.0)
    rgb[:, :, 2] = np.clip(cool_tot * 210.0 + shade_wisp * 205.0 + shade_rim * 255.0 + shade_glow * 255.0, 0.0, 255.0)

    phase_base = t_sec / duration
    for k in range(28):
        speed = 0.75 + (k % 3) * 0.35
        life = (phase_base * speed + k * 0.217) % 1.0
        mu = 0.12 + ((k * 0.137) % 0.76) + 0.025 * math.sin(t_sec * 1.2 + k)
        mv = 0.84 - life * 0.68
        c = int(round(mu * (cols - 1)))
        r = int(round(mv * (rows - 1)))
        if 1 <= r < rows - 1 and 1 <= c < cols - 1:
            br = math.sin(life * math.pi) * (0.45 + 0.35 * soul)
            rgb[r, c, 0] = max(rgb[r, c, 0], min(255.0, 235.0 * br))
            rgb[r, c, 1] = max(rgb[r, c, 1], min(255.0, 215.0 * br))
            rgb[r, c, 2] = max(rgb[r, c, 2], min(255.0, 175.0 * br))

    lantern_rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    lantern_rgb[:, :, 0] = lantern_glow * 255.0
    lantern_rgb[:, :, 1] = lantern_glow * 185.0
    lantern_rgb[:, :, 2] = lantern_glow * 70.0
    return rgb, lantern_rgb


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
    """Composite The Knight + City of Tears rain + Sibling shades into detailed Sobel ASCII."""
    src_h, src_w, _ = src_arr.shape
    soul, aura, master_fade = _focus_envelope(t_sec, duration)

    zoom = 1.36 + 0.06 * math.sin(math.pi * min(1.0, t_sec / duration))
    view_w = src_w / zoom
    view_h = min(float(src_h), view_w * (1152.0 / 1080.0))
    x0 = (src_w - view_w) * 0.56
    y0 = (src_h - view_h) * 0.82

    xs = np.linspace(x0, x0 + view_w - 1.0, cols, dtype=np.float32)
    ys = np.linspace(y0, y0 + view_h - 1.0, rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    base_rgb = np.stack([_bilinear_warp(src_arr[:, :, c], gx, gy) for c in range(3)], axis=2)

    un = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    vn = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]
    u_src = gx / float(src_w)
    v_src = gy / float(src_h)

    gamma_base = np.power(np.clip(base_rgb / 255.0, 0.0, 1.0), 0.78) * 255.0
    lit_gain = 1.24 + 0.12 * soul + 0.06 * aura
    lit_base = np.clip(gamma_base * lit_gain, 0.0, 255.0)
    base_lum = 0.299 * lit_base[:, :, 0] + 0.587 * lit_base[:, :, 1] + 0.114 * lit_base[:, :, 2]
    fg_mask = np.clip(1.0 - (base_lum - 32.0) / 56.0, 0.12, 1.0)[:, :, None]

    fx_rgb, lantern_rgb = _city_of_tears_and_siblings(u_src, v_src, un, vn, rows, cols, t_sec, duration, soul, aura)
    edge_x = np.clip(1.0 - np.power(np.abs(un - 0.5) / 0.52, 3.8), 0.22, 1.0)
    edge_y = np.clip(1.0 - np.power(np.maximum(0.0, 0.15 - vn) / 0.15, 1.8), 0.08, 1.0)
    vignette = (edge_x * edge_y)[:, :, None]

    comp_rgb = np.clip(
        (lit_base + fx_rgb * fg_mask + lantern_rgb * 0.55) * vignette * master_fade,
        0.0,
        255.0,
    ).astype(np.float32)

    grid_lum = (0.299 * comp_rgb[:, :, 0] + 0.587 * comp_rgb[:, :, 1] + 0.114 * comp_rgb[:, :, 2]).astype(np.float32)
    if trail_buf is not None:
        grid_lum = np.maximum(grid_lum, trail_buf * trail_decay * master_fade)
    next_trail = grid_lum.copy()

    indices = np.where(
        grid_lum <= 6.0,
        0,
        np.clip((grid_lum / 255.0 * (n_levels - 1)).astype(np.int32), 1, n_levels - 1),
    )
    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels, edge_threshold=22.0)

    cell_rgb = np.clip(comp_rgb, 0, 255).astype(np.uint8)
    glyph_masks = atlas[indices].astype(np.float32) / 255.0
    tiles = (cell_rgb[:, :, None, None, :] * glyph_masks[:, :, :, :, None]).astype(np.uint8)
    cell_h, cell_w = atlas.shape[1], atlas.shape[2]
    frame = tiles.transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)

    canvas = np.zeros((1152, 1080, 3), dtype=np.uint8)
    hh = min(1152, frame.shape[0])
    ww = min(1080, frame.shape[1])
    canvas[:hh, :ww] = frame[:hh, :ww]
    canvas = _apply_bloom(canvas, strength=(0.22 + 0.06 * soul) * master_fade)
    return canvas, next_trail


def render_video(cfg: HollowKnightConfig, out_path: Path, preview_only: bool = False) -> Path:
    """Render standalone 1080x1152 60 FPS Hollow Knight City of Tears ASCII video."""
    font_bold = find_monospace_font(ROOT, bold=True)
    with Image.open(HK_REF) as im:
        src_arr = np.asarray(im.convert("RGB"), dtype=np.float32)

    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    cell_w = max(3, cfg.width // cfg.cols)
    cell_h = 8
    rows = cfg.height // cell_h
    atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    if preview_only:
        frame_rgb, _ = _build_frame(src_arr, 4.5, cfg.duration, cfg.cols, rows, atlas, len(DETAILED_CHARS), None, cfg.trail)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame_rgb).save(out_path)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out_path.with_suffix(".wav")
    _generate_rain_audio(wav_path, duration=cfg.duration)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{cfg.width}x{cfg.height}", "-pix_fmt", "rgb24", "-r", str(cfg.fps),
        "-i", "-", "-i", str(wav_path),
        "-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    n_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    for f_idx in range(n_frames):
        t_sec = f_idx / cfg.fps
        frame_rgb, trail_buf = _build_frame(
            src_arr, t_sec, cfg.duration, cfg.cols, rows, atlas, len(DETAILED_CHARS), trail_buf, cfg.trail
        )
        proc.stdin.write(frame_rgb.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render standalone 1080x1152 60 FPS Hollow Knight City of Tears ASCII video.")
    parser.add_argument("--out", type=Path, default=Path("output/hollow_knight_city_of_tears.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--preview", action="store_true", help="Render single preview PNG instead of video.")
    args = parser.parse_args()

    cfg = HollowKnightConfig(duration=args.duration, fps=args.fps)
    out = ROOT / args.out
    res = render_video(cfg, out, preview_only=args.preview)
    print(f"Created: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
