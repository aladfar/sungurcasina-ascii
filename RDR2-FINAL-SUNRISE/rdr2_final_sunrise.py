"""Standalone 60 FPS detailed-mode (70-char + Sobel edge) Red Dead Redemption II: Final Sunrise ASCII animation."""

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
RDR2_REF = ROOT / "assets" / "rdr2_final_sunrise_ref.png"


def _build_tileable_fbm(size: int = 256, seed: int = 1899) -> np.ndarray:
    """Pre-compute seamless tileable FBM noise for mountain valley mist."""
    rng = np.random.default_rng(seed)
    n1 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=12.0, mode="wrap")
    n2 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=5.0, mode="wrap")
    n3 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=2.2, mode="wrap")
    fbm = 0.55 * (n1 / max(1e-6, n1.std())) + 0.30 * (n2 / max(1e-6, n2.std())) + 0.15 * (n3 / max(1e-6, n3.std()))
    fbm = (fbm - fbm.min()) / max(1e-6, fbm.max() - fbm.min())
    return fbm.astype(np.float32)


FBM_TEX = _build_tileable_fbm(256, seed=1899)


@dataclass(frozen=True)
class RDR2Config:
    """Configuration for standalone 1080x1152 60 FPS RDR2 Final Sunrise ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 16.0
    cols: int = 216
    trail: float = 0.22
    bloom: float = 0.38
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _generate_acoustic_audio(wav_path: Path, duration: float = 16.0, sr: int = 44100) -> Path:
    """Synthesize warm acoustic sunrise guitar arpeggio with smooth fade-in and fade-out."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    fade_env = np.minimum(1.0, t / 0.40) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 2.2))

    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    notes = (
        (0.2, 146.83, 2.5), (1.0, 220.00, 2.5), (1.8, 293.66, 2.5), (2.6, 369.99, 2.5),
        (3.6, 196.00, 2.8), (4.4, 246.94, 2.5), (5.2, 293.66, 2.5), (6.0, 392.00, 2.5),
        (7.0, 146.83, 2.8), (7.8, 220.00, 2.6), (8.6, 293.66, 2.6), (9.4, 329.63, 2.6),
        (10.4, 196.00, 3.0), (11.3, 246.94, 2.8), (12.2, 293.66, 3.2),
    )
    for st, freq, dur_n in notes:
        i0 = int(round(st * sr))
        cn = min(int(round(dur_n * sr)), n - i0)
        if cn <= 0:
            continue
        ct = np.arange(cn, dtype=np.float32) / sr
        tone = (0.70 * np.sin(2.0 * math.pi * freq * ct) + 0.22 * np.sin(4.0 * math.pi * freq * ct))
        tone *= np.minimum(1.0, ct / 0.025) * np.exp(-ct * 1.35) * 0.16
        left[i0 : i0 + cn] += tone * 0.94
        right[i0 : i0 + cn] += tone * 0.98

    left *= fade_env
    right *= fade_env
    stereo = np.clip(np.stack([left, right], axis=1), -0.95, 0.95)
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return wav_path


def _sunrise_envelope(t_sec: float, duration: float) -> tuple[float, float, float]:
    """Return (sun_pulse [0..1], buck_aura [0..1], master_fade [0..1])."""
    base_warmth = 0.45 + 0.55 * _smoothstep(min(1.0, t_sec / 4.5))
    sun_pulse = base_warmth * (0.28 + 0.72 * (0.5 + 0.5 * math.sin(t_sec * 1.65 - 0.5)))
    buck_aura = 0.30 + 0.70 * (0.5 + 0.5 * math.sin(t_sec * 1.35 - 0.8))
    if t_sec >= 9.2:
        buck_aura = max(buck_aura, 0.65 + 0.35 * _smoothstep((t_sec - 9.2) / 2.5))
    master_fade = 1.0 if t_sec < 13.2 else 1.0 - _smoothstep((t_sec - 13.2) / max(0.1, duration - 13.2))
    return sun_pulse, buck_aura, master_fade


def _sunrise_and_mist_fx(
    u_src: np.ndarray,
    v_src: np.ndarray,
    un: np.ndarray,
    vn: np.ndarray,
    rows: int,
    cols: int,
    t_sec: float,
    duration: float,
    sun_pulse: float,
    buck_aura: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render pulsing sunrise core & god rays, valley mist, High Honor buck glow & dust motes."""
    sx, sy = 0.79, 0.45
    dx = u_src - sx
    dy = v_src - sy
    s_dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    sun_core = np.exp(-((s_dist / (0.12 + 0.08 * sun_pulse)) ** 2)) * (0.15 + 0.62 * sun_pulse)
    ray_pattern = 0.5 + 0.5 * np.sin(ang * 14.0 + t_sec * 0.35) * np.cos(ang * 7.0 - t_sec * 0.20)
    god_rays = np.exp(-((s_dist / 0.56) ** 2)) * np.power(ray_pattern, 2.2) * (0.18 + 0.58 * sun_pulse)

    sz = FBM_TEX.shape[0]
    wx = ((un * 1.5 + t_sec * 0.04) * sz) % sz
    wy = ((vn * 1.4 + t_sec * 0.01) * sz) % sz
    fbm = _bilinear_warp(FBM_TEX, wx, wy)
    valley_band = np.exp(-(((v_src - 0.56) / 0.14) ** 2))
    mist = valley_band * fbm * (0.16 + 0.24 * sun_pulse)

    b_dist = np.hypot(u_src - 0.78, v_src - 0.56)
    buck_glow = np.exp(-((b_dist / 0.095) ** 2)) * (0.22 + 0.40 * buck_aura)

    rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    gold_tot = np.clip(sun_core + god_rays + buck_glow + mist * 0.70, 0.0, 1.35)
    rgb[:, :, 0] = np.clip(gold_tot * 255.0, 0.0, 255.0)
    rgb[:, :, 1] = np.clip(gold_tot * 188.0 + sun_core * 40.0 + mist * 30.0, 0.0, 255.0)
    rgb[:, :, 2] = np.clip(gold_tot * 82.0 + sun_core * 35.0 + mist * 40.0, 0.0, 255.0)

    phase_base = t_sec / duration
    for k in range(44):
        speed = 0.65 + (k % 4) * 0.25
        life = (phase_base * speed + k * 0.193) % 1.0
        mu = 0.16 + ((k * 0.143) % 0.74) + 0.025 * math.sin(t_sec * 0.9 + k)
        mv = 0.85 - life * 0.55
        c = int(round(mu * (cols - 1)))
        r = int(round(mv * (rows - 1)))
        if 1 <= r < rows - 1 and 1 <= c < cols - 1:
            br = math.sin(life * math.pi) * (0.40 + 0.50 * sun_pulse)
            rgb[r, c, 0] = max(rgb[r, c, 0], min(255.0, 255.0 * br))
            rgb[r, c, 1] = max(rgb[r, c, 1], min(255.0, 210.0 * br))
            rgb[r, c, 2] = max(rgb[r, c, 2], min(255.0, 115.0 * br))

    return rgb, np.clip(mist * 0.25, 0.0, 0.25)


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
    """Composite Arthur Morgan + pulsing sunrise + final zoom onto the High Honor buck."""
    src_h, src_w, _ = src_arr.shape
    sun_pulse, buck_aura, master_fade = _sunrise_envelope(t_sec, duration)

    if t_sec < 9.2:
        zoom = 1.03 + 0.07 * _smoothstep(t_sec / 9.2)
        cx_src, cy_src = 0.50, 0.54
    else:
        u_zoom = _smoothstep((t_sec - 9.2) / 5.4)
        zoom = 1.10 + 1.38 * u_zoom
        cx_src = 0.50 + 0.26 * u_zoom
        cy_src = 0.54 + 0.01 * u_zoom

    view_w = src_w / zoom
    view_h = min(float(src_h), view_w * (1152.0 / 1080.0))
    x0 = max(0.0, min(src_w - view_w, cx_src * src_w - view_w * 0.5))
    y0 = max(0.0, min(src_h - view_h, cy_src * src_h - view_h * 0.5))

    xs = np.linspace(x0, x0 + view_w - 1.0, cols, dtype=np.float32)
    ys = np.linspace(y0, y0 + view_h - 1.0, rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    base_rgb = np.stack([_bilinear_warp(src_arr[:, :, c], gx, gy) for c in range(3)], axis=2)

    un = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    vn = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]
    u_src = gx / float(src_w)
    v_src = gy / float(src_h)

    gamma_base = np.power(np.clip(base_rgb / 255.0, 0.0, 1.0), 0.78) * 255.0
    lit_base = np.clip(gamma_base * (1.06 + 0.24 * sun_pulse), 0.0, 255.0)
    base_lum = 0.299 * lit_base[:, :, 0] + 0.587 * lit_base[:, :, 1] + 0.114 * lit_base[:, :, 2]
    fg_mask = np.clip(1.0 - (base_lum - 36.0) / 68.0, 0.22, 1.0)[:, :, None]

    fx_rgb, mist_alpha = _sunrise_and_mist_fx(u_src, v_src, un, vn, rows, cols, t_sec, duration, sun_pulse, buck_aura)
    edge_x = np.clip(1.0 - np.power(np.abs(un - 0.5) / 0.52, 4.0), 0.22, 1.0)
    edge_y = np.clip(1.0 - np.power(np.maximum(0.0, 0.14 - vn) / 0.14, 1.8), 0.10, 1.0)
    vignette = (edge_x * edge_y)[:, :, None]

    comp_rgb = np.clip(
        (lit_base * (1.0 - mist_alpha[:, :, None] * 0.20) + fx_rgb * fg_mask) * vignette * master_fade,
        0.0,
        255.0,
    ).astype(np.float32)

    grid_lum = (0.299 * comp_rgb[:, :, 0] + 0.587 * comp_rgb[:, :, 1] + 0.114 * comp_rgb[:, :, 2]).astype(np.float32)
    if trail_buf is not None:
        grid_lum = np.maximum(grid_lum, trail_buf * trail_decay * master_fade)
    next_trail = grid_lum.copy()

    indices = np.where(grid_lum <= 6.0, 0, np.clip((grid_lum / 255.0 * (n_levels - 1)).astype(np.int32), 1, n_levels - 1))
    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels, edge_threshold=24.0)

    cell_rgb = np.clip(comp_rgb, 0, 255).astype(np.uint8)
    glyph_masks = atlas[indices].astype(np.float32) / 255.0
    tiles = (cell_rgb[:, :, None, None, :] * glyph_masks[:, :, :, :, None]).astype(np.uint8)
    cell_h, cell_w = atlas.shape[1], atlas.shape[2]
    frame = tiles.transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)

    canvas = np.zeros((1152, 1080, 3), dtype=np.uint8)
    hh, ww = min(1152, frame.shape[0]), min(1080, frame.shape[1])
    canvas[:hh, :ww] = frame[:hh, :ww]
    canvas = _apply_bloom(canvas, strength=(0.24 + 0.28 * sun_pulse) * master_fade)
    return canvas, next_trail


def render_video(cfg: RDR2Config, out_path: Path, preview_only: bool = False) -> Path:
    """Render standalone 1080x1152 60 FPS RDR2 Final Sunrise ASCII video."""
    font_bold = find_monospace_font(ROOT, bold=True)
    with Image.open(RDR2_REF) as im:
        src_arr = np.asarray(im.convert("RGB"), dtype=np.float32)

    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    cell_w = max(3, cfg.width // cfg.cols)
    cell_h = 8
    rows = cfg.height // cell_h
    atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    if preview_only:
        frame_rgb, _ = _build_frame(src_arr, 6.5, cfg.duration, cfg.cols, rows, atlas, len(DETAILED_CHARS), None, cfg.trail)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame_rgb).save(out_path)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out_path.with_suffix(".wav")
    _generate_acoustic_audio(wav_path, duration=cfg.duration)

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
    parser = argparse.ArgumentParser(description="Render standalone 1080x1152 60 FPS RDR2 Final Sunrise ASCII video.")
    parser.add_argument("--out", type=Path, default=Path("output/rdr2_final_sunrise.mp4"))
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--preview", action="store_true", help="Render single preview PNG instead of video.")
    args = parser.parse_args()

    cfg = RDR2Config(duration=args.duration, fps=args.fps)
    out = ROOT / args.out
    res = render_video(cfg, out, preview_only=args.preview)
    print(f"Created: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
