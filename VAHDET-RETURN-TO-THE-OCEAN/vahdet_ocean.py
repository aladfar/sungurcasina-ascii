"""Standalone 60 FPS ASCII-in-motion renderer: Vahdet — Return to the Ocean (1080x1152)."""

from __future__ import annotations

import argparse
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ascii_animator import (
    CHAR_POOLS,
    PALETTES,
    _apply_bloom,
    _apply_edge_chars,
    _apply_pool_shimmer,
    _build_glyph_mask_atlas,
    find_monospace_font,
)


@dataclass(frozen=True)
class VahdetConfig:
    """Configuration for 1080x1152 standalone Vahdet ASCII-in-motion video."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 156
    palette: str = "sistine"
    dither: float = 0.05
    trail: float = 0.28
    bloom: float = 0.62
    audio: bool = True
    audio_file: Path | None = None
    audio_start: float = 0.0
    hud_brand: str = "sungurcasina"
    crf: int = 18
    preset: str = "medium"


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _extract_audio_energy(
    audio_path: Path,
    audio_start: float,
    duration: float,
    total_frames: int,
) -> np.ndarray:
    """Return smoothed per-frame [0..1] audio energy envelope for subtle glow breathing."""
    sr = 22050
    cmd = [
        "ffmpeg", "-ss", f"{audio_start:.3f}", "-t", f"{duration:.3f}",
        "-i", str(audio_path), "-f", "f32le", "-ac", "1", "-ar", str(sr),
        "-", "-loglevel", "error",
    ]
    raw = subprocess.check_output(cmd)
    y = np.frombuffer(raw, dtype=np.float32)
    expected = int(duration * sr)
    y = np.pad(y, (0, max(0, expected - len(y))))[:expected]
    spf = len(y) / max(1, total_frames)
    env = np.zeros(total_frames, dtype=np.float32)
    for f_i in range(total_frames):
        s0 = int(f_i * spf)
        s1 = max(s0 + 1, int((f_i + 1) * spf))
        seg = y[s0:s1]
        env[f_i] = float(np.sqrt(np.mean(seg * seg)))
    p95 = max(1e-5, float(np.percentile(env, 95)))
    norm = np.clip(env / p95, 0.0, 1.0)
    smoothed = np.zeros_like(norm)
    acc = float(norm[0]) if len(norm) > 0 else 0.0
    for i in range(len(norm)):
        acc = acc * 0.88 + float(norm[i]) * 0.12
        smoothed[i] = acc
    return smoothed


def _render_vahdet_frame(
    hi_h: int,
    hi_w: int,
    cell_aspect: float,
    particles: dict[str, np.ndarray],
    t_norm: float,
    audio_level: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Vahdet: A luminous soul-drop descends into a 3D perspective ocean and awakens eternity."""
    canvas_rgb = np.zeros((hi_h, hi_w, 3), dtype=np.float32)
    canvas_lum = np.zeros((hi_h, hi_w), dtype=np.float32)
    yy, xx = np.mgrid[0:hi_h, 0:hi_w].astype(np.float32)

    horizon_y = hi_h * 0.65
    cx = hi_w * 0.5
    impact_t = 0.38
    glow_breath = 0.92 + 0.16 * audio_level
    master_fade = _smoothstep(0.0, 0.06, t_norm) * (1.0 - _smoothstep(0.93, 1.0, t_norm))

    # 0. Starry night sky + diagonal Milky Way band
    union_glow = _smoothstep(impact_t, impact_t + 0.45, t_norm)
    in_sky = yy < horizon_y
    mw_dist = ((yy - horizon_y * 0.42) / max(1.0, hi_h * 0.22)) - ((xx - cx) / max(1.0, hi_w * 0.75)) * 0.55
    milky_way = np.where(in_sky, np.exp(-(mw_dist * mw_dist) * 2.2) * (0.04 + 0.14 * union_glow) * glow_breath, 0.0)
    canvas_rgb[:, :, 0] += 135.0 * milky_way
    canvas_rgb[:, :, 1] += 175.0 * milky_way
    canvas_rgb[:, :, 2] += 235.0 * milky_way
    canvas_lum = np.clip(canvas_lum + milky_way * 140.0, 0.0, 255.0)

    n_sky = 150
    for i in range(n_sky):
        sx = int(round(particles["x"][i] * (hi_w - 6) + 3))
        sy = int(round(particles["phase"][i] * (horizon_y - 10) + 5))
        tw = 0.45 + 0.55 * math.sin(t_norm * 4.5 + i * 1.7)
        amp = (0.30 + 0.58 * union_glow) * tw
        canvas_lum[sy, sx] = max(canvas_lum[sy, sx], 145.0 * amp)
        canvas_rgb[sy, sx, 0] += 210.0 * amp
        canvas_rgb[sy, sx, 1] += 230.0 * amp
        canvas_rgb[sy, sx, 2] += 255.0 * amp
        if i % 24 == 0 and union_glow > 0.15:
            glint = amp * 0.55
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                canvas_lum[sy + oy, sx + ox] = max(canvas_lum[sy + oy, sx + ox], 115.0 * glint)
                canvas_rgb[sy + oy, sx + ox, 0] += 255.0 * glint
                canvas_rgb[sy + oy, sx + ox, 1] += 235.0 * glint
                canvas_rgb[sy + oy, sx + ox, 2] += 200.0 * glint

    # 1. Realistic 3D perspective ocean
    in_ocean = yy >= horizon_y
    dy_ocean = np.maximum(0.0, yy - horizon_y) / max(1.0, hi_h - horizon_y)
    z_persp = 1.0 / (0.065 + dy_ocean)
    x_persp = ((xx - cx) / max(1.0, float(hi_w))) * (0.45 + 1.15 * dy_ocean) * 18.0
    w1 = np.sin(z_persp * 1.45 - t_norm * 5.2 + np.sin(x_persp * 0.65 + t_norm * 1.4) * 1.1)
    w2 = np.sin(z_persp * 2.35 + x_persp * 0.45 - t_norm * 3.6)
    w3 = np.cos(z_persp * 0.85 - x_persp * 0.55 + t_norm * 2.2)
    crest = np.power(np.clip(0.38 * w1 + 0.34 * w2 + 0.28 * w3, 0.0, 1.0), 2.2)
    ocean_glow = np.where(in_ocean, (0.06 + 0.38 * crest * glow_breath) * np.exp(-dy_ocean * 0.85), 0.0)

    # Mirrored teardrop rising in the water to meet the drop
    if t_norm < impact_t + 0.045:
        dt = min(1.0, t_norm / impact_t)
        refl_fade = _smoothstep(0.0, 0.12, dt) * (1.0 - _smoothstep(impact_t, impact_t + 0.045, t_norm))
        drop_y_cur = hi_h * (0.08 + 0.57 * (dt ** 1.75))
        mirror_y = horizon_y + (horizon_y - drop_y_cur) * 0.52
        dx_m = (xx - cx) / max(1.0, hi_w * 0.025)
        dy_m_raw = (yy - mirror_y) / max(1.0, hi_w * 0.024 * cell_aspect)
        dy_m = np.where(dy_m_raw > 0.0, dy_m_raw * 0.55, dy_m_raw)
        shimmer_break = 0.42 + 0.58 * np.clip(0.5 + 0.5 * w1 + 0.3 * w2, 0.0, 1.0)
        mirror_drop = np.where(in_ocean, np.exp(-(dx_m * dx_m + dy_m * dy_m) * 1.45) * shimmer_break * refl_fade * 0.95, 0.0)
        refl_w = hi_w * (0.028 + 0.022 * dy_ocean)
        col_refl = np.where(
            in_ocean,
            (0.16 + 0.36 * (dt ** 1.5)) * refl_fade * shimmer_break * np.exp(-(((xx - cx) / np.maximum(1.0, refl_w)) ** 2)) * np.exp(-dy_ocean * 2.2),
            0.0,
        )
        canvas_rgb[:, :, 0] += 255.0 * (mirror_drop + col_refl * 0.65)
        canvas_rgb[:, :, 1] += 230.0 * (mirror_drop + col_refl * 0.65)
        canvas_rgb[:, :, 2] += 180.0 * (mirror_drop + col_refl * 0.65)
        canvas_lum = np.clip(canvas_lum + (mirror_drop * 225.0 + col_refl * 145.0), 0.0, 255.0)

    # 5 concentric golden-cyan ripples after impact
    gold_ripples = np.zeros_like(ocean_glow)
    if t_norm >= impact_t:
        rt = (t_norm - impact_t) / (1.0 - impact_t)
        ease_rt = 1.0 - pow(1.0 - rt, 1.8)
        rad_ell = np.sqrt(((xx - cx) / max(1.0, hi_w * 0.46)) ** 2 + ((yy - horizon_y) / max(1.0, hi_h * 0.14)) ** 2)
        for k in range(5):
            r_k = ease_rt * 1.38 - k * 0.18
            if r_k > 0.0:
                fade_k = _smoothstep(0.0, 0.12, r_k) * max(0.0, 1.0 - rt * 0.72)
                ring = np.exp(-((rad_ell - r_k) ** 2) / 0.0024) * fade_k * 0.88
                gold_ripples += np.where(in_ocean, ring, 0.0)

    canvas_rgb[:, :, 0] += 75.0 * ocean_glow + 255.0 * gold_ripples * 0.90
    canvas_rgb[:, :, 1] += 185.0 * ocean_glow + 225.0 * gold_ripples * 0.90
    canvas_rgb[:, :, 2] += 245.0 * ocean_glow + 165.0 * gold_ripples * 0.90
    canvas_lum = np.clip(canvas_lum + ocean_glow * 195.0 + gold_ripples * 235.0, 0.0, 255.0)

    # 2. Teardrop soul-drop accelerating under gravity and submerging into horizon_y
    if t_norm < impact_t + 0.045:
        dt = t_norm / impact_t
        drop_fade = _smoothstep(0.0, 0.10, dt)
        drop_y = hi_h * (0.08 + 0.57 * (dt ** 1.75))
        dx_d = (xx - cx) / max(1.0, hi_w * 0.021)
        dy_raw = (yy - drop_y) / max(1.0, hi_w * 0.021 * cell_aspect)
        dy_d = np.where(dy_raw < 0.0, dy_raw * 0.50, dy_raw)
        drop_glow = np.exp(-(dx_d * dx_d + dy_d * dy_d) * 1.7)
        trail_glow = np.where(
            (yy < drop_y) & (yy > drop_y - hi_h * 0.15),
            np.exp(-(dx_d * dx_d) * 3.8) * np.exp(-((drop_y - yy) / max(1.0, hi_h * 0.045))) * 0.40,
            0.0,
        )
        above_water = np.clip((horizon_y + 2.0 - yy) / 3.0, 0.0, 1.0)
        total_d = (drop_glow + trail_glow) * drop_fade * above_water
        canvas_rgb[:, :, 0] += 255.0 * total_d
        canvas_rgb[:, :, 1] += 235.0 * total_d
        canvas_rgb[:, :, 2] += 185.0 * total_d
        canvas_lum = np.clip(canvas_lum + total_d * 255.0, 0.0, 255.0)

    # 2b. Physical water crown + 16 micro-droplets at moment of entry
    if impact_t - 0.01 <= t_norm <= impact_t + 0.08:
        ct = (t_norm - (impact_t - 0.01)) / 0.09
        crown_env = math.sin(ct * math.pi)
        crown_w = hi_w * (0.018 + 0.055 * ct)
        crown_h = hi_h * (0.042 * math.sin(ct * math.pi))
        dx_c = np.abs(xx - cx)
        crown_y = horizon_y - crown_h * np.exp(-(((dx_c - crown_w * 0.72) / max(1.0, hi_w * 0.022)) ** 2))
        crown_arc = (
            np.exp(-(((yy - crown_y) / max(1.0, hi_h * 0.010)) ** 2))
            * np.exp(-(((dx_c - crown_w * 0.65) / max(1.0, hi_w * 0.032)) ** 2))
            * (yy <= horizon_y + 2.0)
        )
        meniscus = np.exp(-(((xx - cx) / max(1.0, hi_w * (0.025 + 0.04 * ct))) ** 2)) * np.exp(-(((yy - horizon_y) / max(1.0, hi_h * 0.012)) ** 2))
        splash = (crown_arc * 0.85 + meniscus * 0.95) * crown_env
        canvas_rgb[:, :, 0] += 185.0 * splash
        canvas_rgb[:, :, 1] += 235.0 * splash
        canvas_rgb[:, :, 2] += 255.0 * splash
        canvas_lum = np.clip(canvas_lum + splash * 245.0, 0.0, 255.0)

        for d_i in range(16):
            side = -1.0 if d_i % 2 == 0 else 1.0
            vx = side * (0.025 + 0.065 * ((d_i // 2) / 7.0)) * hi_w
            vy = -(0.045 + 0.040 * ((d_i % 4) / 3.0)) * hi_h
            dx_m = int(round(cx + vx * ct))
            dy_m = int(round(horizon_y + vy * ct + 0.075 * hi_h * (ct * ct)))
            if 1 <= dx_m < hi_w - 1 and 1 <= dy_m <= int(horizon_y) + 1:
                m_amp = crown_env * 0.95
                canvas_lum[dy_m, dx_m] = min(255.0, canvas_lum[dy_m, dx_m] + 240.0 * m_amp)
                canvas_rgb[dy_m, dx_m, 0] = min(255.0, canvas_rgb[dy_m, dx_m, 0] + 210.0 * m_amp)
                canvas_rgb[dy_m, dx_m, 1] = min(255.0, canvas_rgb[dy_m, dx_m, 1] + 240.0 * m_amp)
                canvas_rgb[dy_m, dx_m, 2] = min(255.0, canvas_rgb[dy_m, dx_m, 2] + 255.0 * m_amp)

    # 3. Subtle horizon awakening + 220 individual rising starlight motes
    if t_norm >= impact_t:
        ut = (t_norm - impact_t) / (1.0 - impact_t)
        bloom_in = _smoothstep(0.0, 0.28, ut)
        ease_u = 0.5 - 0.5 * math.cos(math.pi * min(1.0, ut * 1.15))
        pillar_x = np.exp(-(((xx - cx) / max(1.0, hi_w * (0.04 + 0.14 * ease_u))) ** 2))
        mirror_y = np.exp(-(((yy - horizon_y) / max(1.0, hi_h * (0.14 + 0.14 * ease_u))) ** 2)) * (yy > horizon_y)
        mirror_break = 0.35 + 0.65 * np.clip(0.5 + 0.5 * w1, 0.0, 1.0)
        mirror_refl = pillar_x * mirror_y * mirror_break * bloom_in * (0.42 - 0.16 * ut)
        horiz_band = np.exp(-(((yy - horizon_y) / max(1.0, hi_h * 0.028)) ** 2)) * bloom_in * (0.38 + 0.45 * ease_u)
        light_sum = mirror_refl + horiz_band
        canvas_rgb[:, :, 0] += 255.0 * light_sum * 0.85
        canvas_rgb[:, :, 1] += 225.0 * light_sum * 0.85
        canvas_rgb[:, :, 2] += 170.0 * light_sum * 0.85
        canvas_lum = np.clip(canvas_lum + light_sum * 205.0, 0.0, 255.0)

        n_p = min(220, len(particles["x"]))
        for i in range(n_p):
            launch_t = (i / n_p) * 0.55
            if ut <= launch_t:
                continue
            age = min(1.0, (ut - launch_t) / max(0.28, (1.0 - launch_t) * (0.68 + 0.32 * particles["speed"][i])))
            rise = 0.5 - 0.5 * math.cos(math.pi * age)
            spiral_r = (0.03 + 0.45 * (rise ** 0.85)) * hi_w * (0.40 + 0.60 * ease_u)
            ang = particles["x"][i] * 6.283 + ut * 1.4 + rise * 2.2
            px = cx + math.cos(ang) * spiral_r
            py = horizon_y - rise * hi_h * 0.58
            ix, iy = int(round(px)), int(round(py))
            if 1 <= ix < hi_w - 1 and 1 <= iy < hi_h - 1:
                amp = math.sin(age * math.pi) * (0.80 + 0.35 * particles["speed"][i])
                col = (255.0, 228.0, 168.0) if particles["hue"][i] > 0.38 else (145.0, 225.0, 255.0)
                canvas_lum[iy, ix] = min(255.0, canvas_lum[iy, ix] + 235.0 * amp)
                canvas_rgb[iy, ix, 0] = min(255.0, canvas_rgb[iy, ix, 0] + col[0] * amp)
                canvas_rgb[iy, ix, 1] = min(255.0, canvas_rgb[iy, ix, 1] + col[1] * amp)
                canvas_rgb[iy, ix, 2] = min(255.0, canvas_rgb[iy, ix, 2] + col[2] * amp)

    # 4. Single steady warm golden-white beacon star above the dedication text
    if t_norm >= 0.65:
        star_fade = _smoothstep(0.65, 0.80, t_norm)
        bs_x, bs_y = int(round(cx)), int(round(hi_h * 0.15))
        dx_s = (xx - bs_x) / max(1.0, hi_w * 0.012)
        dy_s = (yy - bs_y) / max(1.0, hi_w * 0.012 * cell_aspect)
        core_s = np.exp(-(dx_s * dx_s + dy_s * dy_s) * 2.4)
        cross_h = np.exp(-(dy_s * dy_s) * 16.0) * np.exp(-(dx_s * dx_s) * 0.35) * 0.75
        cross_v = np.exp(-(dx_s * dx_s) * 16.0) * np.exp(-(dy_s * dy_s) * 0.35) * 0.75
        beacon = (core_s + cross_h + cross_v) * star_fade
        canvas_rgb[:, :, 0] += 255.0 * beacon
        canvas_rgb[:, :, 1] += 238.0 * beacon
        canvas_rgb[:, :, 2] += 195.0 * beacon
        canvas_lum = np.clip(canvas_lum + beacon * 255.0, 0.0, 255.0)

    return canvas_rgb * master_fade, canvas_lum * master_fade


def _generate_meditative_soundtrack(wav_path: Path, duration: float, sample_rate: int = 44100) -> None:
    """Synthesize gentle D-minor/A-drone pad with a resonant water-drop chime at t=0.38."""
    n_samples = int(round(duration * sample_rate))
    t = np.linspace(0.0, duration, n_samples, endpoint=False, dtype=np.float64)
    t_norm = t / max(1e-6, duration)
    pad = (
        0.22 * np.sin(2.0 * math.pi * 73.42 * t)
        + 0.14 * np.sin(2.0 * math.pi * 110.00 * t)
        + 0.09 * np.sin(2.0 * math.pi * 146.83 * t)
        + 0.06 * np.sin(2.0 * math.pi * 220.00 * t) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.15 * t))
    )
    bt = np.maximum(0.0, t_norm - 0.38) * duration
    active = (t_norm >= 0.38).astype(np.float64)
    chime = active * (
        0.18 * np.sin(2.0 * math.pi * 440.00 * bt) * np.exp(-bt * 1.4)
        + 0.12 * np.sin(2.0 * math.pi * 659.25 * bt) * np.exp(-bt * 1.1)
        + 0.08 * np.sin(2.0 * math.pi * 880.00 * bt) * np.exp(-bt * 0.9)
    )
    fade_in = np.clip(t / 0.9, 0.0, 1.0)
    fade_out = np.clip((duration - t) / 1.1, 0.0, 1.0)
    mix = np.tanh((pad + chime) * fade_in * fade_out * 1.05) * 0.82
    pcm = np.clip(mix * 32767.0, -32767.0, 32767.0).astype(np.int16)
    stereo = np.column_stack((pcm, pcm)).tobytes()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo)


def render_vahdet_video(output_video: Path, config: VahdetConfig) -> Path:
    """Render 1080x1152 standalone Vahdet ASCII-in-motion video."""
    project_root = Path(__file__).resolve().parent
    font_regular = find_monospace_font(project_root, bold=False)
    font_bold = find_monospace_font(project_root, bold=True)

    hud_top_pad = 128
    cell_w = max(5, config.width // config.cols)
    cell_h = max(9, int(round(cell_w * 1.82)))
    grid_cols = config.width // cell_w
    grid_rows = (config.height - hud_top_pad - 52) // cell_h
    grid_w, grid_h = grid_cols * cell_w, grid_rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = hud_top_pad + max(0, ((config.height - hud_top_pad - 52) - grid_h) // 2)

    ss = 2
    pal = PALETTES[config.palette]
    hud_col = tuple(pal["hud"])  # type: ignore[arg-type]

    chars = "".join(CHAR_POOLS)
    pool_bounds: list[tuple[int, int]] = []
    cursor = 0
    for p_str in CHAR_POOLS:
        pool_bounds.append((cursor, cursor + len(p_str)))
        cursor += len(p_str)
    n_levels = len(chars)
    mask_atlas = _build_glyph_mask_atlas(chars + "|/-\\", font_bold, cell_w, cell_h)

    bayer4 = (
        np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)
        / 16.0
        - 0.5
    )

    hi_h, hi_w = grid_rows * ss, grid_cols * ss
    hud_font = ImageFont.truetype(str(font_bold), 22) if font_bold else ImageFont.load_default()
    dedication_font = ImageFont.truetype(str(font_regular), 26) if font_regular else ImageFont.load_default()

    total_frames = max(1, int(round(config.duration * config.fps)))
    audio_env: np.ndarray | None = None
    output_video.parent.mkdir(parents=True, exist_ok=True)
    audio_wav: Path | None = None
    mux_audio_path: Path | None = None
    if config.audio_file is not None and config.audio_file.exists():
        mux_audio_path = config.audio_file
        audio_env = _extract_audio_energy(config.audio_file, config.audio_start, config.duration, total_frames)
    elif config.audio:
        audio_wav = output_video.with_suffix(".tmp_audio.wav")
        _generate_meditative_soundtrack(audio_wav, config.duration)
        mux_audio_path = audio_wav

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{config.width}x{config.height}", "-pix_fmt", "rgb24",
        "-r", str(config.fps), "-i", "-",
    ]
    if mux_audio_path is not None:
        if config.audio_start > 0.0 and audio_wav is None:
            cmd.extend(["-ss", f"{config.audio_start:.3f}"])
        cmd.extend(["-i", str(mux_audio_path)])
        if audio_wav is None:
            fade_out_st = max(0.0, config.duration - 1.1)
            cmd.extend(["-af", f"afade=t=in:st=0:d=0.5,afade=t=out:st={fade_out_st:.2f}:d=1.1"])
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend([
        "-c:v", "libx264", "-preset", config.preset, "-crf", str(config.crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_video),
    ])

    yy_idx, xx_idx = np.mgrid[0:grid_rows, 0:grid_cols]
    dither_grid = np.tile(bayer4, ((grid_rows + 3) // 4, (grid_cols + 3) // 4))[:grid_rows, :grid_cols]
    rng = np.random.default_rng(108)
    particles = {
        "x": rng.uniform(0.0, 1.0, 480).astype(np.float32),
        "phase": rng.uniform(0.0, 1.0, 480).astype(np.float32),
        "speed": rng.uniform(0.4, 1.2, 480).astype(np.float32),
        "hue": rng.uniform(0.0, 1.0, 480).astype(np.float32),
    }

    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame_idx in range(total_frames):
            t_norm = frame_idx / max(1, total_frames - 1)
            a_lvl = float(audio_env[frame_idx]) if audio_env is not None else 0.5
            canvas_rgb, canvas_lum = _render_vahdet_frame(
                hi_h, hi_w, cell_w / cell_h, particles, t_norm, audio_level=a_lvl
            )

            grid_rgb = canvas_rgb.reshape(grid_rows, ss, grid_cols, ss, 3).mean(axis=(1, 3))
            grid_lum = canvas_lum.reshape(grid_rows, ss, grid_cols, ss).mean(axis=(1, 3))
            lum_dith = np.clip(grid_lum + dither_grid * (config.dither * 255.0), 0.0, 255.0)
            indices = np.where(
                lum_dith < 12.0,
                0,
                np.clip(1 + ((lum_dith / 255.0) * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1),
            )
            indices = _apply_pool_shimmer(indices, grid_lum, yy_idx, xx_idx, frame_idx, n_levels, pool_bounds)
            indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)

            cell_rgb_u16 = np.clip(grid_rgb * 1.18, 0.0, 255.0).astype(np.uint16)
            glyph_masks = mask_atlas[indices][:, :, :, :, None].astype(np.uint16)
            rendered_top = (
                ((glyph_masks * cell_rgb_u16[:, :, None, None, :]) >> 8)
                .astype(np.uint8)
                .transpose(0, 2, 1, 3, 4)
                .reshape(grid_h, grid_w, 3)
            )

            cur_f = rendered_top.astype(np.float32)
            trail_buf = cur_f if trail_buf is None else np.maximum(trail_buf * config.trail, cur_f, out=trail_buf)
            rendered_top = _apply_bloom(np.clip(trail_buf, 0.0, 255.0).astype(np.uint8), config.bloom)

            frame_rgb[:, :, :] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered_top

            img = Image.fromarray(frame_rgb)
            draw = ImageDraw.Draw(img)
            draw.text((84, 86), "while True:  merge(infinite)", font=hud_font, fill=hud_col)
            bw = draw.textlength(config.hud_brand, font=hud_font)
            draw.text((config.width - bw - 84, 86), config.hud_brand, font=hud_font, fill=hud_col)
            draw.text((84, config.height - 46), f"frame {frame_idx + 1:03d}   eternity", font=hud_font, fill=hud_col)
            if t_norm >= 0.72:
                ded_alpha = _smoothstep(0.72, 0.84, t_norm) * (1.0 - _smoothstep(0.93, 1.0, t_norm))
                ded_text = "A drop returned to the ocean."
                dw = draw.textlength(ded_text, font=dedication_font)
                ded_col = tuple(int(c * ded_alpha) for c in hud_col)
                draw.text(((config.width - dw) * 0.5, 272), ded_text, font=dedication_font, fill=ded_col)
            frame_rgb[:] = np.asarray(img, dtype=np.uint8)
            proc.stdin.write(frame_rgb.tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"FFmpeg error: {stderr_out}")
    except Exception:
        proc.kill()
        raise
    finally:
        if audio_wav is not None and audio_wav.exists():
            audio_wav.unlink(missing_ok=True)

    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 1080x1152 Vahdet ASCII-in-motion video.")
    parser.add_argument("--output", default="vahdet_ocean.mp4", help="Output MP4 path")
    parser.add_argument("--audio-file", default="", help="Optional external MP3/WAV audio file")
    parser.add_argument("--audio-start", type=float, default=0.0, help="Audio start offset in seconds")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()

    cfg = VahdetConfig(
        fps=args.fps,
        duration=args.duration,
        audio=not args.no_audio,
        audio_file=Path(args.audio_file) if args.audio_file else None,
        audio_start=args.audio_start,
    )
    out = render_vahdet_video(Path(args.output), cfg)
    print(f"Rendered: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
