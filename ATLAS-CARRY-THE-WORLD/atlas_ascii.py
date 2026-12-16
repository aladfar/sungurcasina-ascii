"""Standalone 60 FPS ASCII-in-motion renderer: Atlas — Carry the World (1080x1152)."""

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
    DENSE_CHARS,
    DETAILED_CHARS,
    JIN2_POOLS,
    PALETTES,
    _apply_bloom,
    _apply_edge_chars,
    _apply_pool_shimmer,
    _bilinear_warp,
    _build_braille_mask_atlas,
    _build_dot_mask,
    _build_glyph_mask_atlas,
    find_monospace_font,
)

SPHERE_CX = 0.492
SPHERE_CY = 0.212
SPHERE_R = 0.160

_EARTH_ROWS = (
    "........................................................................",
    "...........########..........#####......................................",
    "......################.....#######......##########......................",
    "....###################....######.....############################......",
    "...####################..............###############################....",
    "...###################.....####....###################################..",
    "....################......######..####################################..",
    ".....##############......############################################...",
    "......############......############################################....",
    ".......##########.......###########################################.....",
    "........#########......###########################################......",
    ".........#######.......##########################################.......",
    "..........#####.........#####..################################.........",
    "...........###...........###....##############################..........",
    "............##..................#############################...........",
    ".............###................######..####################............",
    "..............#####............########..#################..............",
    "..............#######..........#########...##############...............",
    ".............#########........##########....############................",
    ".............##########.......#########......#####..###.................",
    "..............##########.......########.......###.......................",
    "...............#########.......#######..................#####...........",
    "................#######.........######.................#######..........",
    "................######..........#####.................#########.........",
    ".................#####...........####..................#######..........",
    ".................####.............##....................#####...........",
    "..................###...................................................",
    "..................##....................................................",
    "........................................................................",
    "........................................................................",
    "........................................................................",
    "........................................................................",
    "........................................................................",
    "........########################################################........",
    "......############################################################......",
    "........................................................................",
)
_EARTH_MASK = np.array(
    [[1.0 if ch == "#" else 0.0 for ch in row] for row in _EARTH_ROWS],
    dtype=np.float32,
)


@dataclass(frozen=True)
class AtlasConfig:
    """Configuration for 1080x1152 Atlas 3D Earth ASCII-in-motion video."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 12.0
    cols: int = 156
    palette: str = "sistine"
    detail: str = "pools"
    edge_aware: bool = True
    shimmer_pools: bool = True
    supersample: bool = True
    dither: float = 0.06
    trail: float = 0.36
    bloom: float = 0.58
    audio: bool = True
    hud_brand: str = "sungurcasina"
    crf: int = 18
    preset: str = "medium"


def _extract_atlas_scene(
    source_image: Path,
    cols: int,
    rows: int,
    cell_aspect: float = 0.54,
    ss: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, tuple[float, float, float]]:
    """Load Atlas statue on pure OLED black and compute sphere & hand occlusion masks."""
    with Image.open(source_image) as img:
        rgb = img.convert("RGB")
        gray = rgb.convert("L")
        src_w, src_h = rgb.size

        target_w = cols
        target_h = max(1, int(round(cols * (src_h / src_w) * cell_aspect)))
        if target_h > rows - 2:
            target_h = rows - 2

        hi_w, hi_h = target_w * ss, target_h * ss
        rgb_hi = np.asarray(rgb.resize((hi_w, hi_h), Image.Resampling.LANCZOS), dtype=np.float32)
        gray_hi = np.asarray(gray.resize((hi_w, hi_h), Image.Resampling.LANCZOS), dtype=np.float32)

    gray_clean = np.clip((gray_hi - 14.0) / 241.0, 0.0, 1.0)
    lum = np.power(gray_clean, 0.92) * 255.0

    scx, scy = SPHERE_CX * hi_w, SPHERE_CY * hi_h
    sr_x, sr_y = SPHERE_R * hi_w, SPHERE_R * hi_h * cell_aspect

    yy, xx = np.mgrid[0:hi_h, 0:hi_w].astype(np.float32)
    dist_sphere = np.sqrt(((xx - scx) / max(1.0, sr_x)) ** 2 + ((yy - scy) / max(1.0, sr_y)) ** 2)

    in_sphere = np.clip(1.0 - np.clip((dist_sphere - 0.96) / 0.06, 0.0, 1.0), 0.0, 1.0)
    fg_marble = np.clip((lum - 98.0) / 38.0, 0.0, 1.0)
    sphere_dim = 1.0 - 0.98 * in_sphere * (1.0 - fg_marble)

    lum = lum * sphere_dim
    rgb_hi = rgb_hi * sphere_dim[:, :, None]

    body_silhouette = np.clip((lum - 16.0) / 28.0, 0.0, 1.0)
    fg_head_body = np.maximum(fg_marble, body_silhouette * (1.0 - in_sphere))

    warm_rgb = np.empty_like(rgb_hi)
    warm_rgb[:, :, 0] = np.clip(rgb_hi[:, :, 0] * 1.06 + lum * 0.05, 0.0, 255.0)
    warm_rgb[:, :, 1] = np.clip(rgb_hi[:, :, 1] * 1.00 + lum * 0.02, 0.0, 255.0)
    warm_rgb[:, :, 2] = np.clip(rgb_hi[:, :, 2] * 0.88, 0.0, 255.0)

    return warm_rgb, lum, fg_head_body, target_w, target_h, (scx, scy, sr_x)


def _sample_earth_land(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bilinearly sample the 72x36 equirectangular Earth landmask in [0..1]."""
    mh, mw = _EARTH_MASK.shape
    u = ((lon / (2.0 * math.pi)) + 0.5) * mw
    v = ((lat / math.pi) + 0.5) * (mh - 1.0)
    u0 = np.floor(u).astype(np.int32) % mw
    u1 = (u0 + 1) % mw
    v0 = np.clip(np.floor(v).astype(np.int32), 0, mh - 1)
    v1 = np.clip(v0 + 1, 0, mh - 1)
    fu = u - np.floor(u)
    fv = np.clip(v - v0, 0.0, 1.0)
    return (
        _EARTH_MASK[v0, u0] * (1.0 - fu) * (1.0 - fv)
        + _EARTH_MASK[v0, u1] * fu * (1.0 - fv)
        + _EARTH_MASK[v1, u0] * (1.0 - fu) * fv
        + _EARTH_MASK[v1, u1] * fu * fv
    )


def _render_3d_earth(
    hi_h: int,
    hi_w: int,
    scx: float,
    scy: float,
    sr_x: float,
    cell_aspect: float,
    fg_marble: np.ndarray,
    t_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render true 3D raycasted Earth rotating seamlessly in Atlas's hands."""
    sr_y = sr_x * cell_aspect
    yy, xx = np.mgrid[0:hi_h, 0:hi_w].astype(np.float32)
    nx = (xx - scx) / max(1.0, sr_x)
    ny = (yy - scy) / max(1.0, sr_y)
    r2 = nx * nx + ny * ny

    inside = r2 <= 1.0
    nz = np.zeros_like(r2)
    nz[inside] = np.sqrt(np.maximum(0.0, 1.0 - r2[inside]))

    spin = t_norm * 2.0 * 2.0 * math.pi
    tilt = 0.26
    cy_t, sy_t = math.cos(tilt), math.sin(tilt)
    y_tilt = ny * cy_t - nz * sy_t
    z_tilt = ny * sy_t + nz * cy_t

    cs, ss_rot = math.cos(spin), math.sin(spin)
    x_rot = nx * cs + z_tilt * ss_rot
    z_rot = -nx * ss_rot + z_tilt * cs

    lat = np.arcsin(np.clip(y_tilt, -1.0, 1.0))
    lon = np.arctan2(x_rot, z_rot)

    lx, ly, lz = -0.45, -0.40, 0.80
    diff = np.maximum(0.0, nx * lx + ny * ly + nz * lz)
    hx, hy, hz = -0.24, -0.21, 0.95
    spec = np.power(np.maximum(0.0, nx * hx + ny * hy + nz * hz), 28.0)
    fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.6)

    land = _sample_earth_land(lat, lon)
    coast = np.exp(-((land - 0.5) ** 2) / 0.032)
    land_mask = np.clip((land - 0.42) / 0.24, 0.0, 1.0)

    ocean_col = np.array([22.0, 130.0, 235.0], dtype=np.float32)
    land_col = np.array([240.0, 205.0, 115.0], dtype=np.float32)
    coast_col = np.array([255.0, 240.0, 185.0], dtype=np.float32)
    atmo_col = np.array([85.0, 210.0, 255.0], dtype=np.float32)

    earth_albedo = (
        ocean_col[None, None, :] * (1.0 - land_mask[:, :, None])
        + land_col[None, None, :] * land_mask[:, :, None]
        + coast_col[None, None, :] * (coast[:, :, None] * 0.35)
    )
    earth_shade = 0.30 + 0.80 * diff + 0.35 * spec * (1.0 - land_mask)
    sphere_rgb = earth_albedo * earth_shade[:, :, None] + atmo_col[None, None, :] * (fresnel[:, :, None] * 0.65)
    sphere_lum = np.clip(
        (0.35 + 0.55 * land_mask + 0.25 * coast) * (0.44 + 0.66 * diff) + 0.55 * fresnel,
        0.0,
        1.25,
    ) * 215.0
    sphere_rgb[~inside] = 0.0
    sphere_lum[~inside] = 0.0

    rx = nx * math.cos(0.38) - ny * math.sin(0.38)
    ry = (nx * math.sin(0.38) + ny * math.cos(0.38)) * 3.0
    ring_dist = np.abs(np.sqrt(rx * rx + ry * ry) - 1.30)
    ring_mask = np.exp(-(ring_dist ** 2) / 0.0018) * 0.42
    ring_vis = ring_mask * ((ny > 0.0) | (~inside))

    ring_col = np.array([95.0, 215.0, 255.0], dtype=np.float32)
    total_rgb = sphere_rgb + ring_col[None, None, :] * ring_vis[:, :, None]
    total_lum = np.clip(sphere_lum + ring_vis * 180.0, 0.0, 255.0)

    occ = 1.0 - 0.90 * fg_marble
    return total_rgb * occ[:, :, None], total_lum * occ


def _init_stars(hi_h: int, hi_w: int, count: int = 320, seed: int = 77) -> dict[str, np.ndarray]:
    """Pre-generate deterministic deep-space background stars and shooting stars."""
    rng = np.random.default_rng(seed)
    n_meteors = 7
    return {
        "x": rng.uniform(2.0, hi_w - 3.0, count).astype(np.float32),
        "y": rng.uniform(2.0, hi_h - 3.0, count).astype(np.float32),
        "phase": rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32),
        "speed": rng.uniform(2.0, 7.0, count).astype(np.float32),
        "drift": rng.uniform(0.4, 2.0, count).astype(np.float32),
        "hue": rng.uniform(0.0, 1.0, count).astype(np.float32),
        "bright": rng.uniform(0.55, 1.25, count).astype(np.float32),
        "m_t0": np.linspace(0.06, 0.84, n_meteors, dtype=np.float32),
        "m_dur": rng.uniform(0.08, 0.13, n_meteors).astype(np.float32),
        "m_x0": rng.uniform(hi_w * 0.12, hi_w * 0.92, n_meteors).astype(np.float32),
        "m_y0": rng.uniform(hi_h * 0.04, hi_h * 0.42, n_meteors).astype(np.float32),
        "m_vx": rng.uniform(-hi_w * 0.42, -hi_w * 0.22, n_meteors).astype(np.float32),
        "m_vy": rng.uniform(hi_h * 0.16, hi_h * 0.30, n_meteors).astype(np.float32),
    }


def _render_deep_space_stars(
    hi_h: int,
    hi_w: int,
    stars: dict[str, np.ndarray],
    t_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render dense twinkling deep-space stars and diagonal shooting stars across the OLED void."""
    rgb = np.zeros((hi_h, hi_w, 3), dtype=np.float32)
    lum = np.zeros((hi_h, hi_w), dtype=np.float32)
    for i in range(len(stars["x"])):
        px = (stars["x"][i] + t_norm * stars["drift"][i] * 5.0) % (hi_w - 2)
        py = (stars["y"][i] - t_norm * stars["drift"][i] * 2.2) % (hi_h - 2)
        ix, iy = int(round(px)), int(round(py))
        twinkle = 0.40 + 0.60 * (0.5 + 0.5 * math.sin(stars["phase"][i] + t_norm * stars["speed"][i] * math.pi))
        amp = twinkle * stars["bright"][i]
        val = 120.0 * amp
        col = (185.0, 225.0, 255.0) if stars["hue"][i] > 0.38 else (255.0, 232.0, 185.0)
        lum[iy, ix] = max(lum[iy, ix], val)
        rgb[iy, ix, 0] = max(rgb[iy, ix, 0], col[0] * amp)
        rgb[iy, ix, 1] = max(rgb[iy, ix, 1], col[1] * amp)
        rgb[iy, ix, 2] = max(rgb[iy, ix, 2], col[2] * amp)

    for m in range(len(stars["m_t0"])):
        t0, dur = float(stars["m_t0"][m]), float(stars["m_dur"][m])
        if t0 <= t_norm <= t0 + dur:
            u = (t_norm - t0) / dur
            env = math.sin(u * math.pi)
            hx = float(stars["m_x0"][m]) + float(stars["m_vx"][m]) * u
            hy = float(stars["m_y0"][m]) + float(stars["m_vy"][m]) * u
            for step in range(11):
                frac = step / 10.0
                tx = int(round(hx - float(stars["m_vx"][m]) * frac * 0.16))
                ty = int(round(hy - float(stars["m_vy"][m]) * frac * 0.16))
                if 1 <= tx < hi_w - 1 and 1 <= ty < hi_h - 1:
                    tail_amp = env * ((1.0 - frac) ** 1.7)
                    lum[ty, tx] = max(lum[ty, tx], 235.0 * tail_amp)
                    rgb[ty, tx, 0] = max(rgb[ty, tx, 0], (255.0 if step < 3 else 170.0) * tail_amp)
                    rgb[ty, tx, 1] = max(rgb[ty, tx, 1], (250.0 if step < 3 else 230.0) * tail_amp)
                    rgb[ty, tx, 2] = max(rgb[ty, tx, 2], 255.0 * tail_amp)
    return rgb, lum


def _generate_atlas_soundtrack(wav_path: Path, duration: float, sample_rate: int = 44100) -> None:
    """Synthesize warm seamless cosmic drone."""
    n_samples = int(round(duration * sample_rate))
    t = np.linspace(0.0, duration, n_samples, endpoint=False, dtype=np.float64)
    drone = (
        0.24 * np.sin(2.0 * math.pi * 73.42 * t)
        + 0.14 * np.sin(2.0 * math.pi * 110.0 * t)
        + 0.08 * np.sin(2.0 * math.pi * 146.83 * t)
    )
    fade_in = np.clip(t / 0.6, 0.0, 1.0)
    fade_out = np.clip((duration - t) / 0.8, 0.0, 1.0)
    mix = np.tanh(drone * fade_in * fade_out * 1.1) * 0.85
    pcm = np.clip(mix * 32767.0, -32767.0, 32767.0).astype(np.int16)
    stereo = np.column_stack((pcm, pcm)).tobytes()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo)


def render_atlas_ascii_video(output_video: Path, source_image: Path, config: AtlasConfig) -> Path:
    """Render 1080x1152 standalone Atlas 3D Earth ASCII-in-motion video."""
    project_root = Path(__file__).resolve().parent
    font_bold = find_monospace_font(project_root, bold=True)

    hud_top_pad = 128
    cell_w = max(5, config.width // config.cols)
    cell_h = max(9, int(round(cell_w * 1.82)))
    grid_cols = config.width // cell_w
    grid_rows = (config.height - hud_top_pad - 52) // cell_h
    grid_w, grid_h = grid_cols * cell_w, grid_rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = hud_top_pad + max(0, ((config.height - hud_top_pad - 52) - grid_h) // 2)

    ss = 2 if config.supersample else 1
    pal = PALETTES[config.palette]
    hud_col = tuple(pal["hud"])  # type: ignore[arg-type]

    is_braille = config.detail == "braille"
    is_dots = config.detail == "dots"
    pool_bounds: list[tuple[int, int]] | None = None
    if is_braille:
        mask_atlas = _build_braille_mask_atlas(cell_w, cell_h)
        n_levels = 256
    elif is_dots:
        mask_atlas = np.zeros((1, cell_h, cell_w), dtype=np.uint8)
        n_levels = 16
    else:
        if config.detail == "pools":
            chars = "".join(JIN2_POOLS)
            pool_bounds = []
            cursor = 0
            for p_str in JIN2_POOLS:
                pool_bounds.append((cursor, cursor + len(p_str)))
                cursor += len(p_str)
        elif config.detail == "detailed":
            chars = DETAILED_CHARS
        else:
            chars = DENSE_CHARS
        n_levels = len(chars)
        edge_suffix = "|/-\\" if config.edge_aware else ""
        mask_atlas = _build_glyph_mask_atlas(chars + edge_suffix, font_bold, cell_w, cell_h)

    bayer4 = (
        np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)
        / 16.0
        - 0.5
    )

    atlas_rgb, atlas_lum, fg_marble, fig_w, fig_h, (scx, scy, sr_x) = _extract_atlas_scene(
        source_image, grid_cols, grid_rows, cell_aspect=cell_w / cell_h, ss=ss
    )
    hi_h, hi_w = grid_rows * ss, grid_cols * ss
    ox = max(0, (grid_cols - fig_w) // 2) * ss
    oy = max(0, (grid_rows - fig_h) // 2) * ss
    fig_hi_h, fig_hi_w = atlas_lum.shape

    hud_font = ImageFont.truetype(str(font_bold), 22) if font_bold else ImageFont.load_default()

    output_video.parent.mkdir(parents=True, exist_ok=True)
    audio_wav: Path | None = None
    if config.audio:
        audio_wav = output_video.with_suffix(".tmp_audio.wav")
        _generate_atlas_soundtrack(audio_wav, config.duration)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{config.width}x{config.height}", "-pix_fmt", "rgb24",
        "-r", str(config.fps), "-i", "-",
    ]
    if audio_wav is not None:
        cmd.extend(["-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend([
        "-c:v", "libx264", "-preset", config.preset, "-crf", str(config.crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_video),
    ])

    total_frames = max(1, int(round(config.duration * config.fps)))
    yy_idx, xx_idx = np.mgrid[0:grid_rows, 0:grid_cols]
    fig_yy, fig_xx = np.mgrid[0:fig_hi_h, 0:fig_hi_w].astype(np.float32)
    dither_grid = np.tile(bayer4, ((grid_rows + 3) // 4, (grid_cols + 3) // 4))[:grid_rows, :grid_cols]
    stars = _init_stars(hi_h, hi_w, count=320, seed=77)
    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame_idx in range(total_frames):
            t_norm = frame_idx / max(1, total_frames - 1)
            breath = math.sin(t_norm * math.pi * 2.0)
            sway = math.sin(t_norm * math.pi * 2.0 + 0.6)
            dx_fig, dy_fig = sway * 0.85, breath * 1.65
            scale_x, scale_y = 1.0 + 0.012 * breath, 1.0 + 0.018 * breath

            cx_fig, cy_fig = fig_hi_w * 0.5, fig_hi_h * 0.55
            sx = cx_fig + (fig_xx - cx_fig) / scale_x - dx_fig
            sy = cy_fig + (fig_yy - cy_fig) / scale_y - dy_fig
            fig_rgb_w = np.stack([_bilinear_warp(atlas_rgb[:, :, c], sx, sy) for c in range(3)], axis=-1)
            fig_lum_w = _bilinear_warp(atlas_lum, sx, sy)
            fg_marble_w = _bilinear_warp(fg_marble, sx, sy)

            sph_rgb, sph_lum = _render_3d_earth(
                fig_hi_h, fig_hi_w, scx + dx_fig * 0.7, scy + dy_fig * 0.85, sr_x, cell_w / cell_h, fg_marble_w, t_norm
            )

            canvas_rgb = np.zeros((hi_h, hi_w, 3), dtype=np.float32)
            canvas_lum = np.zeros((hi_h, hi_w), dtype=np.float32)
            y1, x1 = min(hi_h, oy + fig_hi_h), min(hi_w, ox + fig_hi_w)
            sh, sw = y1 - oy, x1 - ox
            canvas_rgb[oy:y1, ox:x1] = fig_rgb_w[:sh, :sw] + sph_rgb[:sh, :sw]
            canvas_lum[oy:y1, ox:x1] = np.clip(fig_lum_w[:sh, :sw] + sph_lum[:sh, :sw], 0.0, 255.0)

            star_rgb, star_lum = _render_deep_space_stars(hi_h, hi_w, stars, t_norm)
            void_mask = canvas_lum < 14.0
            canvas_rgb[void_mask] += star_rgb[void_mask]
            canvas_lum[void_mask] = np.clip(canvas_lum[void_mask] + star_lum[void_mask], 0.0, 255.0)

            if ss > 1:
                grid_rgb = canvas_rgb.reshape(grid_rows, ss, grid_cols, ss, 3).mean(axis=(1, 3))
                grid_lum = canvas_lum.reshape(grid_rows, ss, grid_cols, ss).mean(axis=(1, 3))
            else:
                grid_rgb, grid_lum = canvas_rgb, canvas_lum

            lum_dith = np.clip(grid_lum + dither_grid * (config.dither * 255.0), 0.0, 255.0) if config.dither > 0.0 else np.clip(grid_lum, 0.0, 255.0)
            indices = np.where(lum_dith < 12.0, 0, np.clip(1 + ((lum_dith / 255.0) * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            if config.shimmer_pools and (pool_bounds is not None or n_levels >= 20):
                indices = _apply_pool_shimmer(indices, grid_lum, yy_idx, xx_idx, frame_idx, n_levels, pool_bounds)
            if config.edge_aware and not is_braille and not is_dots:
                indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)

            cell_rgb_u16 = np.clip(grid_rgb * 1.18, 0.0, 255.0).astype(np.uint16)
            glyph_masks = mask_atlas[indices][:, :, :, :, None].astype(np.uint16)
            rendered_top = ((glyph_masks * cell_rgb_u16[:, :, None, None, :]) >> 8).astype(np.uint8).transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

            cur_f = rendered_top.astype(np.float32)
            trail_buf = cur_f if trail_buf is None else np.maximum(trail_buf * config.trail, cur_f, out=trail_buf)
            rendered_top = _apply_bloom(np.clip(trail_buf, 0.0, 255.0).astype(np.uint8), config.bloom)

            frame_rgb[:, :, :] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered_top

            img = Image.fromarray(frame_rgb)
            draw = ImageDraw.Draw(img)
            draw.text((84, 86), "while True:  carry(world)", font=hud_font, fill=hud_col)
            bw = draw.textlength(config.hud_brand, font=hud_font)
            draw.text((config.width - bw - 84, 86), config.hud_brand, font=hud_font, fill=hud_col)
            load_pct = int(round(98 + 2 * math.sin(t_norm * math.pi * 2.0)))
            draw.text((84, config.height - 46), f"frame {frame_idx + 1:03d}   load {load_pct:3d}%", font=hud_font, fill=hud_col)
            frame_rgb = np.asarray(img, dtype=np.uint8)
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
    parser = argparse.ArgumentParser(description="Render 1080x1152 Atlas 3D Earth ASCII-in-motion loop.")
    parser.add_argument("--source", default="images/atlas_source.jpg", help="Source Atlas image")
    parser.add_argument("--output", default="atlas_world_loop.mp4", help="Output MP4 path")
    parser.add_argument("--detail", choices=("classic", "detailed", "pools", "braille", "dots"), default="pools")
    parser.add_argument("--palette", choices=tuple(PALETTES.keys()), default="sistine")
    parser.add_argument("--cols", type=int, default=156)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()

    cfg = AtlasConfig(
        fps=args.fps,
        duration=args.duration,
        cols=args.cols,
        palette=args.palette,
        detail=args.detail,
        audio=not args.no_audio,
    )
    out = render_atlas_ascii_video(Path(args.output), Path(args.source), cfg)
    print(f"Rendered: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
