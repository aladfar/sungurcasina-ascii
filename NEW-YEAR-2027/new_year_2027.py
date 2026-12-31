"""Standalone 60 FPS pools-mode 3D Earth & Multilingual Fireworks New Year 2027 ASCII animation."""

from __future__ import annotations

import argparse
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from ascii_animator import (
    CHAR_POOLS,
    _apply_bloom,
    _apply_pool_shimmer,
    _bilinear_warp,
    _build_glyph_mask_atlas,
    find_monospace_font,
)

ROOT = Path(__file__).resolve().parent
GREETINGS_DIR = ROOT / "assets" / "greetings"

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
_EARTH_MASK = np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in _EARTH_ROWS], dtype=np.float32)

GREETINGS: tuple[tuple[str, str, float, float, float, tuple[int, int, int]], ...] = (
    ("あけましておめでとう", "jp", -65.0, 0.40, 4.05, (255, 200, 115)),
    ("恭賀新年", "jp", -125.0, 0.40, 4.45, (255, 125, 145)),
    ("새해 복 많이 받으세요", "kr", -18.0, 0.42, 4.85, (135, 225, 255)),
    ("SELAMAT TAHUN BARU", "lat", 40.0, 0.42, 5.25, (165, 245, 175)),
    ("नया साल मुबारक", "in", 15.0, 0.41, 5.65, (255, 215, 100)),
    ("bn.png", "img", -150.0, 0.41, 6.05, (255, 185, 120)),
    ("ar.png", "img", 142.0, 0.41, 6.45, (145, 245, 195)),
    ("MUTLU YILLAR", "lat", -90.0, 0.41, 6.85, (255, 228, 120)),
    ("С НОВЫМ ГОДОМ", "lat", 68.0, 0.41, 7.25, (150, 218, 255)),
    ("ΚΑΛΗ ΧΡΟΝΙΑ", "lat", -142.0, 0.41, 7.65, (185, 245, 255)),
    ("BONNE ANNÉE", "lat", 108.0, 0.41, 8.05, (255, 175, 210)),
    ("FROHES NEUES JAHR", "lat", -38.0, 0.42, 8.45, (255, 225, 135)),
    ("FELICE ANNO NUOVO", "lat", 162.0, 0.41, 8.85, (155, 240, 175)),
    ("FELIZ AÑO NUEVO", "lat", 22.0, 0.41, 9.25, (255, 160, 110)),
    ("FELIZ ANO NOVO", "lat", -114.0, 0.41, 9.65, (140, 220, 255)),
)

BURSTS: tuple[tuple[float, float, float, tuple[int, int, int]], ...] = (
    (4.00, 0.50, 0.54, (255, 215, 115)),
    (4.45, 0.24, 0.32, (125, 225, 255)),
    (5.10, 0.78, 0.34, (255, 150, 185)),
    (5.80, 0.22, 0.70, (255, 220, 120)),
    (6.50, 0.78, 0.68, (140, 245, 200)),
    (7.15, 0.50, 0.26, (255, 200, 95)),
    (7.90, 0.28, 0.48, (155, 215, 255)),
    (8.65, 0.74, 0.46, (255, 165, 115)),
    (9.40, 0.34, 0.76, (255, 225, 130)),
    (10.15, 0.68, 0.74, (175, 235, 255)),
    (10.90, 0.25, 0.30, (255, 185, 215)),
    (11.75, 0.75, 0.30, (255, 225, 120)),
    (12.50, 0.50, 0.52, (255, 235, 155)),
)


def _build_earth_textures() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 512x256 detailed land, cloud & city-light textures from _EARTH_MASK + FBM."""
    w, h = 512, 256
    base = np.asarray(
        Image.fromarray((_EARTH_MASK * 255.0).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    rng = np.random.default_rng(2027)
    n1 = gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=6.0, mode="wrap")
    n2 = gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=2.2, mode="wrap")
    fbm = 0.65 * (n1 / max(1e-6, n1.std())) + 0.35 * (n2 / max(1e-6, n2.std()))
    land = np.clip((base - 0.38 + fbm * 0.11) * 3.8 + 0.5, 0.0, 1.0).astype(np.float32)

    c1 = gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=12.0, mode="wrap")
    c2 = gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=4.0, mode="wrap")
    clouds = np.clip((0.6 * c1 / max(1e-6, c1.std()) + 0.4 * c2 / max(1e-6, c2.std())) * 0.45 + 0.28, 0.0, 1.0).astype(np.float32)

    cities_raw = gaussian_filter((rng.random((h, w)) > 0.965).astype(np.float32), sigma=1.2, mode="wrap")
    cities = np.clip(cities_raw * 6.0 * land, 0.0, 1.0).astype(np.float32)
    return land, clouds, cities


EARTH_LAND, EARTH_CLOUDS, EARTH_CITIES = _build_earth_textures()


@dataclass(frozen=True)
class NewYearConfig:
    """Configuration for standalone 1080x1152 60 FPS New Year 2027 pools ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 16.0
    cols: int = 180
    trail: float = 0.28
    bloom: float = 0.54
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _generate_firework_audio(wav_path: Path, duration: float = 16.0, sr: int = 44100) -> Path:
    """Synthesize countdown ticks + firework booms & crackles."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    fade_env = np.minimum(1.0, t / 0.25) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 1.8))

    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(2027)
    for bt, _, _, _ in BURSTS:
        i0 = int(round(bt * sr))
        bn = min(int(round(0.70 * sr)), n - i0)
        if bn <= 0:
            continue
        bt_arr = np.arange(bn, dtype=np.float32) / sr
        boom = np.sin(2.0 * math.pi * (88.0 - 45.0 * bt_arr) * bt_arr) * np.exp(-bt_arr * 8.5) * 0.26
        crackle = rng.normal(0.0, 1.0, bn).astype(np.float32) * np.exp(-bt_arr * 11.0) * 0.12
        left[i0 : i0 + bn] += boom + crackle * 0.9
        right[i0 : i0 + bn] += boom + crackle * 1.1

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


def _countdown_envelope(t_sec: float, duration: float) -> tuple[float, float, float]:
    """Return (celebration_intensity [0..1], drop_flash [0..1], master_fade [0..1])."""
    drop_flash = 0.0
    if 3.95 <= t_sec < 5.05:
        drop_flash = math.sin(((t_sec - 3.95) / 1.10) * math.pi) ** 1.3

    if t_sec < 4.0:
        cel = 0.15 + 0.25 * _smoothstep(t_sec / 4.0)
    elif t_sec < 13.6:
        cel = 0.78 + 0.22 * _smoothstep((t_sec - 4.0) / 1.5)
    else:
        cel = max(0.05, 1.0 - _smoothstep((t_sec - 13.6) / max(0.1, duration - 13.6)))

    master_fade = 1.0 if t_sec < 14.0 else 1.0 - _smoothstep((t_sec - 14.0) / max(0.1, duration - 14.0))
    return cel, drop_flash, master_fade


def _render_earth_globe(un: np.ndarray, vn: np.ndarray, t_sec: float, cel: float, drop_flash: float) -> np.ndarray:
    """Render 3D spinning Earth with FBM coastlines, drifting clouds, night cities & Fresnel rim."""
    cx, cy, rad = 0.50, 0.54, 0.248 + 0.014 * drop_flash
    dx = un - cx
    dy = (vn - cy) * (1152.0 / 1080.0)
    r2 = dx * dx + dy * dy
    inside = r2 < (rad * rad)

    nx = np.where(inside, dx / rad, 0.0)
    ny = np.where(inside, dy / rad, 0.0)
    nz = np.where(inside, np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny)), 0.0)

    lon = np.arctan2(nx, nz) + t_sec * 0.46
    lat = np.arcsin(np.clip(ny, -1.0, 1.0))

    mh, mw = EARTH_LAND.shape
    gu = ((lon / (2.0 * math.pi)) % 1.0) * (mw - 1)
    gv = ((lat / math.pi + 0.5) * (mh - 1)).clip(0.0, mh - 1.001)
    cu = (((lon + t_sec * 0.12) / (2.0 * math.pi)) % 1.0) * (mw - 1)

    land = _bilinear_warp(EARTH_LAND, gu, gv)
    clouds = _bilinear_warp(EARTH_CLOUDS, cu, gv)
    cities = _bilinear_warp(EARTH_CITIES, gu, gv)

    diff = np.clip(0.55 * nx - 0.28 * ny + 0.78 * nz, 0.0, 1.0)
    night = np.clip(1.0 - diff * 1.45, 0.0, 1.0)
    spec = np.power(np.clip(0.32 * nx - 0.18 * ny + 0.93 * nz, 0.0, 1.0), 18.0) * (1.0 - land) * (1.0 - clouds * 0.7)
    fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.4)
    city_glow = cities * (0.25 + 0.75 * night) * (0.45 + 0.65 * cel)

    r_ch = np.where(inside, land * (36.0 + 110.0 * diff) + (1.0 - land) * (10.0 + 28.0 * diff) + clouds * (25.0 + 155.0 * diff) + spec * 120.0 + fresnel * 95.0 + city_glow * 255.0, 0.0)
    g_ch = np.where(inside, land * (115.0 + 125.0 * diff) + (1.0 - land) * (42.0 + 115.0 * diff) + clouds * (32.0 + 165.0 * diff) + spec * 165.0 + fresnel * 195.0 + city_glow * 205.0, 0.0)
    b_ch = np.where(inside, land * (75.0 + 65.0 * diff) + (1.0 - land) * (115.0 + 135.0 * diff) + clouds * (40.0 + 175.0 * diff) + spec * 210.0 + fresnel * 255.0 + city_glow * 90.0, 0.0)

    dist_edge = np.maximum(0.0, np.sqrt(r2) - rad)
    halo = np.where(~inside, np.exp(-((dist_edge / 0.052) ** 2)) * (0.50 + 0.50 * cel), 0.0)
    if 3.98 <= t_sec < 5.3:
        r_wave = rad + ((t_sec - 3.98) / 1.32) * 0.34
        wave_ring = np.exp(-(((np.sqrt(r2) - r_wave) / 0.016) ** 2)) * (1.0 - (t_sec - 3.98) / 1.32) * 0.95
    else:
        wave_ring = 0.0
    rgb = np.stack([r_ch + halo * 115.0 + wave_ring * 255.0, g_ch + halo * 205.0 + wave_ring * 220.0, b_ch + halo * 255.0 + wave_ring * 135.0], axis=2)
    return np.clip(rgb, 0.0, 255.0).astype(np.float32)


def _fireworks_and_stars(un: np.ndarray, vn: np.ndarray, rows: int, cols: int, t_sec: float, cel: float) -> np.ndarray:
    """Render twinkling starfield + launching rockets & 84-spark comet-trail fireworks."""
    rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    for k in range(85):
        su = 0.04 + (k * 0.137) % 0.92
        sv = 0.08 + (k * 0.211) % 0.84
        tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t_sec * (2.2 + (k % 5) * 0.7) + k))
        c = int(round(su * (cols - 1)))
        r = int(round(sv * (rows - 1)))
        if 1 <= r < rows - 1 and 1 <= c < cols - 1:
            br = tw * (0.45 + 0.45 * cel)
            rgb[r, c, 0] = max(rgb[r, c, 0], 195.0 * br)
            rgb[r, c, 1] = max(rgb[r, c, 1], 225.0 * br)
            rgb[r, c, 2] = max(rgb[r, c, 2], 255.0 * br)

    for idx, (bt, bx, by, col) in enumerate(BURSTS):
        if bt - 0.42 <= t_sec < bt:
            u_launch = (t_sec - (bt - 0.42)) / 0.42
            for tail in range(10):
                tt = max(0.0, u_launch - tail * 0.03)
                ty = 0.92 - (0.92 - by) * (tt ** 0.85)
                tx = bx + 0.004 * math.sin(tt * 14.0 + idx)
                c = int(round(tx * (cols - 1)))
                r = int(round(ty * (rows - 1)))
                if 1 <= r < rows - 1 and 1 <= c < cols - 1:
                    f_t = (1.0 - tail / 10.0) * 0.95
                    rgb[r, c, 0] = max(rgb[r, c, 0], 255.0 * f_t)
                    rgb[r, c, 1] = max(rgb[r, c, 1], 220.0 * f_t)
                    rgb[r, c, 2] = max(rgb[r, c, 2], 140.0 * f_t)
            continue

        age = t_sec - bt
        if age < 0.0 or age > 2.10:
            continue
        fade = (1.0 - age / 2.10) ** 1.25
        if age < 0.30:
            fd = np.hypot(un - bx, (vn - by) * (1152.0 / 1080.0))
            flash = np.exp(-((fd / 0.055) ** 2)) * (1.0 - age / 0.30)
            for ch_i in range(3):
                rgb[:, :, ch_i] += flash * (255.0 * 0.35 + col[ch_i] * 0.75)

        for s in range(84):
            ang = s * (2.0 * math.pi / 84.0) + idx * 0.31
            spd = 0.16 + (s % 5) * 0.055
            for step in range(9):
                t_s = max(0.0, age - step * 0.032)
                sx = bx + math.cos(ang) * spd * t_s
                sy = by + math.sin(ang) * spd * t_s + 0.085 * t_s * t_s
                c = int(round(sx * (cols - 1)))
                r = int(round(sy * (rows - 1)))
                if 1 <= r < rows - 1 and 1 <= c < cols - 1:
                    tf = fade * (1.0 - step / 9.0) * 1.25
                    hot = 1.0 if step <= 1 and age < 0.55 else 0.0
                    for dr, dc, w_sub in ((0, 0, 1.0), (0, 1, 0.55), (1, 0, 0.55)) if step == 0 else ((0, 0, 1.0),):
                        rr2, cc2 = r + dr, c + dc
                        if 1 <= rr2 < rows - 1 and 1 <= cc2 < cols - 1:
                            for ch_i in range(3):
                                val = (col[ch_i] * (1.0 - 0.35 * hot) + 255.0 * 0.35 * hot) * tf * w_sub
                                rgb[rr2, cc2, ch_i] = max(rgb[rr2, cc2, ch_i], val)

    return np.clip(rgb, 0.0, 255.0)


def _load_multilingual_fonts() -> dict[str, ImageFont.ImageFont]:
    win_f = Path(r"C:\Windows\Fonts")
    def _try(names: tuple[str, ...], size: int) -> ImageFont.ImageFont:
        for nm in names:
            p = win_f / nm
            if p.exists():
                return ImageFont.truetype(str(p), size)
        return ImageFont.load_default()
    return {
        "lat": _try(("consolab.ttf", "segoeuib.ttf", "arialbd.ttf"), 32),
        "jp": _try(("msgothic.ttc", "meiryob.ttc", "arialbd.ttf"), 30),
        "kr": _try(("malgunbd.ttf", "malgun.ttf", "arialbd.ttf"), 30),
        "in": _try(("Nirmala.ttc", "arialbd.ttf"), 30),
        "big": _try(("consolab.ttf", "arialbd.ttf"), 112),
        "sub": _try(("consolab.ttf", "arialbd.ttf"), 34),
    }


def _load_greeting_images() -> dict[str, Image.Image]:
    out: dict[str, Image.Image] = {}
    for name in ("ar.png", "bn.png"):
        p = GREETINGS_DIR / name
        if p.exists():
            with Image.open(p) as im:
                rgba = im.convert("RGBA")
                bbox = rgba.getbbox()
                out[name] = rgba.crop(bbox) if bbox else rgba
    return out


def _draw_celebration_overlay(
    top_rgb: np.ndarray,
    t_sec: float,
    master_fade: float,
    fonts: dict[str, ImageFont.ImageFont],
    greeting_imgs: dict[str, Image.Image],
) -> np.ndarray:
    """Draw countdown digits, glowing multilingual greetings, and 2027 finale."""
    if master_fade <= 0.02:
        return top_rgb

    overlay = Image.new("RGBA", (1080, 1152), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if t_sec < 4.0:
        txt = "2026" if t_sec < 1.2 else ("3" if t_sec < 2.15 else ("2" if t_sec < 3.10 else "1"))
        tw = draw.textlength(txt, font=fonts["big"])
        draw.text(((1080 - tw) * 0.5, 195), txt, font=fonts["big"], fill=(255, 225, 125, int(235 * master_fade)))
    else:
        for text, fkey, ang_deg, rad_frac, t_start, col in GREETINGS:
            age = t_sec - t_start
            if age < 0.0 or age > 2.40:
                continue
            life = age / 2.40
            a = int(255 * math.sin(life * math.pi) * master_fade)
            if a <= 8:
                continue
            ang = math.radians(ang_deg + age * 4.5)
            drift = rad_frac + life * 0.06
            gx = 540.0 + math.cos(ang) * drift * 1080.0
            gy = 620.0 + math.sin(ang) * drift * 920.0 - age * 18.0
            if fkey == "img":
                gim = greeting_imgs.get(text)
                if gim is None:
                    continue
                gw, gh = gim.size
                px = int(max(84.0, min(1080.0 - 84.0 - gw, gx - gw * 0.5)))
                py = int(max(145.0, min(1060.0 - gh, gy)))
                r_ch, g_ch, b_ch, al = gim.split()
                overlay.alpha_composite(Image.merge("RGBA", (r_ch, g_ch, b_ch, al.point(lambda v: int(v * a / 255.0)))), (px, py))
            else:
                fnt = fonts[fkey]
                tw = draw.textlength(text, font=fnt)
                px = max(84.0, min(1080.0 - 84.0 - tw, gx - tw * 0.5))
                py = max(145.0, min(1060.0, gy))
                draw.text((px, py), text, font=fnt, fill=(col[0], col[1], col[2], a))

        if t_sec >= 12.2:
            a_int = int(255 * min(1.0, (t_sec - 12.2) / 0.8) * master_fade)
            title, sub = "2027", "HAPPY NEW YEAR · MUTLU YILLAR"
            tw1, tw2 = draw.textlength(title, font=fonts["big"]), draw.textlength(sub, font=fonts["sub"])
            draw.text(((1080 - tw1) * 0.5, 200), title, font=fonts["big"], fill=(255, 228, 130, a_int))
            draw.text(((1080 - tw2) * 0.5, 325), sub, font=fonts["sub"], fill=(145, 230, 255, a_int))

    glow = overlay.filter(ImageFilter.GaussianBlur(radius=6))
    comp = Image.alpha_composite(Image.fromarray(top_rgb).convert("RGBA"), glow)
    comp = Image.alpha_composite(comp, overlay)
    return np.asarray(comp.convert("RGB"), dtype=np.uint8)


def _build_frame(
    t_sec: float,
    duration: float,
    cols: int,
    rows: int,
    atlas: np.ndarray,
    pool_size: int,
    trail_buf: np.ndarray | None,
    trail_decay: float,
    f_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite 3D Earth + fireworks in 4-layer CHAR_POOLS mode."""
    cel, drop_flash, master_fade = _countdown_envelope(t_sec, duration)
    un = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    vn = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]

    earth_rgb = _render_earth_globe(un, vn, t_sec, cel, drop_flash)
    fw_rgb = _fireworks_and_stars(un, vn, rows, cols, t_sec, cel)
    comp_rgb = np.clip((earth_rgb + fw_rgb) * master_fade, 0.0, 255.0).astype(np.float32)

    grid_lum = (0.299 * comp_rgb[:, :, 0] + 0.587 * comp_rgb[:, :, 1] + 0.114 * comp_rgb[:, :, 2]).astype(np.float32)
    if trail_buf is not None:
        grid_lum = np.maximum(grid_lum, trail_buf * trail_decay * master_fade)
    next_trail = grid_lum.copy()

    indices = np.where(grid_lum <= 6.0, 0, np.clip((grid_lum / 255.0 * (pool_size - 1)).astype(np.int32), 1, pool_size - 1))
    rr, cc = np.meshgrid(np.arange(rows, dtype=np.int32), np.arange(cols, dtype=np.int32), indexing="ij")
    indices = _apply_pool_shimmer(indices, grid_lum, rr, cc, f_idx // 3, pool_size)

    cell_rgb = np.clip(comp_rgb, 0, 255).astype(np.uint8)
    glyph_masks = atlas[indices].astype(np.float32) / 255.0
    tiles = (cell_rgb[:, :, None, None, :] * glyph_masks[:, :, :, :, None]).astype(np.uint8)
    cell_h, cell_w = atlas.shape[1], atlas.shape[2]
    frame = tiles.transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)

    canvas = np.zeros((1152, 1080, 3), dtype=np.uint8)
    canvas[: min(1152, frame.shape[0]), : min(1080, frame.shape[1])] = frame[: min(1152, frame.shape[0]), : min(1080, frame.shape[1])]
    canvas = _apply_bloom(canvas, strength=(0.54 + 0.20 * cel + 0.28 * drop_flash) * master_fade)
    return canvas, next_trail


def render_video(cfg: NewYearConfig, out_path: Path, preview_only: bool = False) -> Path:
    """Render standalone 1080x1152 60 FPS New Year 2027 ASCII video."""
    font_bold = find_monospace_font(ROOT, bold=True)
    fonts = _load_multilingual_fonts()
    greeting_imgs = _load_greeting_images()

    pool_chars = "".join(CHAR_POOLS)
    cell_w = max(3, cfg.width // cfg.cols)
    cell_h = 8
    rows = cfg.height // cell_h
    atlas = _build_glyph_mask_atlas(pool_chars, font_bold, cell_w, cell_h)

    if preview_only:
        frame_rgb, _ = _build_frame(6.6, cfg.duration, cfg.cols, rows, atlas, len(pool_chars), None, cfg.trail, 396)
        frame_rgb = _draw_celebration_overlay(frame_rgb, 6.6, 1.0, fonts, greeting_imgs)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame_rgb).save(out_path)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out_path.with_suffix(".wav")
    _generate_firework_audio(wav_path, duration=cfg.duration)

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
        _, _, master_fade = _countdown_envelope(t_sec, cfg.duration)
        frame_rgb, trail_buf = _build_frame(
            t_sec, cfg.duration, cfg.cols, rows, atlas, len(pool_chars), trail_buf, cfg.trail, f_idx
        )
        frame_rgb = _draw_celebration_overlay(frame_rgb, t_sec, master_fade, fonts, greeting_imgs)
        proc.stdin.write(frame_rgb.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render standalone 1080x1152 60 FPS New Year 2027 pools ASCII video.")
    parser.add_argument("--out", type=Path, default=Path("output/new_year_2027.mp4"))
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--preview", action="store_true", help="Render single preview PNG instead of video.")
    args = parser.parse_args()

    cfg = NewYearConfig(duration=args.duration, fps=args.fps)
    out = ROOT / args.out
    res = render_video(cfg, out, preview_only=args.preview)
    print(f"Created: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
