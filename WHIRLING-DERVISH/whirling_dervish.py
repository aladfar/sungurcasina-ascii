"""9:16 split-screen 3D Whirling Sufi Dervish (Semazen) ASCII-in-motion renderer (JIN2 POOLS mode)."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ascii_animator import (
    EDGE_CHARS,
    JIN2_POOLS,
    PALETTES,
    _apply_bloom,
    _apply_edge_chars,
    _apply_pool_shimmer,
    _build_glyph_mask_atlas,
    _draw_syntax_line,
    find_monospace_font,
)


@dataclass(frozen=True)
class DervishConfig:
    """Configuration for 9:16 3D Whirling Dervish ASCII video."""

    width: int = 1080
    height: int = 1920
    fps: int = 60
    duration: float = 14.0
    cols: int = 156
    top_ratio: float = 0.60
    palette: str = "sistine"
    bloom: float = 0.58
    trail: float = 0.42
    dither: float = 0.05
    hud_brand: str = "sungurcasina"
    code_title: str = "whirling_dervish.py"
    crf: int = 18
    preset: str = "medium"


def _render_safe_code_strip(
    code_lines: list[str],
    width: int,
    line_h: int,
    font: ImageFont.ImageFont,
    accent: tuple[int, int, int],
) -> Image.Image:
    """Pre-render code lines with Reels/Shorts safe-zone margins (76px lineno, 134px code, 74 chars)."""
    total_h = max(1, len(code_lines) * line_h)
    strip = Image.new("RGB", (width, total_h), (6, 8, 10))
    draw = ImageDraw.Draw(strip)
    for idx, raw_line in enumerate(code_lines):
        y = idx * line_h + 2
        lineno = f"{idx + 1:3d}"
        draw.text((76, y), lineno, font=font, fill=(78, 88, 98))
        clean = raw_line.split("# type: ignore")[0].rstrip()
        trimmed = clean if len(clean) <= 74 else clean[:71] + "..."
        _draw_syntax_line(draw, 134, y, trimmed, font, accent)
    return strip


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _sample_dervish_cloud(
    spin_angle: float,
    arms_open: float,
    skirt_flare: float,
    t_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D point cloud (N, 3), normals (N, 3), and part tags (0=tennure, 1=vest/sash, 2=sikke/head, 3=arms)."""
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    tag_list: list[np.ndarray] = []

    # 1) Whirling Tennure (true concave trumpet flare: narrow waist -> sweeping outward hem)
    nv, nu = 62, 120
    vv = np.linspace(0.0, 1.0, nv, dtype=np.float32)  # 0=waist, 1=hem
    uu = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    vg, ug = np.meshgrid(vv, uu, indexing="ij")

    r_waist = 0.098
    r_hem = 0.20 + 0.62 * skirt_flare
    # Concave flare (sweeps outward toward hem, never ballooning in the middle)
    flare_profile = 0.28 * vg + 0.72 * (vg ** 1.75)
    fold_amp = (0.048 * skirt_flare + 0.012) * (vg ** 1.35)
    pleat = fold_amp * np.sin(14.0 * ug - spin_angle * 1.6)
    pleat_dr = 14.0 * fold_amp * np.cos(14.0 * ug - spin_angle * 1.6)
    r_skirt = r_waist + (r_hem - r_waist) * flare_profile + pleat
    # Flowing undulating hem wave at the bottom edge
    hem_wave = 0.025 * skirt_flare * (vg ** 2.5) * np.sin(5.0 * ug - spin_angle * 1.2)
    z_skirt = 0.10 - vg * (0.92 - 0.10 * skirt_flare) + hem_wave

    xs = r_skirt * np.cos(ug)
    ys = r_skirt * np.sin(ug)
    zs = z_skirt
    nx = np.cos(ug) - (pleat_dr / np.maximum(0.1, r_skirt)) * np.sin(ug)
    ny = np.sin(ug) + (pleat_dr / np.maximum(0.1, r_skirt)) * np.cos(ug)
    nz = np.full_like(nx, 0.24 + 0.32 * skirt_flare)
    n_skirt = np.stack([nx, ny, nz], axis=-1)
    n_skirt /= np.linalg.norm(n_skirt, axis=-1, keepdims=True) + 1e-8

    pts_list.append(np.stack([xs, ys, zs], axis=-1).reshape(-1, 3))
    nrm_list.append(n_skirt.reshape(-1, 3))
    tag_list.append(np.zeros(nv * nu, dtype=np.int32))

    # 2) Cinched Waist Sash (kemer) + Tailored V-Shaped Destegul Torso + Slender Neck
    nv_t, nu_t = 30, 56
    vt = np.linspace(0.0, 1.0, nv_t, dtype=np.float32)
    ut = np.linspace(0.0, 2.0 * math.pi, nu_t, endpoint=False, dtype=np.float32)
    vtg, utg = np.meshgrid(vt, ut, indexing="ij")
    # Narrow waist (0.098) -> tailored V-taper to shoulders (0.168 at v=0.80) -> slope to slender neck (0.052)
    shoulder_profile = np.where(
        vtg < 0.80,
        0.098 + 0.070 * (vtg / 0.80),
        np.where(
            vtg < 0.90,
            0.168 - 0.116 * ((vtg - 0.80) / 0.10),
            0.052,
        ),
    )
    xt = shoulder_profile * np.cos(utg + spin_angle) * 1.24
    yt = shoulder_profile * np.sin(utg + spin_angle) * 0.68
    zt = 0.10 + vtg * 0.46
    nt = np.stack([np.cos(utg + spin_angle), np.sin(utg + spin_angle), np.full_like(xt, 0.16)], axis=-1)
    pts_list.append(np.stack([xt, yt, zt], axis=-1).reshape(-1, 3))
    nrm_list.append(nt.reshape(-1, 3))
    # Tag 4 for dark waist sash (vtg < 0.14), 1 for tailored destegul vest, 5 for neck (vtg >= 0.90)
    torso_tags = np.where(vtg.reshape(-1) < 0.14, 4, np.where(vtg.reshape(-1) >= 0.90, 5, 1)).astype(np.int32)
    tag_list.append(torso_tags)

    # 3) Sculpted Head (jaw/face) + Tall Slender Felt Sikke with Rounded Dome Cap
    nv_h, nu_h = 16, 32
    vh = np.linspace(-1.0, 1.0, nv_h, dtype=np.float32)
    uh = np.linspace(0.0, 2.0 * math.pi, nu_h, endpoint=False, dtype=np.float32)
    vhg, uhg = np.meshgrid(vh, uh, indexing="ij")
    rh = 0.068 * np.sqrt(np.maximum(0.0, 1.0 - vhg ** 2))
    xh0 = rh * np.cos(uhg + spin_angle) * 0.92
    yh0 = rh * np.sin(uhg + spin_angle) * 1.05
    zh0 = 0.082 + vhg * 0.085

    nv_s, nu_s = 24, 36
    vs = np.linspace(0.0, 1.0, nv_s, dtype=np.float32)
    us = np.linspace(0.0, 2.0 * math.pi, nu_s, endpoint=False, dtype=np.float32)
    vsg, usg = np.meshgrid(vs, us, indexing="ij")
    # Tapered cylinder with smooth dome crown at top (vsg > 0.88)
    dome_t = np.clip((vsg - 0.88) / 0.12, 0.0, 1.0)
    r_sikke = 0.072 * (1.0 - 0.25 * vsg) * np.sqrt(np.maximum(0.04, 1.0 - dome_t ** 2))
    xs0 = r_sikke * np.cos(usg + spin_angle)
    ys0 = r_sikke * np.sin(usg + spin_angle)
    zs0 = 0.145 + vsg * 0.34

    head_x = np.concatenate([xh0.reshape(-1), xs0.reshape(-1)])
    head_y = np.concatenate([yh0.reshape(-1), ys0.reshape(-1)])
    head_z = np.concatenate([zh0.reshape(-1), zs0.reshape(-1)])
    head_tags = np.concatenate([np.full(nv_h * nu_h, 5, dtype=np.int32), np.full(nv_s * nu_s, 2, dtype=np.int32)])

    tilt = 0.22 * arms_open
    ct, st = math.cos(tilt), math.sin(tilt)
    xs_t = head_x * ct + head_z * st
    zs_t = -head_x * st + head_z * ct + 0.54
    cs, ss = math.cos(spin_angle * 0.18), math.sin(spin_angle * 0.18)
    xh = xs_t * cs - head_y * ss
    yh = xs_t * ss + head_y * cs
    nh = np.stack([head_x, head_y, np.full_like(xh, 0.08)], axis=-1)
    nh /= np.linalg.norm(nh, axis=-1, keepdims=True) + 1e-8
    pts_list.append(np.stack([xh, yh, zs_t], axis=-1))
    nrm_list.append(nh)
    tag_list.append(head_tags)

    # 4) Two Flowing Arms with Draped Sleeves + Natural Elbow Curve + Open Palms
    n_arm, n_circ = 30, 16
    ta = np.linspace(0.0, 1.0, n_arm, dtype=np.float32)[:, None]
    ca_arr = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False, dtype=np.float32)[None, :]
    for side in (1.0, -1.0):  # +1 = right arm (up), -1 = left arm (down)
        niyaz_x = side * (0.17 - 0.26 * ta)
        niyaz_y = 0.14 + 0.04 * np.sin(ta * math.pi)
        niyaz_z = 0.46 - 0.14 * ta

        sema_x = side * (0.17 + 0.53 * ta)
        sema_y = 0.055 * np.sin(ta * math.pi)
        sema_z = 0.46 + side * 0.20 * (ta ** 1.15) - 0.03 * np.sin(ta * math.pi)

        ax0 = niyaz_x * (1.0 - arms_open) + sema_x * arms_open
        ay0 = niyaz_y * (1.0 - arms_open) + sema_y * arms_open
        az0 = niyaz_z * (1.0 - arms_open) + sema_z * arms_open

        # Sleeve drapes downward under gravity (bottom edge hangs lower) before narrowing to wrist & hand
        r_arm = np.where(ta < 0.80, 0.042 + 0.036 * np.sin((ta / 0.80) * math.pi * 0.65), 0.030)
        drape_drop = np.where(ta < 0.80, 0.032 * (ta / 0.80) * np.maximum(0.0, -np.sin(ca_arr)), 0.0)
        ax_l = ax0
        ay_l = ay0 + r_arm * np.cos(ca_arr)
        az_l = az0 + r_arm * np.sin(ca_arr) - drape_drop

        cs_a, ss_a = math.cos(spin_angle), math.sin(spin_angle)
        ax_w = ax_l * cs_a - ay_l * ss_a
        ay_w = ax_l * ss_a + ay_l * cs_a
        na_base = np.stack(
            [
                -ss_a * np.cos(ca_arr),
                cs_a * np.cos(ca_arr),
                np.sin(ca_arr),
            ],
            axis=-1,
        )
        na_w = np.broadcast_to(na_base, ax_w.shape + (3,))
        arm_tags = np.where(ta.repeat(n_circ, axis=1).reshape(-1) > 0.82, 5, 3).astype(np.int32)
        pts_list.append(np.stack([ax_w, ay_w, az_l], axis=-1).reshape(-1, 3))
        nrm_list.append(na_w.reshape(-1, 3))
        tag_list.append(arm_tags)

    return (
        np.concatenate(pts_list, axis=0).astype(np.float32),
        np.concatenate(nrm_list, axis=0).astype(np.float32),
        np.concatenate(tag_list, axis=0),
    )


def render_whirling_dervish_video(
    output_video: Path,
    config: DervishConfig = DervishConfig(),
    project_root: Path | None = None,
) -> Path:
    """Render 9:16 3D Whirling Dervish (Niyaz -> Sema -> Cosmic Galaxy Spiral) in JIN2 POOLS mode."""
    root = project_root or Path(__file__).resolve().parents[2]
    pal = PALETTES.get(config.palette, PALETTES["sistine"])
    hud_col: tuple[int, int, int] = pal["hud"]  # type: ignore[assignment]
    accent_col: tuple[int, int, int] = pal["accent"]  # type: ignore[assignment]
    hl_bg: tuple[int, int, int] = pal["highlight_bg"]  # type: ignore[assignment]

    font_bold = find_monospace_font(root, bold=True)
    font_reg = find_monospace_font(root, bold=False)

    top_h = int(round(config.height * config.top_ratio))
    bot_h = config.height - top_h

    cell_w = max(3, config.width // config.cols)
    cell_h = max(5, int(round(cell_w * 1.75)))
    cell_aspect = cell_w / cell_h
    rows = top_h // cell_h
    grid_w = config.cols * cell_w
    grid_h = rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = (top_h - grid_h) // 2

    # JIN2 4-tier character pools + directional edge chars
    ramp_chars = "".join(JIN2_POOLS)
    pool_bounds: list[tuple[int, int]] = []
    off = 0
    for p_str in JIN2_POOLS:
        pool_bounds.append((off, off + len(p_str)))
        off += len(p_str)
    n_levels = len(ramp_chars)
    mask_atlas = _build_glyph_mask_atlas(ramp_chars + "".join(EDGE_CHARS), font_bold, cell_w, cell_h)

    hud_font = ImageFont.truetype(str(font_bold), 24) if font_bold else ImageFont.load_default()
    code_font = ImageFont.truetype(str(font_reg), 19) if font_reg else ImageFont.load_default()
    code_line_h = 27

    self_path = Path(__file__).resolve()
    raw_code = self_path.read_text(encoding="utf-8").splitlines()
    code_strip = _render_safe_code_strip(raw_code, config.width, code_line_h, code_font, accent_col)
    code_strip_arr = np.asarray(code_strip, dtype=np.uint8)

    def _find_line(needle: str, fallback: int, start: int = 0) -> int:
        for idx in range(start, len(raw_code)):
            if needle in raw_code[idx]:
                return idx
        return min(fallback, max(0, len(raw_code) - 1))

    sec_lines = [
        _find_line("def _sample_dervish_cloud", 65, start=30),
        _find_line("1) Whirling Tennure", 75, start=75),
        _find_line("4) Two Flowing Arms", 170, start=160),
        _find_line("Cosmic Galaxy Spiral", 440, start=350),
    ]

    total_frames = int(round(config.duration * config.fps))
    output_video.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{config.width}x{top_h}",
        "-r",
        str(config.fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        config.preset,
        "-crf",
        str(config.crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_video),
    ]

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    yy, xx = np.mgrid[0:rows, 0:config.cols]
    rng = np.random.default_rng(77)
    bayer_4x2 = np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0
    bayer_cell = np.tile(bayer_4x2, ((rows + 3) // 4, (config.cols + 1) // 2))[:rows, : config.cols]

    # Precomputed M81-style spiral galaxy whose 2 arms start directly along the dervish's 2 arms (0 & pi)
    n_gal = 7600
    n_core = 1900
    gal_is_core = np.arange(n_gal) < n_core
    gal_arm = rng.integers(0, 2, size=n_gal)
    gal_r = np.where(
        gal_is_core,
        np.abs(rng.normal(0.0, 0.36, size=n_gal)),
        0.18 + (rng.uniform(0.0, 1.0, size=n_gal) ** 0.85) * 3.7,
    )
    arm_spread = np.where(
        gal_is_core,
        rng.uniform(0.0, 2.0 * math.pi, size=n_gal),
        rng.normal(0.0, 0.22, size=n_gal) * (0.65 + 0.35 * gal_r / 3.9),
    )
    # Exact 0 & pi alignment along the dervish's outstretched arms (r <= 0.72), curving outward beyond fingertips
    gal_ang0 = np.where(
        gal_is_core,
        arm_spread,
        gal_arm * math.pi + 2.45 * np.log(np.maximum(1.0, gal_r / 0.72)) + arm_spread,
    )
    gal_z0 = np.where(gal_is_core, rng.normal(0.0, 0.14, size=n_gal), rng.normal(0.0, 0.04, size=n_gal)) + 0.18
    # Bright core + H-II star-forming knots along the arms + soft outer disk haze
    is_knot = (~gal_is_core) & (rng.random(n_gal) < 0.28)
    gal_lum0 = np.where(
        gal_is_core,
        rng.uniform(210.0, 255.0, size=n_gal),
        np.where(is_knot, rng.uniform(195.0, 248.0, size=n_gal), rng.uniform(115.0, 185.0, size=n_gal)),
    ).astype(np.float32)

    # 9 foreground M81 galaxies + 311 colorful JWST deep-field galaxies filling the sky on zoom-out
    n_bg_gals = 320
    inner_centers = np.array(
        [
            [-8.8, 10.2, -3.5],
            [9.2, 9.4, -4.2],
            [-9.6, -8.8, -2.5],
            [8.6, -9.6, -3.8],
            [-2.4, 14.2, -5.0],
            [3.2, -13.8, -4.5],
            [-11.8, 1.4, -3.2],
            [11.4, -1.2, -2.8],
            [0.6, 8.8, -6.0],
        ],
        dtype=np.float32,
    )
    outer_centers = rng.uniform([-85.0, -110.0, -55.0], [85.0, 110.0, 14.0], size=(n_bg_gals - 9, 3)).astype(np.float32)
    for oi in range(outer_centers.shape[0]):
        if np.hypot(outer_centers[oi, 0], outer_centers[oi, 1]) < 14.0:
            outer_centers[oi, 0] += 16.0 if outer_centers[oi, 0] >= 0 else -16.0
    bg_centers = np.concatenate([inner_centers, outer_centers], axis=0)
    bg_scales = np.concatenate(
        [
            np.array([0.82, 0.72, 0.76, 0.68, 0.62, 0.65, 0.70, 0.74, 0.58], dtype=np.float32),
            rng.uniform(0.85, 2.35, size=n_bg_gals - 9).astype(np.float32),
        ]
    )
    n_bg_pts = 180
    bg_is_core = np.arange(n_bg_pts)[None, :] < 55
    bg_r = (
        np.where(
            bg_is_core,
            np.abs(rng.normal(0.0, 0.24, size=(n_bg_gals, n_bg_pts))),
            0.14 + rng.uniform(0.0, 1.0, size=(n_bg_gals, n_bg_pts)) * 1.65,
        )
        * bg_scales[:, None]
    )
    bg_arm = rng.integers(0, 2, size=(n_bg_gals, n_bg_pts))
    bg_ang0 = np.where(
        bg_is_core,
        rng.uniform(0.0, 2.0 * math.pi, size=(n_bg_gals, n_bg_pts)),
        bg_arm * math.pi + 2.4 * np.log1p(bg_r * 2.6) + rng.normal(0.0, 0.24, size=(n_bg_gals, n_bg_pts)),
    )
    bg_dir = rng.choice([-1.0, 1.0], size=n_bg_gals)
    bg_tilts = rng.uniform(-0.75, 0.75, size=(n_bg_gals, 2)).astype(np.float32)
    bg_pull_delay = rng.uniform(0.0, 0.38, size=n_bg_gals).astype(np.float32)
    bg_swirl = rng.uniform(1.2, 2.8, size=n_bg_gals).astype(np.float32) * bg_dir
    # JWST Deep Field galaxy color themes: amber-orange, golden, rose-red, sapphire-blue, warm-violet
    jwst_themes = np.array(
        [
            [255.0, 162.0, 78.0],   # warm amber-orange
            [255.0, 218.0, 128.0],  # golden-yellow
            [255.0, 108.0, 122.0],  # rose-red
            [148.0, 202.0, 255.0],  # sapphire-blue
            [232.0, 152.0, 245.0],  # cosmic violet-pink
        ],
        dtype=np.float32,
    )
    bg_theme_idx = rng.integers(0, len(jwst_themes), size=n_bg_gals)

    # Vast 3D JWST starfield (9,500 colorful stars so galaxies stay crisp before converging to 1 point)
    n_stars = 9500
    star_pts = rng.uniform([-98.0, -125.0, -65.0], [98.0, 125.0, 18.0], size=(n_stars, 3)).astype(np.float32)
    star_lum = rng.uniform(155.0, 255.0, size=n_stars).astype(np.float32)
    star_twinkle = rng.uniform(0.0, 2.0 * math.pi, size=n_stars).astype(np.float32)
    star_pull_delay = rng.uniform(0.0, 0.42, size=n_stars).astype(np.float32)
    star_swirl = rng.uniform(1.0, 3.2, size=n_stars).astype(np.float32) * rng.choice([-1.0, 1.0], size=n_stars)
    star_palette = np.array(
        [
            [255.0, 238.0, 215.0],  # crisp warm white
            [175.0, 212.0, 255.0],  # JWST diffraction blue-white
            [255.0, 182.0, 112.0],  # amber star
            [255.0, 138.0, 155.0],  # rose star
        ],
        dtype=np.float32,
    )
    star_rgb = star_palette[rng.integers(0, len(star_palette), size=n_stars)]

    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    header_h = 54
    visible_code_h = bot_h - header_h
    max_scroll = max(0, code_strip_arr.shape[0] - visible_code_h)

    light_dir = np.array([-0.40, -0.55, 0.72], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    try:
        spin_angle = 0.0
        dt_frame = 1.0 / config.fps
        for frame_idx in range(total_frames):
            t_sec = frame_idx / config.fps
            t_norm = frame_idx / max(1, total_frames - 1)

            # 5-act choreography: Niyaz (0..0.14) -> Sema (0.14..0.36) -> Core Morph (0.30..0.64) -> Deep Field (0.58..0.84) -> Single Point (0.84..1.0)
            arms_open = _smoothstep((t_norm - 0.12) / 0.14)
            skirt_flare = _smoothstep((t_norm - 0.14) / 0.20)
            morph_prog = _smoothstep((t_norm - 0.30) / 0.34)
            galaxy_prog = _smoothstep((t_norm - 0.34) / 0.38)
            deep_zoom = _smoothstep((t_norm - 0.58) / 0.24)
            unity_prog = _smoothstep((t_norm - 0.84) / 0.12)
            u_pull = 1.0 - (unity_prog ** 1.35)

            spin_speed = 0.25 + 2.15 * _smoothstep((t_norm - 0.12) / 0.26)
            spin_angle += spin_speed * dt_frame

            if t_norm < 0.14:
                stage_label = "niyaz   stillness"
            elif t_norm < 0.36:
                stage_label = "sema   whirling"
            elif t_norm < 0.62:
                stage_label = "cosmos   spiral core"
            elif t_norm < 0.86:
                stage_label = "cosmos   infinite"
            else:
                stage_label = "oneness"

            # Camera zooms way out through the JWST Deep Field until the multitude fills the screen
            cosmos_zoom = _smoothstep((t_norm - 0.44) / 0.54)
            cam_dist = 2.60 + cosmos_zoom * 76.0
            cam_pitch = -1.28 + galaxy_prog * 0.46 + deep_zoom * 0.30
            cp, sp = math.cos(cam_pitch), math.sin(cam_pitch)
            rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)

            pts, nrms, tags = _sample_dervish_cloud(spin_angle, arms_open, skirt_flare, t_sec)
            if morph_prog > 0.001:
                # Gently compact the spinning dervish toward the galaxy core plane (+0.18)
                core_scale = 1.0 - 0.58 * (morph_prog ** 1.4)
                pts[:, 0] *= core_scale
                pts[:, 1] *= core_scale
                pts[:, 2] = pts[:, 2] * (1.0 - 0.68 * (morph_prog ** 1.4)) + 0.18 * (morph_prog ** 1.4)
            pts_cam = pts @ rx.T
            nrms_cam = nrms @ rx.T
            ndotl = np.clip(np.abs(np.sum(nrms_cam * light_dir[None, :], axis=1)), 0.0, 1.0)

            ss_w, ss_h = config.cols * 2, rows * 2
            ss_lum = np.zeros((ss_h, ss_w), dtype=np.float32)
            ss_rgb = np.zeros((ss_h, ss_w, 3), dtype=np.float32)

            # Deep-space starfield: stars multiply across the sky, then spiral-stream unevenly into the center orb
            if galaxy_prog > 0.05:
                active_stars = int(900 + (n_stars - 900) * _smoothstep((t_norm - 0.60) / 0.24))
                if unity_prog > 0.001:
                    s_prog = np.clip((unity_prog - star_pull_delay[:active_stars]) / 0.58, 0.0, 1.0)
                    s_ease = s_prog * s_prog * (3.0 - 2.0 * s_prog)
                    s_pull = 1.0 - (s_ease ** 1.25)
                    sw_a = s_ease * star_swirl[:active_stars]
                    c_sw, s_sw = np.cos(sw_a), np.sin(sw_a)
                    sp0 = star_pts[:active_stars]
                    sx_p = (sp0[:, 0] * c_sw - sp0[:, 1] * s_sw) * s_pull
                    sy_p = (sp0[:, 0] * s_sw + sp0[:, 1] * c_sw) * s_pull
                    sz_p = sp0[:, 2] * s_pull
                    s_cam = np.stack([sx_p, sy_p, sz_p], axis=-1) @ rx.T
                else:
                    s_cam = star_pts[:active_stars] @ rx.T
                z_s = np.maximum(0.5, cam_dist - s_cam[:, 2])
                sc_s = ss_w * 0.86 / z_s
                sxi = np.rint(ss_w * 0.50 + s_cam[:, 0] * sc_s).astype(np.int32)
                syi = np.rint(ss_h * 0.44 - s_cam[:, 1] * sc_s * cell_aspect).astype(np.int32)
                s_ok = (sxi >= 0) & (sxi < ss_w - 1) & (syi >= 0) & (syi < ss_h - 1)
                if np.any(s_ok):
                    tw = 0.75 + 0.25 * np.sin(t_sec * 3.5 + star_twinkle[:active_stars][s_ok])
                    sl = star_lum[:active_stars][s_ok] * tw * _smoothstep((galaxy_prog - 0.05) / 0.35)
                    sx_v, sy_v = sxi[s_ok] & ~1, syi[s_ok] & ~1
                    sc_v = star_rgb[:active_stars][s_ok]
                    for oy in (0, 1):
                        for ox in (0, 1):
                            np.maximum.at(ss_lum, (sy_v + oy, sx_v + ox), sl)
                            ss_rgb[sy_v + oy, sx_v + ox] = sc_v

            # Subtle flat floor shadow ring (no confusing hourglass mirror cone)
            if galaxy_prog < 0.85:
                r_floor = 0.30 + 0.55 * skirt_flare
                f_ang = np.linspace(0.0, 2.0 * math.pi, 140, dtype=np.float32)
                f_pts = np.stack([r_floor * np.cos(f_ang), r_floor * np.sin(f_ang), np.full_like(f_ang, -0.86)], axis=-1) @ rx.T
                z_f = np.maximum(0.4, cam_dist - f_pts[:, 2])
                sc_f = ss_w * 0.86 / z_f
                fxi = np.rint(ss_w * 0.50 + f_pts[:, 0] * sc_f).astype(np.int32)
                fyi = np.rint(ss_h * 0.44 - f_pts[:, 1] * sc_f * cell_aspect).astype(np.int32)
                f_ok = (fxi >= 0) & (fxi < ss_w) & (fyi >= 0) & (fyi < ss_h)
                if np.any(f_ok):
                    np.maximum.at(ss_lum, (fyi[f_ok], fxi[f_ok]), 75.0 * (1.0 - galaxy_prog))
                    ss_rgb[fyi[f_ok], fxi[f_ok]] = (185.0, 165.0, 125.0)

            # Distant 3D-tilted galaxies filling the vast cosmos, then converging into one single point
            if deep_zoom > 0.01:
                outer_fade = _smoothstep((t_norm - 0.64) / 0.22)
                active_gals = 9 if outer_fade < 0.01 else n_bg_gals
                for gi in range(active_gals):
                    g_vis = deep_zoom if gi < 9 else outer_fade
                    if unity_prog > 0.001:
                        gp = min(1.0, max(0.0, (unity_prog - float(bg_pull_delay[gi])) / 0.60))
                        g_ease = gp * gp * (3.0 - 2.0 * gp)
                        g_pull = 1.0 - (g_ease ** 1.25)
                        g_sw = g_ease * float(bg_swirl[gi])
                    else:
                        g_pull, g_sw = 1.0, 0.0
                    ga = bg_ang0[gi] + spin_angle * bg_dir[gi]
                    lx = bg_r[gi] * np.cos(ga) * g_pull
                    ly = bg_r[gi] * np.sin(ga) * g_pull
                    lz = np.zeros_like(lx)
                    tx, ty = bg_tilts[gi, 0], bg_tilts[gi, 1]
                    ctx, stx = math.cos(tx), math.sin(tx)
                    cty, sty = math.cos(ty), math.sin(ty)
                    ly1 = ly * ctx - lz * stx
                    lz1 = ly * stx + lz * ctx
                    lx2 = lx * cty + lz1 * sty
                    lz2 = -lx * sty + lz1 * cty
                    cx0_g = bg_centers[gi, 0] * g_pull
                    cy0_g = bg_centers[gi, 1] * g_pull
                    cz0_g = bg_centers[gi, 2] * g_pull
                    if g_sw != 0.0:
                        cgs, sgs = math.cos(g_sw), math.sin(g_sw)
                        cx_g = cx0_g * cgs - cy0_g * sgs
                        cy_g = cx0_g * sgs + cy0_g * cgs
                    else:
                        cx_g, cy_g = cx0_g, cy0_g
                    g_cam = np.stack([cx_g + lx2, cy_g + ly1, cz0_g + lz2], axis=-1) @ rx.T
                    z_bg = np.maximum(0.4, cam_dist - g_cam[:, 2])
                    sc_bg = ss_w * 0.86 / z_bg
                    bxi = np.rint(ss_w * 0.50 + g_cam[:, 0] * sc_bg).astype(np.int32)
                    byi = np.rint(ss_h * 0.44 - g_cam[:, 1] * sc_bg * cell_aspect).astype(np.int32)
                    b_ok = (bxi >= 0) & (bxi < ss_w - 1) & (byi >= 0) & (byi < ss_h - 1)
                    if np.any(b_ok):
                        is_c = bg_is_core[0, b_ok]
                        core_boost = np.where(is_c, 255.0, 215.0) * g_vis
                        bx_v, by_v = bxi[b_ok], byi[b_ok]
                        arm_t = np.clip((bg_r[gi, b_ok] - 0.14) / (1.35 * bg_scales[gi]), 0.0, 1.0)[:, None]
                        if gi < 9:
                            bg_core = np.array([255.0, 224.0, 184.0], dtype=np.float32)
                            bg_mid = np.array([232.0, 145.0, 218.0], dtype=np.float32)
                            bg_outer = np.array([140.0, 165.0, 255.0], dtype=np.float32)
                            bg_col = np.where(arm_t < 0.5, bg_core * (1.0 - arm_t * 2.0) + bg_mid * (arm_t * 2.0), bg_mid * (1.0 - (arm_t - 0.5) * 2.0) + bg_outer * ((arm_t - 0.5) * 2.0))
                        else:
                            bg_core = np.array([255.0, 236.0, 210.0], dtype=np.float32)
                            bg_theme = jwst_themes[bg_theme_idx[gi]]
                            bg_col = bg_core * (1.0 - arm_t) + bg_theme * arm_t
                        np.maximum.at(ss_lum, (by_v, bx_v), core_boost)
                        ss_rgb[by_v, bx_v] = bg_col
                        if np.any(is_c):
                            for oy in (0, 1):
                                for ox in (0, 1):
                                    np.maximum.at(ss_lum, (by_v[is_c] + oy, bx_v[is_c] + ox), core_boost[is_c])
                                    ss_rgb[by_v[is_c] + oy, bx_v[is_c] + ox] = bg_col[is_c]

            # Cosmic Galaxy Spiral transformation slowly emerging from the spinning dervish
            if galaxy_prog > 0.01:
                g_ang = gal_ang0 + spin_angle
                r_scale = (0.15 + 0.85 * galaxy_prog) * u_pull
                gx = gal_r * np.cos(g_ang) * r_scale
                gy = gal_r * np.sin(g_ang) * r_scale
                gz = gal_z0 * (1.0 - 0.25 * galaxy_prog) * u_pull
                g_cam = np.stack([gx, gy, gz], axis=-1) @ rx.T
                z_g = np.maximum(0.4, cam_dist - g_cam[:, 2])
                sc_g = ss_w * 0.86 / z_g
                gxi = np.rint(ss_w * 0.50 + g_cam[:, 0] * sc_g).astype(np.int32)
                gyi = np.rint(ss_h * 0.44 - g_cam[:, 1] * sc_g * cell_aspect).astype(np.int32)
                g_ok = (gxi >= 0) & (gxi < ss_w - 1) & (gyi >= 0) & (gyi < ss_h - 11)
                if np.any(g_ok):
                    gl = gal_lum0[g_ok] * (galaxy_prog ** 1.45)
                    arm_t = np.clip((gal_r[g_ok] - 0.28) / 3.1, 0.0, 1.0)[:, None]
                    core_c = np.array([255.0, 226.0, 186.0], dtype=np.float32)
                    mid_c = np.array([238.0, 146.0, 222.0], dtype=np.float32)
                    outer_c = np.array([140.0, 162.0, 255.0], dtype=np.float32)
                    g_col = np.where(arm_t < 0.5, core_c * (1.0 - arm_t * 2.0) + mid_c * (arm_t * 2.0), mid_c * (1.0 - (arm_t - 0.5) * 2.0) + outer_c * ((arm_t - 0.5) * 2.0))
                    gx_v, gy_v = gxi[g_ok], gyi[g_ok]
                    np.maximum.at(ss_lum, (gy_v, gx_v), gl)
                    ss_rgb[gy_v, gx_v] = g_col
                    bright = gal_is_core[g_ok] | (gal_lum0[g_ok] > 205.0)
                    if np.any(bright):
                        for oy in (0, 1):
                            for ox in (0, 1):
                                np.maximum.at(ss_lum, (gy_v[bright] + oy, gx_v[bright] + ox), gl[bright])
                                ss_rgb[gy_v[bright] + oy, gx_v[bright] + ox] = g_col[bright]

            # Luminous central pearl-orb ("oneness") growing gently as all stars & galaxies gather into it
            if unity_prog > 0.35:
                orb_t = _smoothstep((unity_prog - 0.35) / 0.60)
                orb_r = 4.0 + 7.6 * orb_t
                cx0, cy0 = int(round(ss_w * 0.50)), int(round(ss_h * 0.44))
                ir = int(math.ceil(orb_r)) + 1
                oy_g, ox_g = np.mgrid[-ir : ir + 1, -ir : ir + 1]
                dist_o = np.hypot(ox_g, oy_g / cell_aspect)
                mask_o = dist_o <= orb_r
                ys_o, xs_o = cy0 + oy_g[mask_o], cx0 + ox_g[mask_o]
                ok_o = (xs_o >= 0) & (xs_o < ss_w) & (ys_o >= 0) & (ys_o < ss_h)
                if np.any(ok_o):
                    orb_l = 255.0 * (1.0 - 0.45 * (dist_o[mask_o][ok_o] / orb_r)) * orb_t
                    np.maximum.at(ss_lum, (ys_o[ok_o], xs_o[ok_o]), orb_l)
                    ss_rgb[ys_o[ok_o], xs_o[ok_o]] = (255.0, 236.0, 206.0)

            # Render solid dervish back-to-front (Z-buffer), morphing color & glow into the peach-gold core
            dervish_vis = 1.0 - _smoothstep((t_norm - 0.56) / 0.24)
            if dervish_vis > 0.02:
                z_d = np.maximum(0.4, cam_dist - pts_cam[:, 2])
                sc_d = ss_w * 0.86 / z_d
                dx_i = np.rint(ss_w * 0.50 + pts_cam[:, 0] * sc_d).astype(np.int32)
                dy_i = np.rint(ss_h * 0.44 - pts_cam[:, 1] * sc_d * cell_aspect).astype(np.int32)
                d_ok = (dx_i >= 0) & (dx_i < ss_w) & (dy_i >= 0) & (dy_i < ss_h)
                dx_i, dy_i = dx_i[d_ok], dy_i[d_ok]
                z_v = pts_cam[d_ok, 2]
                nd_v = ndotl[d_ok]
                tg_v = tags[d_ok]

                order = np.argsort(z_v)
                dx_i, dy_i = dx_i[order], dy_i[order]
                nd_v, tg_v = nd_v[order], tg_v[order]

                base_lum = np.clip(95.0 + nd_v * 155.0, 0.0, 255.0)
                d_lum = (base_lum * (1.0 - morph_prog) + 245.0 * morph_prog) * dervish_vis
                d_rgb = np.zeros((len(dx_i), 3), dtype=np.float32)
                # 0=tennure (ivory-white), 1=destegul (warm cream-white), 2=sikke (felt camel-gold), 3=sleeves, 4=waist sash, 5=skin
                d_rgb[(tg_v == 0) | (tg_v == 3)] = (242.0, 236.0, 224.0)
                d_rgb[tg_v == 1] = (224.0, 214.0, 196.0)
                d_rgb[tg_v == 2] = (214.0, 174.0, 114.0)
                d_rgb[tg_v == 4] = (68.0, 48.0, 38.0)
                d_rgb[tg_v == 5] = (228.0, 188.0, 154.0)
                if morph_prog > 0.001:
                    core_glow = np.array([255.0, 226.0, 186.0], dtype=np.float32)
                    d_rgb = d_rgb * (1.0 - morph_prog) + core_glow * morph_prog

                if morph_prog < 0.05:
                    ss_lum[dy_i, dx_i] = d_lum
                    ss_rgb[dy_i, dx_i] = d_rgb
                else:
                    # Additive/max blend as dervish turns into glowing core so it never punches a dark hole
                    ss_lum[dy_i, dx_i] = np.maximum(ss_lum[dy_i, dx_i], d_lum)
                    blend_w = np.clip(dervish_vis, 0.0, 1.0)
                    ss_rgb[dy_i, dx_i] = ss_rgb[dy_i, dx_i] * (1.0 - blend_w) + d_rgb * blend_w

            grid_lum = ss_lum.reshape(rows, 2, config.cols, 2).mean(axis=(1, 3))
            grid_rgb = ss_rgb.reshape(rows, 2, config.cols, 2, 3).mean(axis=(1, 3))

            dither_lum = np.clip(grid_lum + (bayer_cell - 0.5) * (255.0 * config.dither), 0.0, 255.0)
            norm = np.clip((dither_lum - 8.0) / 247.0, 0.0, 1.0)
            indices = np.where(
                dither_lum <= 8.0,
                0,
                np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1),
            )
            indices = _apply_pool_shimmer(indices, grid_lum, yy, xx, frame_idx, n_levels, pool_bounds)
            if unity_prog < 0.92:
                indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)

            cell_rgb_u16 = np.clip(grid_rgb * 1.10, 0.0, 255.0).astype(np.uint16)
            glyph_masks = mask_atlas[indices][:, :, :, :, None].astype(np.uint16)
            tiles = ((glyph_masks * cell_rgb_u16[:, :, None, None, :]) >> 8).astype(np.uint8)
            rendered_top = tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

            if config.trail > 0.0:
                cur_f = rendered_top.astype(np.float32)
                if trail_buf is None:
                    trail_buf = cur_f
                else:
                    np.maximum(trail_buf * config.trail, cur_f, out=trail_buf)
                rendered_top = np.clip(trail_buf, 0.0, 255.0).astype(np.uint8)
            if config.bloom > 0.0:
                rendered_top = _apply_bloom(rendered_top, config.bloom)

            frame_rgb[:top_h, :, :] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered_top

            top_img = Image.fromarray(frame_rgb[:top_h])
            tdraw = ImageDraw.Draw(top_img)
            tdraw.text((84, 86), stage_label, font=hud_font, fill=hud_col)
            brand_w = tdraw.textlength(config.hud_brand, font=hud_font)
            tdraw.text((config.width - brand_w - 84, 86), config.hud_brand, font=hud_font, fill=hud_col)
            tdraw.text((84, top_h - 46), f"frame {frame_idx + 1:03d}   spin {spin_speed:4.1f} r/s", font=hud_font, fill=hud_col)
            frame_rgb[:top_h] = np.asarray(top_img, dtype=np.uint8)
            frame_rgb[top_h - 2 : top_h, :] = (42, 48, 54)

            bot_canvas = np.full((bot_h, config.width, 3), (6, 8, 10), dtype=np.uint8)
            sec_len = max(0.01, config.duration / 4.0)
            sec_idx = min(3, int(t_sec / sec_len))
            sec_elapsed = t_sec - sec_idx * sec_len
            scroll_y = max(0, min(max_scroll, sec_lines[sec_idx] * code_line_h + int(round(sec_elapsed * 2.5 * code_line_h))))
            slice_h = min(visible_code_h, code_strip_arr.shape[0] - scroll_y)
            if slice_h > 0:
                bot_canvas[header_h : header_h + slice_h] = code_strip_arr[scroll_y : scroll_y + slice_h]

            active_row = int((t_norm * 5.0) % max(1, (visible_code_h // code_line_h) - 2)) + 1
            hl_y0 = header_h + active_row * code_line_h
            hl_y1 = min(bot_h, hl_y0 + code_line_h)
            if hl_y0 < bot_h:
                region = bot_canvas[hl_y0:hl_y1].astype(np.int16)
                region = np.clip(region + np.array(hl_bg, dtype=np.int16), 0, 255).astype(np.uint8)
                bot_canvas[hl_y0:hl_y1] = region

            bot_img = Image.fromarray(bot_canvas)
            bdraw = ImageDraw.Draw(bot_img)
            bdraw.text((76, 16), config.code_title, font=code_font, fill=(140, 152, 165))
            if hl_y0 < bot_h:
                bdraw.text((54, hl_y0 + 2), ">", font=code_font, fill=accent_col)
            frame_rgb[top_h:] = np.asarray(bot_img, dtype=np.uint8)

            proc.stdin.write(frame_rgb[:top_h].tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg error (code {ret}): {stderr_out}")
    except Exception:
        proc.kill()
        raise

    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 9:16 3D Whirling Dervish ASCII video.")
    parser.add_argument("--output", type=Path, default=Path("output/shorts/dervish_demo.mp4"))
    parser.add_argument("--cols", type=int, default=132)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    cfg = DervishConfig(cols=args.cols, duration=args.duration, fps=args.fps)
    out = render_whirling_dervish_video(args.output, cfg)
    print(f"Whirling Dervish ASCII video created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

