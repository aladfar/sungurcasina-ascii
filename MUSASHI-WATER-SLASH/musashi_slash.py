"""9:16 split-screen true-color ASCII-in-motion renderer for Miyamoto Musashi water-slash."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from musashi_audio import generate_musashi_soundtrack
from ascii_animator import (
    DENSE_CHARS,
    DETAILED_CHARS,
    EDGE_CHARS,
    JIN2_POOLS,
    PALETTES,
    _apply_bloom,
    _apply_edge_chars,
    _apply_pool_shimmer,
    _bilinear_warp,
    _build_braille_mask_atlas,
    _build_dot_mask,
    _build_glyph_mask_atlas,
    _draw_syntax_line,
    _ease_out_quart,
    find_monospace_font,
)


def _render_safe_code_strip(
    code_lines: list[str],
    width: int,
    line_h: int,
    font: ImageFont.ImageFont,
    accent: tuple[int, int, int],
) -> Image.Image:
    """Pre-render code lines with generous horizontal safe-zone margins for Reels/Shorts."""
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


@dataclass(frozen=True)
class MusashiConfig:
    """Configuration for 9:16 true-color Musashi ASCII-in-motion video."""

    width: int = 1080
    height: int = 1920
    fps: int = 60
    duration: float = 12.0
    cols: int = 300
    top_ratio: float = 0.60
    palette: str = "ice"
    chars: str = ""
    detail: str = "detailed"
    edge_aware: bool = True
    shimmer_pools: bool = True
    dither: float = 0.06
    trail: float = 0.22
    bloom: float = 0.45
    audio: bool = True
    hud_brand: str = "sungurcasina"
    code_title: str = "musashi_slash.py"
    crf: int = 18
    preset: str = "medium"


def _extract_musashi_scene(
    source_image: Path,
    cols: int,
    rows: int,
    cell_aspect: float = 0.57,
    cutout_image: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Extract high-detail luminance, true RGB colors, and sky mask preserving manga ink & cyan water."""
    with Image.open(source_image) as img:
        rgb = img.convert("RGB")
        gray = rgb.convert("L")
        edges = gray.filter(ImageFilter.FIND_EDGES)
        src_w, src_h = rgb.size

        target_w = cols
        target_h = max(1, int(round(cols * (src_h / src_w) * cell_aspect)))
        if target_h > rows - 8:
            target_h = rows - 8

        rgb_small = np.asarray(
            rgb.resize((target_w, target_h), Image.Resampling.LANCZOS), dtype=np.float32
        )
        gray_small = np.asarray(
            gray.resize((target_w, target_h), Image.Resampling.LANCZOS), dtype=np.float32
        )
        edge_small = np.asarray(
            edges.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.float32
        )
        # Clear PIL FIND_EDGES 1px border artifact so no white frame lines appear on left/right
        edge_small[:2, :] = 0.0
        edge_small[-2:, :] = 0.0
        edge_small[:, :2] = 0.0
        edge_small[:, -2:] = 0.0

    r_ch, g_ch, b_ch = rgb_small[:, :, 0], rgb_small[:, :, 1], rgb_small[:, :, 2]
    is_sky_patch = (gray_small > 182.0) & (edge_small < 22.0)
    is_water_cyan = (~is_sky_patch) & ((b_ch - r_ch) > 18.0) & (gray_small > 95.0)
    is_warm_skin = (~is_sky_patch) & ((r_ch - b_ch) > 14.0) & (gray_small > 70.0)

    # Manga linework + fold highlights for dark kimono/hair, bright luminance for water & skin
    ink_lines = np.clip(edge_small * 1.65, 0.0, 255.0)
    kimono_folds = np.clip((95.0 - np.abs(gray_small - 52.0)) * 1.35, 0.0, 145.0)
    fg_lum = np.maximum(ink_lines, kimono_folds)
    fg_lum = np.where(is_water_cyan, np.maximum(fg_lum, np.clip(gray_small * 1.12, 90.0, 255.0)), fg_lum)
    fg_lum = np.where(is_warm_skin, np.maximum(fg_lum, np.clip(gray_small * 1.18, 100.0, 245.0)), fg_lum)
    fg_lum = np.where(is_sky_patch, 0.0, np.clip(fg_lum, 0.0, 255.0))

    # Keep natural colors: electric cyan-white for water, warm skin tones, deep steel-indigo for kimono
    fg_rgb = rgb_small.copy()
    kimono_mask = (~is_sky_patch) & (~is_water_cyan) & (~is_warm_skin)
    fg_rgb[kimono_mask] = np.clip(
        rgb_small[kimono_mask] * 1.35 + np.array([35.0, 58.0, 92.0], dtype=np.float32),
        0.0,
        220.0,
    )
    fg_rgb[is_water_cyan] = np.clip(rgb_small[is_water_cyan] * 1.15, 0.0, 255.0)
    fg_rgb[is_warm_skin] = np.clip(rgb_small[is_warm_skin] * 1.12, 0.0, 255.0)

    lum_canvas = np.zeros((rows, cols), dtype=np.float32)
    rgb_canvas = np.zeros((rows, cols, 3), dtype=np.float32)
    sky_mask = np.ones((rows, cols), dtype=bool)
    water_cyan_mask = np.zeros((rows, cols), dtype=bool)
    musashi_mask = np.zeros((rows, cols), dtype=bool)

    y_off = max(0, (rows - target_h) // 2 + 2)

    if cutout_image is not None and cutout_image.exists():
        with Image.open(cutout_image) as cim:
            c_rgba = cim.convert("RGBA").resize((target_w, target_h), Image.Resampling.LANCZOS)
            c_arr = np.asarray(c_rgba, dtype=np.float32)
            c_alpha = c_arr[:, :, 3] / 255.0
            c_rgb = c_arr[:, :, :3]
            c_gray = 0.299 * c_rgb[:, :, 0] + 0.587 * c_rgb[:, :, 1] + 0.114 * c_rgb[:, :, 2]
            c_edges = np.asarray(
                Image.fromarray(c_gray.astype(np.uint8)).filter(ImageFilter.FIND_EDGES),
                dtype=np.float32,
            )
            c_edges[:2, :] = 0.0
            c_edges[-2:, :] = 0.0
            c_edges[:, :2] = 0.0
            c_edges[:, -2:] = 0.0

            m_bool = c_alpha > 0.18
            musashi_mask[y_off : y_off + target_h, :target_w] = m_bool

            # Keep ALL water arc (left) and ALL ground waves (right up to 0.72*H); only clear sky pockets around Musashi
            xx_local = np.broadcast_to(np.arange(target_w)[None, :], (target_h, target_w))
            yy_local = np.broadcast_to(np.arange(target_h)[:, None], (target_h, target_w))
            is_musashi_pocket = (xx_local > target_w * 0.365) & (xx_local < target_w * 0.85) & (yy_local < int(target_h * 0.72))
            is_left_white_sky = (xx_local <= target_w * 0.365) & (gray_small > 198.0) & ((b_ch - r_ch) <= 18.0)
            sky_halo = (~m_bool) & (is_musashi_pocket | is_left_white_sky)
            is_sky_patch = is_sky_patch | sky_halo
            fg_lum = np.where(sky_halo, 0.0, fg_lum)

            # Clean Musashi shading directly from transparent cutout (no white sky bleed)
            c_warm = m_bool & ((c_rgb[:, :, 0] - c_rgb[:, :, 2]) > 14.0) & (c_gray > 65.0)
            c_folds = np.clip((105.0 - np.abs(c_gray - 52.0)) * 1.25, 24.0, 145.0)
            c_lum = np.maximum(np.clip(c_edges * 1.15, 0.0, 175.0), c_folds)
            c_lum = np.where(c_warm, np.maximum(c_lum, np.clip(c_gray * 1.15, 95.0, 235.0)), c_lum)
            c_lum = np.where(m_bool, c_lum * c_alpha, 0.0)

            c_styled_rgb = np.where(
                c_warm[:, :, None],
                np.clip(c_rgb * 1.12, 0.0, 255.0),
                np.clip(c_rgb * 1.30 + np.array([32.0, 54.0, 88.0], dtype=np.float32), 0.0, 215.0),
            )
            fg_lum = np.where(m_bool, c_lum, fg_lum)
            fg_rgb = np.where(m_bool[:, :, None], c_styled_rgb, fg_rgb)
    else:
        xx_tmp = np.broadcast_to(np.arange(cols)[None, :], (rows, cols))
        musashi_mask = (xx_tmp >= cols * 0.385) & (~water_cyan_mask)

    lum_canvas[y_off : y_off + target_h, :target_w] = fg_lum
    rgb_canvas[y_off : y_off + target_h, :target_w] = fg_rgb
    sky_mask[y_off : y_off + target_h, :target_w] = is_sky_patch
    water_cyan_mask[y_off : y_off + target_h, :target_w] = is_water_cyan

    # Seamlessly feather and extend dark water below the cropped artwork (zero horizontal seam)
    bottom_row = y_off + target_h
    if bottom_row < rows:
        sky_mask[bottom_row:, :] = False
        blend_rows = min(20, bottom_row - y_off)
        ref_slice = lum_canvas[max(y_off, bottom_row - 4) : bottom_row, :]
        ref_rgb_slice = rgb_canvas[max(y_off, bottom_row - 4) : bottom_row, :, :]
        base_water_lum = np.mean(ref_slice, axis=0) if ref_slice.size > 0 else np.full(cols, 42.0)
        base_water_rgb = np.mean(ref_rgb_slice, axis=0) if ref_rgb_slice.size > 0 else np.tile([24.0, 58.0, 105.0], (cols, 1))
        kernel = np.ones(11, dtype=np.float32) / 11.0
        base_water_lum = np.convolve(base_water_lum, kernel, mode="same")
        for c_i in range(3):
            base_water_rgb[:, c_i] = np.convolve(base_water_rgb[:, c_i], kernel, mode="same")

        for ry in range(bottom_row - blend_rows, rows):
            if ry < bottom_row:
                t_b = (ry - (bottom_row - blend_rows)) / max(1.0, float(blend_rows))
                t_b = t_b * t_b * (3.0 - 2.0 * t_b)
                lum_canvas[ry, :] = lum_canvas[ry, :] * (1.0 - t_b) + base_water_lum * t_b
                rgb_canvas[ry, :] = rgb_canvas[ry, :] * (1.0 - t_b) + base_water_rgb * t_b
            else:
                d = ry - bottom_row + 1
                fade = max(0.02, math.exp(-d / max(1.0, (rows - bottom_row) * 0.48)))
                lum_canvas[ry, :] = np.clip(base_water_lum * fade, 0.0, 140.0)
                rgb_canvas[ry, :] = np.clip(base_water_rgb * fade, 0.0, 180.0)

    return lum_canvas, rgb_canvas, sky_mask, water_cyan_mask, musashi_mask, y_off, target_h


def _extract_closeup_face(
    closeup_image: Path,
    cols: int,
    rows: int,
    cell_aspect: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and stylize the close-up manga face completely inside (cols, rows) without cropping."""
    with Image.open(closeup_image) as cim:
        rgb = cim.convert("RGB")
        src_w, src_h = rgb.size
        # Contain-fit (94% width max, never overflows or crops the uploaded artwork)
        scale_w = (cols * 0.94) / max(1.0, float(src_w))
        scale_h = (rows * 0.90 / max(0.2, cell_aspect)) / max(1.0, float(src_h))
        scale = min(scale_w, scale_h)
        fit_w = max(1, int(round(src_w * scale)))
        fit_h = max(1, int(round(src_h * scale * cell_aspect)))

        resized = rgb.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Soft 4-cell edge feather only on the outer border so it sits cleanly on the night canvas
    yy, xx = np.mgrid[0:fit_h, 0:fit_w]
    edge_x = np.minimum(xx, fit_w - 1 - xx)
    edge_y = np.minimum(yy, fit_h - 1 - yy)
    border_fade = np.clip(np.minimum(edge_x, edge_y) / 4.0, 0.0, 1.0)

    # Crisp manga ink shading in moonlit silver-cyan style
    contrast_lum = np.clip((gray - 28.0) * 1.12, 0.0, 228.0) * border_fade
    moon_rgb = np.stack(
        [contrast_lum * 0.90, contrast_lum * 0.96, np.clip(contrast_lum * 1.06, 0.0, 255.0)],
        axis=-1,
    )

    lum_out = np.zeros((rows, cols), dtype=np.float32)
    rgb_out = np.zeros((rows, cols, 3), dtype=np.float32)
    x0 = max(0, (cols - fit_w) // 2)
    y0 = max(0, (rows - fit_h) // 2)
    lum_out[y0 : y0 + fit_h, x0 : x0 + fit_w] = contrast_lum
    rgb_out[y0 : y0 + fit_h, x0 : x0 + fit_w] = moon_rgb
    return lum_out, rgb_out


def render_musashi_ascii_video(
    source_image: Path,
    output_video: Path,
    config: MusashiConfig = MusashiConfig(),
    project_root: Path | None = None,
    cutout_image: Path | None = None,
    closeup_image: Path | None = None,
) -> Path:
    """Render 9:16 realistic true-color Musashi water-slash ASCII-in-motion video."""
    if not source_image.exists():
        raise FileNotFoundError(f"Source image not found: {source_image}")

    root = project_root or Path(__file__).resolve().parents[2]
    pal = PALETTES.get(config.palette, PALETTES["ice"])
    hud_col: tuple[int, int, int] = pal["hud"]  # type: ignore[assignment]
    accent_col: tuple[int, int, int] = pal["accent"]  # type: ignore[assignment]
    hl_bg: tuple[int, int, int] = pal["highlight_bg"]  # type: ignore[assignment]

    font_bold = find_monospace_font(root, bold=True)
    font_reg = find_monospace_font(root, bold=False)

    top_h = int(round(config.height * config.top_ratio))
    bot_h = config.height - top_h

    is_braille = config.detail == "braille"
    is_dots = config.detail == "dots"

    cell_w = max(3, config.width // config.cols)
    cell_h = cell_w if is_dots else max(5, int(round(cell_w * 1.75)))
    cell_aspect = cell_w / cell_h
    rows = top_h // cell_h
    grid_w = config.cols * cell_w
    grid_h = rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = (top_h - grid_h) // 2
    pool_bounds: list[tuple[int, int]] | None = None
    dot_mask: np.ndarray | None = None
    if is_braille:
        mask_atlas = _build_braille_mask_atlas(cell_w, cell_h)
        ramp_chars = ""
        n_levels = 256
    elif is_dots:
        mask_atlas = np.empty((0, cell_h, cell_w), dtype=np.uint8)
        dot_mask = _build_dot_mask(cell_w, cell_h)
        ramp_chars = ""
        n_levels = 256
    elif config.detail == "pools" and not config.chars:
        ramp_chars = "".join(JIN2_POOLS)
        pool_bounds = []
        offset = 0
        for p_str in JIN2_POOLS:
            pool_bounds.append((offset, offset + len(p_str)))
            offset += len(p_str)
        n_levels = len(ramp_chars)
        all_chars = ramp_chars + "".join(EDGE_CHARS)
        mask_atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)
    else:
        ramp_chars = config.chars or (DETAILED_CHARS if config.detail == "detailed" else DENSE_CHARS)
        n_levels = len(ramp_chars)
        all_chars = ramp_chars + "".join(EDGE_CHARS)
        mask_atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    hud_font = ImageFont.truetype(str(font_bold), 24) if font_bold else ImageFont.load_default()
    code_font = ImageFont.truetype(str(font_reg), 19) if font_reg else ImageFont.load_default()
    code_line_h = 27

    self_path = Path(__file__).resolve()
    raw_code = self_path.read_text(encoding="utf-8").splitlines()
    code_strip = _render_safe_code_strip(raw_code, config.width, code_line_h, code_font, accent_col)
    code_strip_arr = np.asarray(code_strip, dtype=np.uint8)

    def _find_line(needle: str, fallback: int) -> int:
        for idx, ln in enumerate(raw_code):
            if needle in ln:
                return idx
        return min(fallback, max(0, len(raw_code) - 1))

    sec_lines = [
        _find_line("Sparse, calm slanted rain", 500),
        _find_line("def _extract_closeup_face", 220),
        _find_line("Fluid water atomization", 675),
        _find_line("Kissaki blade-tip", 840),
    ]

    resolved_cutout = cutout_image or (root / "input" / "video" / "musashi_cutout.png")
    resolved_closeup = closeup_image or (root / "input" / "video" / "musashi_closeup.png")
    base_lum, base_rgb, sky_mask, water_cyan_mask, musashi_mask, y_off, scene_h = _extract_musashi_scene(
        source_image, config.cols, rows, cell_aspect=cell_aspect, cutout_image=resolved_cutout
    )
    has_closeup = resolved_closeup.exists()
    if has_closeup:
        close_lum_base, close_rgb_base = _extract_closeup_face(
            resolved_closeup, config.cols, rows, cell_aspect=cell_aspect
        )
    else:
        close_lum_base = np.zeros((rows, config.cols), dtype=np.float32)
        close_rgb_base = np.zeros((rows, config.cols, 3), dtype=np.float32)

    total_frames = int(round(config.duration * config.fps))
    output_video.parent.mkdir(parents=True, exist_ok=True)

    # Choreography timeline: 0..3s stance -> zoom to close-up (3..6.5s) -> pull back -> strike at 7.8s
    if has_closeup:
        t_zoom_in_start = config.duration * 0.25
        t_zoom_in_end = config.duration * 0.33
        t_zoom_out_start = config.duration * 0.54
        t_zoom_out_end = config.duration * 0.62
        t_strike = config.duration * 0.65
    else:
        t_zoom_in_start = t_zoom_in_end = t_zoom_out_start = t_zoom_out_end = -1.0
        t_strike = config.duration * 0.52

    audio_wav: Path | None = None
    if config.audio:
        audio_wav = output_video.with_suffix(".tmp_audio.wav")
        generate_musashi_soundtrack(audio_wav, duration=config.duration, t_strike=t_strike)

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
    ]
    if audio_wav is not None:
        ffmpeg_cmd.extend(["-i", str(audio_wav)])
    ffmpeg_cmd.extend([
        "-c:v",
        "libx264",
        "-preset",
        config.preset,
        "-crf",
        str(config.crf),
        "-pix_fmt",
        "yuv420p",
    ])
    if audio_wav is not None:
        ffmpeg_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    ffmpeg_cmd.extend(["-movflags", "+faststart", str(output_video)])

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    yy, xx = np.mgrid[0:rows, 0:config.cols]
    rng = np.random.default_rng(19)
    phase_map = rng.uniform(0.0, 2.0 * math.pi, size=(rows, config.cols)).astype(np.float32)

    water_line_y = y_off + scene_h * 0.82
    blade_y = y_off + scene_h * 0.422

    # Targeted wind-flutter regions (hair + trailing hakama)
    hair_region = (
        (xx >= config.cols * 0.41)
        & (xx <= config.cols * 0.61)
        & (yy >= y_off + scene_h * 0.16)
        & (yy <= y_off + scene_h * 0.34)
    )
    hakama_region = (
        (xx >= config.cols * 0.55)
        & (xx <= config.cols * 0.82)
        & (yy >= y_off + scene_h * 0.56)
        & (yy <= y_off + scene_h * 0.80)
    )
    cloth_mask = (hair_region | hakama_region).astype(np.float32)

    # Circular water-arc region on the left (aspect-compensated for square dots vs tall ASCII)
    arc_cx = config.cols * 0.30
    arc_cy = y_off + scene_h * 0.48
    arc_r = scene_h * 0.42
    arc_dx = (xx - arc_cx) * 1.0
    arc_dy = (yy - arc_cy) * (1.0 / max(0.5, cell_aspect))
    arc_dist = np.sqrt(arc_dx ** 2 + arc_dy ** 2)
    arc_ang = np.arctan2(arc_dy, arc_dx)
    arc_band = np.exp(-((arc_dist - arc_r) ** 2) / 28.0) * (xx <= config.cols * 0.35)

    # Night sky gradient + twinkling stars
    sky_grad = np.clip((1.0 - yy / max(1.0, water_line_y)) * 28.0, 4.0, 28.0).astype(np.float32)
    n_stars = 95
    star_x = rng.integers(0, config.cols, size=n_stars)
    star_y = rng.integers(3, max(4, int(water_line_y) - 4), size=n_stars)
    star_base = rng.uniform(75.0, 175.0, size=n_stars).astype(np.float32)
    star_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_stars).astype(np.float32)
    star_freq = rng.uniform(1.5, 4.0, size=n_stars).astype(np.float32)

    # Detailed katana geometry (3-tone forged steel: dark mune spine, satin body, crisp ha edge + habaki + tsuba)
    tsuba_x = config.cols * 0.298
    arm_band = (
        (~sky_mask)
        & (np.abs(yy - blade_y) <= 5.0)
        & (xx > tsuba_x + 1.2)
        & (xx <= config.cols * 0.435)
    )
    # Subtle katana curvature (sori) rising slightly toward the kissaki tip
    tip_t = np.clip((tsuba_x - xx) / max(1.0, tsuba_x), 0.0, 1.0)
    katana_y = blade_y - 1.1 * (tip_t ** 2.2)

    blade_edge = (xx <= tsuba_x) & (xx >= 2.0) & (np.abs(yy - (katana_y + 0.55)) <= 0.55)
    blade_body = (xx <= tsuba_x) & (xx >= 3.0) & (np.abs(yy - (katana_y - 0.25)) <= 0.45)
    blade_spine = (xx <= tsuba_x) & (xx >= 4.0) & (np.abs(yy - (katana_y - 1.0)) <= 0.45)
    habaki_collar = (xx >= tsuba_x - 2.2) & (xx <= tsuba_x - 0.6) & (np.abs(yy - katana_y) <= 1.15)
    tsuba_guard = (np.abs(xx - tsuba_x) <= 0.7) & (np.abs(yy - katana_y) <= 2.3)

    # Clear the entire static blade + FIND_EDGES halo (±4.5 rows) unconditionally outside the water-arc crossing
    in_arc_x = (xx >= config.cols * 0.18) & (xx <= config.cols * 0.27)
    old_blade_clear = (np.abs(yy - blade_y) <= 4.5) & (xx <= tsuba_x + 1.5) & ((~in_arc_x) | (~water_cyan_mask))
    sword_mask = arm_band | blade_edge | blade_body | blade_spine | habaki_collar | tsuba_guard

    sword_lum_src = np.where(arm_band, base_lum, 0.0).astype(np.float32)
    sword_rgb_src = np.where(arm_band[:, :, None], base_rgb, 0.0).astype(np.float32)
    sword_alpha_src = arm_band.astype(np.float32)

    # Layered metallic shading (detailed katana without lightsaber bloom)
    sword_lum_src = np.where(blade_spine, 72.0, sword_lum_src)
    sword_rgb_src[blade_spine] = (72.0, 86.0, 108.0)
    sword_lum_src = np.where(blade_body, 128.0, sword_lum_src)
    sword_rgb_src[blade_body] = (132.0, 152.0, 176.0)
    sword_lum_src = np.where(blade_edge, 178.0, sword_lum_src)
    sword_rgb_src[blade_edge] = (192.0, 212.0, 232.0)
    sword_lum_src = np.where(habaki_collar, 158.0, sword_lum_src)
    sword_rgb_src[habaki_collar] = (182.0, 160.0, 108.0)
    sword_lum_src = np.where(tsuba_guard, 148.0, sword_lum_src)
    sword_rgb_src[tsuba_guard] = (152.0, 142.0, 122.0)
    sword_alpha_src = np.where(
        blade_edge | blade_body | blade_spine | habaki_collar | tsuba_guard, 1.0, sword_alpha_src
    )

    # Remove static sword/arm from base layer so only the rigidly rotated katana appears
    clear_mask = arm_band | old_blade_clear | tsuba_guard
    base_lum_no_sword = np.where(clear_mask, 0.0, base_lum).astype(np.float32)
    base_rgb_no_sword = np.where(clear_mask[:, :, None], 0.0, base_rgb).astype(np.float32)
    sky_mask_no_sword = sky_mask | clear_mask

    sword_lum_img = Image.fromarray(np.clip(sword_lum_src, 0, 255).astype(np.uint8))
    sword_alpha_img = Image.fromarray(np.clip(sword_alpha_src * 255.0, 0, 255).astype(np.uint8))
    sword_rgb_img = Image.fromarray(np.clip(sword_rgb_src, 0, 255).astype(np.uint8))

    # Sparse, calm slanted rain streaks across the night sky (non-fatiguing)
    n_rain = 75
    rain_x0 = rng.uniform(0.0, float(config.cols), size=n_rain)
    rain_y0 = rng.uniform(0.0, float(water_line_y), size=n_rain)
    rain_spd = rng.uniform(52.0, 88.0, size=n_rain)
    rain_len = rng.integers(2, 4, size=n_rain)

    # Organic wavy water horizon (no straight ruler cutoff) + smooth feathered water-arc mask
    water_horizon = (
        water_line_y
        + np.sin(xx * 0.08 + 0.6) * 2.4
        + np.cos(xx * 0.19) * 1.3
        + (phase_map - math.pi) * 0.55
    ).astype(np.float32)

    is_blade = (np.abs(yy - blade_y) <= 2.2) & (xx <= config.cols * 0.44)
    horiz_fade = np.clip((config.cols * 0.375 - xx) / 3.0, 0.0, 1.0)
    vert_fade = np.clip((water_horizon - yy) / 5.5, 0.0, 1.0)
    arc_erase_weight = np.where(musashi_mask | (xx > config.cols * 0.38), 0.0, horiz_fade * vert_fade).astype(np.float32)
    only_water_arc = (arc_erase_weight > 0.15) & (base_lum > 24.0)

    # Smooth spatial breakup field (no salt-and-pepper static)
    arc_break_smooth = (
        0.5
        + 0.25 * np.sin(xx * 0.32 + yy * 0.18)
        + 0.25 * np.cos(xx * 0.19 - yy * 0.27)
    ).astype(np.float32)

    # Chaotic water-arc droplets with varied burst velocities, air drag, and surface-tension clumps
    arc_y_idx, arc_x_idx = np.where(only_water_arc & (base_lum > 35.0))
    n_arc_pts = len(arc_x_idx)
    n_drops = min(900, max(320, n_arc_pts))
    pick = rng.choice(max(1, n_arc_pts), size=n_drops, replace=(n_arc_pts < n_drops))
    drop_x0 = arc_x_idx[pick].astype(np.float32) if n_arc_pts > 0 else rng.uniform(20.0, 90.0, size=n_drops)
    drop_y0 = arc_y_idx[pick].astype(np.float32) if n_arc_pts > 0 else rng.uniform(30.0, 90.0, size=n_drops)
    # Upper droplets kick upward/outward with blade momentum; cut-line droplets scatter radially
    above_cut = drop_y0 < blade_y
    near_cut = np.abs(drop_y0 - blade_y) < 10.0
    drop_vx = rng.normal(-4.5, 11.5, size=n_drops) + np.where(near_cut, rng.normal(-6.0, 14.0, size=n_drops), 0.0)
    drop_vy = np.where(above_cut, rng.uniform(-16.0, 4.0, size=n_drops), rng.uniform(-2.0, 16.0, size=n_drops))
    drop_grav = rng.uniform(24.0, 52.0, size=n_drops)
    drop_drag = rng.uniform(0.6, 2.1, size=n_drops)
    drop_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_drops)
    drop_freq = rng.uniform(4.0, 11.0, size=n_drops)
    drop_delay = rng.uniform(0.0, 0.52, size=n_drops)
    drop_life = rng.uniform(1.4, 2.8, size=n_drops)

    # Gentle horizontal spray droplets drifting outward from the cut line
    n_cut_spray = 95
    cs_x0 = rng.uniform(config.cols * 0.17, config.cols * 0.30, size=n_cut_spray)
    cs_y0 = blade_y + rng.normal(0.0, 1.4, size=n_cut_spray)
    cs_vx = rng.choice([-1.0, 1.0], size=n_cut_spray) * rng.uniform(7.0, 20.0, size=n_cut_spray) - 4.0
    cs_vy = rng.normal(-2.0, 3.8, size=n_cut_spray)
    cs_life = rng.uniform(0.40, 0.80, size=n_cut_spray)

    # Impact splash droplets bouncing up from the water surface when the arc lands
    n_splashes = 160
    splash_x0 = rng.uniform(config.cols * 0.14, config.cols * 0.35, size=n_splashes)
    splash_vx = rng.normal(0.0, 9.0, size=n_splashes)
    splash_vy = rng.uniform(-14.0, -5.0, size=n_splashes)
    splash_delay = rng.uniform(0.35, 1.35, size=n_splashes)
    splash_life = rng.uniform(0.55, 1.15, size=n_splashes)

    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    bayer_4x2 = np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0
    braille_bits = np.array([[1, 8], [2, 16], [4, 32], [64, 128]], dtype=np.int32)
    bayer_full = np.tile(bayer_4x2, (rows, config.cols))
    bayer_cell = np.tile(bayer_4x2, ((rows + 3) // 4, (config.cols + 1) // 2))[:rows, : config.cols]
    trail_buf: np.ndarray | None = None
    header_h = 54
    visible_code_h = bot_h - header_h
    max_scroll = max(0, code_strip_arr.shape[0] - visible_code_h)

    try:
        for frame_idx in range(total_frames):
            t_sec = frame_idx / config.fps
            t_norm = frame_idx / max(1, total_frames - 1)

            reveal = _ease_out_quart(min(1.0, t_sec / 1.3))

            # 1) Wind flutter on hair/hakama + flowing water arc + smooth, fluid katana slash
            pivot_x = float(config.cols * 0.435)
            pivot_y = float(blade_y)
            slash_angle_deg = 0.0
            if t_strike - 0.28 <= t_sec < t_strike:
                # Calm, smooth anticipation raise (-12 deg)
                lt = (t_sec - (t_strike - 0.28)) / 0.28
                slash_angle_deg = -12.0 * (lt * lt * (3.0 - 2.0 * lt))
            elif t_strike <= t_sec < t_strike + 0.85:
                rt = (t_sec - t_strike) / 0.85
                if rt < 0.24:
                    # Fluid, graceful cut sweep (-12 -> +13 deg over ~0.20s)
                    u = rt / 0.24
                    u = u * u * (3.0 - 2.0 * u)
                    slash_angle_deg = -12.0 + 25.0 * u
                elif rt < 0.42:
                    # Soft zanshin follow-through (+13 -> +10 deg)
                    u = (rt - 0.24) / 0.18
                    slash_angle_deg = 13.0 - 3.0 * (u * u * (3.0 - 2.0 * u))
                else:
                    # Smooth ease back to horizontal stance (+10 -> 0 deg)
                    u = (rt - 0.42) / 0.58
                    slash_angle_deg = 10.0 * ((1.0 - u) ** 2.0)

            water_mask = yy >= water_line_y
            water_wave_x = water_mask * (
                np.sin(yy * 0.31 - t_sec * 2.6 + xx * 0.05) * 0.65
                + np.cos(xx * 0.09 + yy * 0.19 - t_sec * 1.9) * 0.45
            )
            water_wave_y = water_mask * np.sin(xx * 0.13 - t_sec * 2.8 + yy * 0.11) * 0.25

            disp_x = (
                cloth_mask * np.sin(yy * 0.28 - t_sec * 4.5) * 0.65
                + arc_band * (-np.sin(arc_ang)) * np.sin(arc_ang * 4.0 - t_sec * 5.0) * 0.9
                + water_wave_x
            )
            disp_y = (
                cloth_mask * np.cos(xx * 0.24 - t_sec * 3.8) * 0.45
                + arc_band * np.cos(arc_ang) * np.sin(arc_ang * 4.0 - t_sec * 5.0) * 0.6
                + water_wave_y
            )

            grid_lum = _bilinear_warp(base_lum_no_sword, xx - disp_x, yy - disp_y)
            grid_rgb = np.stack(
                [
                    _bilinear_warp(base_rgb_no_sword[:, :, 0], xx - disp_x, yy - disp_y),
                    _bilinear_warp(base_rgb_no_sword[:, :, 1], xx - disp_x, yy - disp_y),
                    _bilinear_warp(base_rgb_no_sword[:, :, 2], xx - disp_x, yy - disp_y),
                ],
                axis=-1,
            )

            arc_flow = np.sin(arc_ang * 6.0 - t_sec * 6.5) * 28.0 * arc_band
            grid_lum = np.clip(grid_lum + arc_flow, 0.0, 255.0)

            water_glint = (
                np.maximum(0.0, np.sin(yy * 0.42 - t_sec * 2.4))
                * np.maximum(0.0, np.sin(xx * 0.06 + phase_map * 0.5 + t_sec * 0.8))
            ) * 22.0
            water_ripple = np.sin(yy * 0.28 - t_sec * 2.4 + xx * 0.04) * 8.0 + water_glint
            grid_lum[water_mask] = np.clip(
                grid_lum[water_mask] + water_ripple[water_mask], 0.0, 255.0
            )
            glint_mask = water_mask & (water_glint > 12.0)
            grid_rgb[glint_mask] = np.clip(
                grid_rgb[glint_mask] * 0.80 + np.array([155.0, 225.0, 255.0], dtype=np.float32) * 0.20,
                0.0,
                255.0,
            )

            shimmer = np.sin(phase_map + t_sec * 6.0) * 5.0
            active = grid_lum > 14.0
            grid_lum[active] = np.clip(grid_lum[active] + shimmer[active], 0.0, 255.0)
            grid_lum *= reveal

            sky_tex = (sky_grad + np.sin(phase_map + t_sec * 0.9) * 4.0) * reveal
            sky_rgb = np.array([48.0, 96.0, 168.0], dtype=np.float32)
            open_sky = sky_mask & (grid_lum < 26.0)
            grid_lum[open_sky] = np.maximum(grid_lum[open_sky], np.clip(sky_tex[open_sky], 0.0, 32.0))
            grid_rgb[open_sky] = sky_rgb

            # 2) Realistic horizontal water-arc cut & full gravity collapse into water
            flow_pct = 18 + int(round(12 * math.sin(t_sec * 2.5)))
            if t_strike - 0.85 <= t_sec < t_strike:
                gt = (t_sec - (t_strike - 0.85)) / 0.85
                flow_pct = int(round(25 + gt * 40))

            effective_sky_mask = sky_mask_no_sword.copy()
            if t_sec >= t_strike:
                dt = t_sec - t_strike
                flash = math.exp(-dt * 4.5)
                wave_env = math.exp(-dt * 0.75)

                # Fluid water atomization & soft curved blade mist wake
                if dt < 0.38:
                    smear_r = np.hypot(xx - pivot_x, (yy - pivot_y) * (1.0 / max(0.5, cell_aspect)))
                    smear_ang = np.arctan2(yy - pivot_y, pivot_x - xx)
                    cur_sweep = min(0.24, -0.20 + dt * 2.4)
                    ang_in_sweep = (smear_ang >= -0.21) & (smear_ang <= cur_sweep)
                    tip_weight = np.clip((smear_r - config.cols * 0.08) / (config.cols * 0.34), 0.0, 1.0)
                    trail_fade = np.exp(-np.maximum(0.0, cur_sweep - smear_ang) * 4.5)
                    wake_noise = 0.65 + 0.35 * np.sin(xx * 0.42 + yy * 0.32 - dt * 14.0)
                    mist_wake = (
                        ang_in_sweep
                        * (smear_r > config.cols * 0.11)
                        * (smear_r < config.cols * 0.43)
                        * (0.30 + 0.70 * tip_weight)
                        * trail_fade
                        * wake_noise
                        * math.exp(-dt * 5.2)
                    )
                    grid_lum = np.maximum(grid_lum, mist_wake * 125.0)
                    grid_rgb[mist_wake > 0.14] = (180.0, 230.0, 255.0)

                # Diagonal turbulent cut boundary (never a ruler-straight horizontal line)
                diag_cut_y = blade_y + (xx - pivot_x) * 0.16 + np.sin(xx * 0.22 + yy * 0.15) * 3.5
                is_upper = yy < diag_cut_y
                upper_drift_y = -min(3.5, dt * 10.0)
                upper_drift_x = -min(3.0, dt * 8.5)
                lower_drop_y = min(9.0, 18.0 * (dt ** 1.45))
                flow_dx = np.where(is_upper, upper_drift_x, -min(1.2, dt * 3.0)) * (arc_erase_weight > 0.1)
                flow_dy = np.where(is_upper, upper_drift_y, lower_drop_y) * (arc_erase_weight > 0.1)
                if dt < 0.70:
                    flow_lum = _bilinear_warp(grid_lum, np.clip(xx - flow_dx, 0.0, config.cols - 1.0), np.clip(yy - flow_dy, 0.0, rows - 1.0))
                    flow_blend = min(1.0, dt / 0.16) * max(0.0, 1.0 - dt / 0.70)
                    grid_lum = np.where(
                        arc_erase_weight > 0.1,
                        grid_lum * (1.0 - flow_blend) + flow_lum * flow_blend,
                        grid_lum,
                    )

                # Irregular turbulent atomization into droplets (clustered breakup, zero symmetry)
                turb_cut = np.abs(yy - diag_cut_y) / max(1.0, scene_h * 0.36)
                break_prog = np.clip((dt * 1.25 - turb_cut * 0.20) / 0.80, 0.0, 1.0)
                arc_dissolve = np.clip((break_prog - arc_break_smooth * 0.55) / 0.45, 0.0, 1.0)
                erase_w = np.clip(arc_erase_weight * arc_dissolve, 0.0, 1.0)
                grid_lum = grid_lum * (1.0 - erase_w)

                # High-velocity horizontal spray droplets bursting from the cut line
                cs_alive = (dt > 0.02) & (dt < cs_life)
                if np.any(cs_alive):
                    ca_t = dt - 0.02
                    cpx = cs_x0[cs_alive] + cs_vx[cs_alive] * ca_t
                    cpy = cs_y0[cs_alive] + cs_vy[cs_alive] * ca_t + 28.0 * (ca_t ** 2)
                    cix = np.rint(cpx).astype(np.int32)
                    ciy = np.rint(cpy).astype(np.int32)
                    cin_b = (cix >= 0) & (cix < config.cols) & (ciy >= 0) & (ciy <= int(water_line_y))
                    if np.any(cin_b):
                        cfade = np.clip(1.0 - (ca_t / cs_life[cs_alive][cin_b]), 0.0, 1.0)
                        clum = (230.0 * cfade).astype(np.float32)
                        cx_i, cy_i = cix[cin_b], ciy[cin_b]
                        np.maximum.at(grid_lum, (cy_i, cx_i), clum)
                        grid_rgb[cy_i, cx_i] = (200.0, 244.0, 255.0)

                if dt > 0.35:
                    effective_sky_mask = effective_sky_mask | (arc_erase_weight > 0.35)

                cleared_sky = (arc_erase_weight > 0.25) & (grid_lum < 26.0)
                grid_lum[cleared_sky] = np.maximum(grid_lum[cleared_sky], np.clip(sky_tex[cleared_sky], 0.0, 32.0))
                grid_rgb[cleared_sky] = sky_rgb

                # Radial & horizontal water surface ripples triggered ONLY when falling droplets land (dt >= 0.50s)
                if dt > 0.50:
                    land_dt = dt - 0.50
                    land_env = min(1.0, land_dt / 0.30) * math.exp(-max(0.0, dt - 0.80) * 0.75)
                    impact_x = config.cols * 0.24
                    impact_dist = np.hypot(xx - impact_x, (yy - water_line_y) * 2.4)
                    impact_zone = np.exp(-((xx - impact_x) ** 2) / 380.0) * water_mask
                    splash_ripple = (
                        np.sin(impact_dist * 0.42 - land_dt * 7.5) * 26.0 * land_env
                        + np.sin(yy * 0.35 - land_dt * 5.0 + xx * 0.04) * 12.0 * land_env
                        + impact_zone * 58.0 * math.exp(-((dt - 0.95) ** 2) / 0.45)
                    )
                    grid_lum[water_mask] = np.clip(grid_lum[water_mask] + splash_ripple[water_mask], 0.0, 255.0)
                flow_pct = int(round(min(1.0, max(flash, wave_env)) * 100))

                # Chaotic air-dragged water droplets & clumps tumbling into the water surface
                for trail_k, trail_fade in ((0, 1.0), (1, 0.50)):
                    tdt = dt - drop_delay - trail_k * 0.020
                    alive = (tdt > 0.0) & (tdt < drop_life)
                    if not np.any(alive):
                        continue
                    tdt_a = tdt[alive]
                    k_d = drop_drag[alive]
                    drag_t = (1.0 - np.exp(-k_d * tdt_a)) / k_d
                    curl_x = np.sin(drop_phase[alive] + tdt_a * drop_freq[alive]) * 1.8
                    px = drop_x0[alive] + drop_vx[alive] * drag_t + curl_x
                    py = drop_y0[alive] + drop_vy[alive] * drag_t + 0.5 * drop_grav[alive] * (tdt_a ** 2)
                    ix = np.rint(px).astype(np.int32)
                    iy = np.rint(py).astype(np.int32)
                    in_b = (ix >= 0) & (ix < config.cols) & (iy >= 0) & (iy <= int(water_line_y))
                    if np.any(in_b):
                        sparkle = 0.68 + 0.32 * np.sin(drop_phase[alive][in_b] + tdt_a[in_b] * 14.0)
                        fade = np.clip(1.0 - (tdt_a[in_b] / drop_life[alive][in_b]), 0.0, 1.0)
                        lum_vals = (235.0 * fade * trail_fade * sparkle).astype(np.float32)
                        vx_i, vy_i = ix[in_b], iy[in_b]
                        np.maximum.at(grid_lum, (vy_i, vx_i), lum_vals)
                        grid_rgb[vy_i, vx_i] = (175.0, 236.0, 255.0)

                # Upward-bouncing splash droplets when the fallen water hits the surface
                sdt = dt - splash_delay
                s_alive = (sdt > 0.0) & (sdt < splash_life)
                if np.any(s_alive):
                    sa = sdt[s_alive]
                    spx = splash_x0[s_alive] + splash_vx[s_alive] * sa
                    spy = water_line_y + splash_vy[s_alive] * sa + 26.0 * (sa ** 2)
                    six = np.rint(spx).astype(np.int32)
                    siy = np.rint(spy).astype(np.int32)
                    sin_b = (six >= 0) & (six < config.cols) & (siy >= 0) & (siy <= int(water_line_y) + 2)
                    if np.any(sin_b):
                        sfade = np.clip(1.0 - (sa[sin_b] / splash_life[s_alive][sin_b]), 0.0, 1.0)
                        slum = (245.0 * sfade).astype(np.float32)
                        sx_i, sy_i = six[sin_b], siy[sin_b]
                        np.maximum.at(grid_lum, (sy_i, sx_i), slum)
                        grid_rgb[sy_i, sx_i] = (205.0, 245.0, 255.0)

            # Composite rigidly rotated katana + arm ON TOP so the blade never tears or disappears
            if abs(slash_angle_deg) > 0.05:
                rot_lum = np.asarray(
                    sword_lum_img.rotate(
                        -slash_angle_deg,
                        resample=Image.Resampling.BILINEAR,
                        center=(pivot_x, pivot_y),
                        fillcolor=0,
                    ),
                    dtype=np.float32,
                ) * reveal
                rot_alpha = (
                    np.asarray(
                        sword_alpha_img.rotate(
                            -slash_angle_deg,
                            resample=Image.Resampling.BILINEAR,
                            center=(pivot_x, pivot_y),
                            fillcolor=0,
                        ),
                        dtype=np.float32,
                    )
                    / 255.0
                )
                rot_rgb = np.asarray(
                    sword_rgb_img.rotate(
                        -slash_angle_deg,
                        resample=Image.Resampling.BILINEAR,
                        center=(pivot_x, pivot_y),
                        fillcolor=(0, 0, 0),
                    ),
                    dtype=np.float32,
                )
            else:
                rot_lum = sword_lum_src * reveal
                rot_alpha = sword_alpha_src
                rot_rgb = sword_rgb_src

            s_a = np.clip(rot_alpha, 0.0, 1.0)
            grid_lum = grid_lum * (1.0 - s_a) + np.maximum(grid_lum, rot_lum) * s_a
            grid_rgb = grid_rgb * (1.0 - s_a[:, :, None]) + rot_rgb * s_a[:, :, None]

            # Kissaki blade-tip water drip after the strike settles (t > t_strike + 0.90s)
            if t_sec > t_strike + 0.90:
                for drip_t0 in (t_strike + 0.95, t_strike + 2.15):
                    ddt = t_sec - drip_t0
                    if 0.0 <= ddt < 1.8:
                        tip_x = 3.2
                        tip_y0 = blade_y - 0.8
                        if ddt < 0.35:
                            d_lum = 195.0 * (ddt / 0.35)
                            dx_i, dy_i = int(round(tip_x)), int(round(tip_y0 + ddt * 1.2))
                        else:
                            fall_t = ddt - 0.35
                            d_lum = 215.0 * max(0.0, 1.0 - fall_t / 1.45)
                            dx_i = int(round(tip_x))
                            dy_i = int(round(tip_y0 + 0.4 + 34.0 * (fall_t ** 2)))
                        if 0 <= dx_i < config.cols and 0 <= dy_i <= int(water_line_y):
                            if d_lum > grid_lum[dy_i, dx_i]:
                                grid_lum[dy_i, dx_i] = d_lum
                                grid_rgb[dy_i, dx_i] = (195.0, 240.0, 255.0)

            # Twinkling stars & slanted falling rain drawn AFTER water-arc collapse so they fill emptied sky
            star_twinkle = star_base * (0.55 + 0.45 * np.sin(star_phase + t_sec * star_freq)) * reveal
            for sx_i, sy_i, s_lum in zip(star_x, star_y, star_twinkle):
                if effective_sky_mask[sy_i, sx_i] and s_lum > grid_lum[sy_i, sx_i]:
                    grid_lum[sy_i, sx_i] = s_lum
                    grid_rgb[sy_i, sx_i] = (205.0, 232.0, 255.0)

            for k in range(3):
                ry = np.rint((rain_y0 + rain_spd * t_sec - k * 1.1) % max(1.0, water_line_y)).astype(np.int32)
                rx = np.rint((rain_x0 - rain_spd * 0.22 * t_sec + k * 0.24) % config.cols).astype(np.int32)
                ry = np.clip(ry, 0, int(water_line_y) - 1)
                rx = np.clip(rx, 0, config.cols - 1)
                r_lum = (68.0 - k * 16.0) * reveal
                valid_rain = effective_sky_mask[ry, rx]
                if np.any(valid_rain):
                    ry_v, rx_v = ry[valid_rain], rx[valid_rain]
                    np.maximum.at(grid_lum, (ry_v, rx_v), r_lum)
                    grid_rgb[ry_v, rx_v] = (88.0, 138.0, 198.0)

            # Camera zoom-in + close-up face focus sequence (between 3.0s and 7.4s on 12s timeline)
            hud_stance_label = "stance water   musashi"
            if has_closeup and t_zoom_in_start <= t_sec <= t_zoom_out_end:
                if t_sec < t_zoom_in_end:
                    u = (t_sec - t_zoom_in_start) / max(0.01, t_zoom_in_end - t_zoom_in_start)
                    cam_prog = u * u * (3.0 - 2.0 * u)
                elif t_sec <= t_zoom_out_start:
                    cam_prog = 1.0
                else:
                    u = 1.0 - (t_sec - t_zoom_out_start) / max(0.01, t_zoom_out_end - t_zoom_out_start)
                    cam_prog = u * u * (3.0 - 2.0 * u)

                # Gentle zoom toward Musashi's face before crossfading to full close-up panel
                zoom = 1.0 + cam_prog * 0.65
                face_cx = config.cols * 0.495
                face_cy = y_off + scene_h * 0.295
                zx = face_cx + (xx - face_cx) / zoom
                zy = face_cy + (yy - face_cy) / zoom
                grid_lum = _bilinear_warp(grid_lum, zx, zy)
                grid_rgb = np.stack(
                    [
                        _bilinear_warp(grid_rgb[:, :, 0], zx, zy),
                        _bilinear_warp(grid_rgb[:, :, 1], zx, zy),
                        _bilinear_warp(grid_rgb[:, :, 2], zx, zy),
                    ],
                    axis=-1,
                )

                # Crossfade smoothly into the close-up manga face with living micro-animations
                close_alpha = np.clip((cam_prog - 0.32) / 0.48, 0.0, 1.0)
                if close_alpha > 0.01:
                    hud_stance_label = "focus   stillness"
                    # Gentle breathing + subtle continuous cinematic push-in + wind flutter on hair
                    hold_t = max(0.0, t_sec - t_zoom_in_end)
                    close_zoom = 1.0 + min(0.06, hold_t * 0.022)
                    breathe_y = math.sin(t_sec * 1.8) * 0.55
                    hair_sway_x = np.sin(yy * 0.14 - t_sec * 3.4) * 0.55 * (yy < rows * 0.58)
                    hair_sway_y = np.cos(xx * 0.11 - t_sec * 2.8) * 0.30 * (yy < rows * 0.58)

                    cx_c, cy_c = config.cols * 0.5, rows * 0.5
                    czx = cx_c + (xx - cx_c) / close_zoom - hair_sway_x
                    czy = cy_c + (yy - cy_c) / close_zoom - breathe_y - hair_sway_y

                    c_lum = _bilinear_warp(close_lum_base, czx, czy)
                    c_rgb = np.stack(
                        [
                            _bilinear_warp(close_rgb_base[:, :, 0], czx, czy),
                            _bilinear_warp(close_rgb_base[:, :, 1], czx, czy),
                            _bilinear_warp(close_rgb_base[:, :, 2], czx, czy),
                        ],
                        axis=-1,
                    )

                    # Subtle moonlit water-droplet shimmer sliding down his cheek/face
                    drop_t = (t_sec - t_zoom_in_start) % 2.4
                    for dx_norm, dy_start, d_spd in ((0.41, 0.44, 5.5), (0.58, 0.49, 4.5), (0.37, 0.56, 6.2)):
                        dpx = config.cols * dx_norm + math.sin(t_sec * 2.0 + dx_norm * 10.0) * 0.35
                        dpy = rows * dy_start + drop_t * d_spd
                        dist2 = (xx - dpx) ** 2 + (yy - dpy) ** 2
                        drop_glow = np.exp(-dist2 / 1.4) * 185.0 * min(1.0, drop_t * 3.0)
                        c_lum = np.maximum(c_lum, drop_glow)
                        d_mask = drop_glow > 45.0
                        c_rgb[d_mask] = (185.0, 232.0, 255.0)

                    grid_lum = grid_lum * (1.0 - close_alpha) + c_lum * close_alpha
                    grid_rgb = grid_rgb * (1.0 - close_alpha) + c_rgb * close_alpha

            if is_braille:
                sub_lum = np.repeat(np.repeat(grid_lum, 4, axis=0), 2, axis=1)
                dot_on = sub_lum > (12.0 + bayer_full * 110.0)
                dot_blocks = dot_on.reshape(rows, 4, config.cols, 2)
                indices = (dot_blocks * braille_bits[None, :, None, :]).sum(axis=(1, 3))
            elif is_dots:
                indices = None
            else:
                dither_lum = grid_lum
                if config.dither > 0.0:
                    dither_lum = np.clip(
                        grid_lum + (bayer_cell - 0.5) * (255.0 * config.dither),
                        0.0,
                        255.0,
                    )
                norm = np.clip((dither_lum - 8.0) / 247.0, 0.0, 1.0)
                indices = np.where(
                    dither_lum <= 8.0,
                    0,
                    np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1),
                )
                if config.shimmer_pools and (pool_bounds is not None or n_levels >= 20):
                    indices = _apply_pool_shimmer(
                        indices, grid_lum, yy, xx, frame_idx, n_levels, pool_bounds
                    )
                if config.edge_aware:
                    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)

            if is_dots and dot_mask is not None:
                lum_scale = np.clip(grid_lum, 0.0, 255.0) / 255.0
                if config.dither > 0.0:
                    lum_scale = np.clip(lum_scale + (bayer_cell - 0.5) * config.dither, 0.0, 1.0)
                cell_rgb_f = np.clip(grid_rgb * 1.22 * lum_scale[:, :, None], 0.0, 255.0)
                colored_tiles = np.clip(cell_rgb_f[:, :, None, None, :] * dot_mask[None, None, :, :, None], 0.0, 255.0).astype(np.uint8)
            else:
                cell_rgb_u16 = np.clip(grid_rgb * 1.15, 0.0, 255.0).astype(np.uint16)
                glyph_masks = mask_atlas[indices][:, :, :, :, None].astype(np.uint16)
                colored_tiles = ((glyph_masks * cell_rgb_u16[:, :, None, None, :]) >> 8).astype(np.uint8)
            rendered_top = colored_tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)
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
            tdraw.text((84, 86), hud_stance_label, font=hud_font, fill=hud_col)
            brand_w = tdraw.textlength(config.hud_brand, font=hud_font)
            tdraw.text(
                (config.width - brand_w - 84, 86), config.hud_brand, font=hud_font, fill=hud_col
            )
            tdraw.text(
                (84, top_h - 46),
                f"frame {frame_idx + 1:03d}   flow {flow_pct:3d}%",
                font=hud_font,
                fill=hud_col,
            )
            frame_rgb[:top_h] = np.asarray(top_img, dtype=np.uint8)
            frame_rgb[top_h - 2 : top_h, :] = (42, 48, 54)

            # Bottom code pane: jump cleanly on scene transitions and scroll at a constant 2.5 lines/sec
            bot_canvas = np.full((bot_h, config.width, 3), (6, 8, 10), dtype=np.uint8)
            if has_closeup:
                if t_sec < t_zoom_in_start:
                    sec_idx, sec_elapsed = 0, t_sec
                elif t_sec <= t_zoom_out_end:
                    sec_idx, sec_elapsed = 1, t_sec - t_zoom_in_start
                elif t_sec < t_strike + 1.1:
                    sec_idx, sec_elapsed = 2, t_sec - t_zoom_out_end
                else:
                    sec_idx, sec_elapsed = 3, t_sec - (t_strike + 1.1)
            else:
                sec_len = max(0.01, config.duration / 4.0)
                sec_idx = min(3, int(t_sec / sec_len))
                sec_elapsed = t_sec - sec_idx * sec_len

            scroll_y = max(
                0,
                min(max_scroll, sec_lines[sec_idx] * code_line_h + int(round(sec_elapsed * 2.5 * code_line_h))),
            )
            slice_h = min(visible_code_h, code_strip_arr.shape[0] - scroll_y)
            if slice_h > 0:
                bot_canvas[header_h : header_h + slice_h] = code_strip_arr[
                    scroll_y : scroll_y + slice_h
                ]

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
    finally:
        if audio_wav is not None and audio_wav.exists():
            audio_wav.unlink(missing_ok=True)

    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render 9:16 realistic true-color Musashi water-slash ASCII video."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("assets/musashi_water_source.jpg"),
        help="Path to the source image",
    )
    parser.add_argument(
        "--cutout",
        type=Path,
        default=Path("assets/musashi_cutout.png"),
        help="Optional transparent PNG cutout of Musashi to cleanly separate droplets",
    )
    parser.add_argument(
        "--closeup",
        type=Path,
        default=Path("assets/musashi_closeup.png"),
        help="Optional close-up manga face image for mid-video focus zoom",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/musashi_water_slash.mp4"),
        help="Output MP4 path",
    )
    parser.add_argument("--cols", type=int, default=300, help="Horizontal ASCII column count")
    parser.add_argument(
        "--detail",
        choices=["classic", "detailed", "pools", "braille", "dots"],
        default="detailed",
        help="Character detail mode (classic, detailed, pools, braille, or circular LED dots)",
    )
    parser.add_argument("--no-edge-aware", action="store_true", help="Disable Sobel directional edge glyphs")
    parser.add_argument("--no-shimmer-pools", action="store_true", help="Disable character pool shimmer")
    parser.add_argument("--dither", type=float, default=0.06, help="Ordered Bayer dither strength")
    parser.add_argument("--trail", type=float, default=0.22, help="Persistence trail decay")
    parser.add_argument("--bloom", type=float, default=0.45, help="Bloom glow strength")
    parser.add_argument("--no-audio", action="store_true", help="Disable synthesized Far-East/rain/slash soundtrack")
    parser.add_argument("--duration", type=float, default=12.0, help="Duration in seconds")
    parser.add_argument("--fps", type=int, default=60, help="Frame rate (FPS)")
    args = parser.parse_args()

    cfg = MusashiConfig(
        cols=args.cols,
        detail=args.detail,
        edge_aware=not args.no_edge_aware,
        shimmer_pools=not args.no_shimmer_pools,
        dither=args.dither,
        trail=args.trail,
        bloom=args.bloom,
        audio=not args.no_audio,
        duration=args.duration,
        fps=args.fps,
    )
    out = render_musashi_ascii_video(
        args.input, args.output, cfg, cutout_image=args.cutout, closeup_image=args.closeup
    )
    print(f"Musashi ASCII video created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
