"""9:16 split-screen ASCII-in-motion video renderer (top: animated ASCII canvas, bottom: live scrolling code)."""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


# Classic 10-level, high-density 70-level, and JIN2-style 4-pool character ramps (dark -> bright)
DENSE_CHARS = " .:-=+*#%@"
DETAILED_CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
JIN2_POOLS = (" .,:;!il1", "rtfjcvxz=+", "aeoun0{}[]<>", "08B$#&%Q")
EDGE_CHARS = ("|", "-", "/", "\\")

PALETTES: dict[str, dict[str, object]] = {
    # Ice-cyan / silver-white palette
    "ice": {
        "ramp": [
            (0, 0, 0),
            (18, 48, 68),
            (32, 85, 115),
            (55, 135, 170),
            (95, 180, 210),
            (145, 215, 235),
            (195, 238, 250),
            (225, 246, 255),
            (245, 252, 255),
            (255, 255, 255),
        ],
        "hud": (195, 235, 248),
        "accent": (75, 200, 235),
        "highlight_bg": (16, 54, 72),
        "spark": (255, 245, 210),
    },
    # Warm ivory-gold-crimson Sistine palette
    "sistine": {
        "ramp": [
            (0, 0, 0),
            (68, 22, 24),
            (115, 42, 34),
            (160, 78, 46),
            (196, 122, 72),
            (222, 165, 110),
            (238, 202, 155),
            (248, 228, 195),
            (253, 244, 226),
            (255, 252, 245),
        ],
        "hud": (245, 224, 190),
        "accent": (235, 155, 75),
        "highlight_bg": (64, 34, 22),
        "spark": (255, 235, 165),
    },
    # Violet-magenta / molten core palette
    "currents": {
        "ramp": [
            (0, 0, 0),
            (48, 20, 62),
            (85, 36, 108),
            (130, 58, 152),
            (175, 88, 185),
            (215, 128, 195),
            (238, 172, 210),
            (248, 212, 230),
            (254, 238, 248),
            (255, 255, 255),
        ],
        "hud": (235, 210, 245),
        "accent": (215, 95, 195),
        "highlight_bg": (58, 22, 68),
        "spark": (255, 185, 95),
    },
}


@dataclass(frozen=True)
class AsciiMotionConfig:
    """Configuration for 9:16 split-screen ASCII video rendering."""

    width: int = 1080
    height: int = 1920
    fps: int = 60
    duration: float = 12.0
    cols: int = 160
    top_ratio: float = 0.60
    palette: str = "ice"
    chars: str = ""
    detail: str = "detailed"
    edge_aware: bool = True
    shimmer_pools: bool = True
    supersample: bool = True
    dither: float = 0.08
    glitch: float = 0.65
    color_mode: str = "rgb"
    bloom: float = 0.55
    trail: float = 0.38
    hud_brand: str = "sungurcasina"
    code_title: str = "creation_hands.py"
    motion: str = "horizontal"
    crf: int = 18
    preset: str = "medium"


def find_monospace_font(project_root: Path, bold: bool = False) -> Path | None:
    """Locate a suitable monospace font across Windows, macOS, Linux, and project assets."""
    if bold:
        candidates = [
            project_root / "assets" / "fonts" / "JetBrainsMono-Bold.ttf",
            Path("C:/Windows/Fonts/consolab.ttf"),
            Path("C:/Windows/Fonts/consola.ttf"),
            Path("/System/Library/Fonts/Menlo.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        ]
    else:
        candidates = [
            project_root / "assets" / "fonts" / "JetBrainsMono-Regular.ttf",
            Path("C:/Windows/Fonts/consola.ttf"),
            Path("/System/Library/Fonts/Menlo.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - pow(-2.0 * t + 2.0, 3) / 2.0


def _ease_out_quart(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - pow(1.0 - t, 4)


def _build_glyph_mask_atlas(
    chars: str,
    font_path: Path | None,
    cell_w: int,
    cell_h: int,
) -> np.ndarray:
    """Pre-render an (N, cell_h, cell_w) uint8 luminance mask atlas for arbitrary RGB tinting."""
    font_size = max(7, int(cell_h * 0.92))
    font = ImageFont.truetype(str(font_path), font_size) if font_path else ImageFont.load_default()

    atlas = np.zeros((len(chars), cell_h, cell_w), dtype=np.uint8)
    for idx, ch in enumerate(chars):
        if ch == " ":
            continue
        img = Image.new("L", (cell_w, cell_h), 0)
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), ch, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = (cell_w - tw) // 2 - bbox[0]
        ty = (cell_h - th) // 2 - bbox[1]
        draw.text((tx, ty), ch, font=font, fill=255)
        atlas[idx] = np.asarray(img, dtype=np.uint8)
    return atlas


def _build_braille_mask_atlas(cell_w: int, cell_h: int) -> np.ndarray:
    """Pre-render all 256 2x4 Braille dot patterns as (256, cell_h, cell_w) uint8 masks."""
    # Standard Unicode Braille bit positions for (sub_row, sub_col)
    bit_coords = (
        (0, 0, 0),
        (1, 0, 1),
        (2, 0, 2),
        (0, 1, 3),
        (1, 1, 4),
        (2, 1, 5),
        (3, 0, 6),
        (3, 1, 7),
    )
    dot_templates = np.zeros((8, cell_h, cell_w), dtype=np.uint8)
    sub_w = cell_w / 2.0
    sub_h = cell_h / 4.0
    rx = max(0.7, sub_w * 0.34)
    ry = max(0.7, sub_h * 0.34)
    yy, xx = np.mgrid[0:cell_h, 0:cell_w]
    for sr, sc, bit in bit_coords:
        cx = (sc + 0.5) * sub_w - 0.5
        cy = (sr + 0.5) * sub_h - 0.5
        dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        dot_templates[bit] = np.clip((1.25 - dist) * 255.0, 0.0, 255.0).astype(np.uint8)

    atlas = np.zeros((256, cell_h, cell_w), dtype=np.uint8)
    for mask in range(1, 256):
        combined = np.zeros((cell_h, cell_w), dtype=np.uint8)
        for bit in range(8):
            if mask & (1 << bit):
                np.maximum(combined, dot_templates[bit], out=combined)
        atlas[mask] = combined
    return atlas


def _build_dot_mask(cell_w: int, cell_h: int, radius_ratio: float = 0.44) -> np.ndarray:
    """Build an anti-aliased circular LED/CRT dot mask of shape (cell_h, cell_w)."""
    yy, xx = np.mgrid[0:cell_h, 0:cell_w]
    cx = (cell_w - 1) * 0.5
    cy = (cell_h - 1) * 0.5
    rx = max(0.8, cell_w * radius_ratio)
    ry = max(0.8, cell_h * radius_ratio)
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return np.clip((1.15 - dist) * cell_w * 0.65 + 0.5, 0.0, 1.0).astype(np.float32)


def _apply_chromatic_glitch(
    img_rgb: np.ndarray,
    amount: float,
    seed: int,
) -> np.ndarray:
    """Apply horizontal row-slip and red/cyan chromatic aberration during high-energy impact."""
    if amount <= 0.01:
        return img_rgb
    out = img_rgb.copy()
    h, w, _ = out.shape
    shift = max(1, int(round(amount * 14.0)))
    # Red vs Cyan horizontal channel split
    out[:, :, 0] = np.roll(out[:, :, 0], shift, axis=1)
    out[:, :, 2] = np.roll(out[:, :, 2], -shift, axis=1)

    # Sparse horizontal scanline slice slips
    rng = np.random.default_rng(seed)
    n_slices = max(2, int(round(amount * 8)))
    for _ in range(n_slices):
        y0 = int(rng.integers(0, max(1, h - 16)))
        sh = int(rng.integers(4, min(28, h - y0 + 1)))
        dx = int(rng.integers(-shift * 2, shift * 2 + 1))
        if dx != 0:
            out[y0 : y0 + sh] = np.roll(out[y0 : y0 + sh], dx, axis=1)
    return out


def _palette_lut(ramp: list[tuple[int, int, int]]) -> np.ndarray:
    """Interpolate a list of RGB stops into a smooth 256-entry (256, 3) uint8 LUT."""
    stops = np.linspace(0.0, 255.0, len(ramp))
    x = np.arange(256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    arr = np.asarray(ramp, dtype=np.float32)
    for ch in range(3):
        lut[:, ch] = np.clip(np.interp(x, stops, arr[:, ch]), 0.0, 255.0).astype(np.uint8)
    return lut


def _apply_pool_shimmer(
    indices: np.ndarray,
    grid_lum: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    frame_idx: int,
    n_levels: int,
    pool_bounds: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Apply deterministic spatial-temporal character hashing within each brightness tier."""
    active = (grid_lum > 16.0) & (indices > 0) & (indices < n_levels)
    if not np.any(active):
        return indices
    cell_hash = (yy * 7919 + xx * 104729 + (frame_idx // 2) * 3571) % 9973
    if pool_bounds:
        out = indices.copy()
        n_pools = len(pool_bounds)
        tier = np.clip((grid_lum / 255.0 * n_pools).astype(np.int32), 0, n_pools - 1)
        for p_idx, (lo, hi) in enumerate(pool_bounds):
            mask = active & (tier == p_idx)
            if np.any(mask):
                span = max(1, hi - lo)
                out[mask] = lo + (cell_hash[mask] % span)
        return out
    jitter = (cell_hash % 5) - 2
    shimmered = np.clip(indices + jitter, 1, n_levels - 1)
    return np.where(active, shimmered, indices)


def _apply_edge_chars(
    indices: np.ndarray,
    grid_lum: np.ndarray,
    edge_base_idx: int,
    edge_threshold: float = 48.0,
) -> np.ndarray:
    """Override strong luminance gradients with directional edge glyphs (|, -, /, \\)."""
    p = np.pad(grid_lum, 1, mode="edge")
    gx = (p[0:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[0:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[0:-2, 0:-2] + 2.0 * p[0:-2, 1:-1] + p[0:-2, 2:])
    mag = np.hypot(gx, gy) * 0.25

    edge_mask = (mag > edge_threshold) & (grid_lum > 18.0)
    if not np.any(edge_mask):
        return indices

    # Tangent direction is perpendicular to gradient (dx_t = -gy, dy_t = gx)
    tangent = np.mod(np.arctan2(gx, -gy), math.pi)
    pi8 = math.pi / 8.0
    # 0: '|', 1: '-', 2: '/', 3: '\'
    dir_code = np.full(indices.shape, 1, dtype=np.int32)
    dir_code[(tangent >= pi8) & (tangent < 3.0 * pi8)] = 3
    dir_code[(tangent >= 3.0 * pi8) & (tangent < 5.0 * pi8)] = 0
    dir_code[(tangent >= 5.0 * pi8) & (tangent < 7.0 * pi8)] = 2
    return np.where(edge_mask, edge_base_idx + dir_code, indices)


def _apply_bloom(img_rgb: np.ndarray, strength: float) -> np.ndarray:
    """Fast 4x-downsampled dual-radius Gaussian bloom pass for cinematic glow."""
    if strength <= 0.0:
        return img_rgb
    h, w, _ = img_rgb.shape
    dw, dh = max(1, w // 4), max(1, h // 4)
    bright = np.clip((img_rgb.astype(np.float32) - 90.0) * (255.0 / 165.0), 0.0, 255.0).astype(np.uint8)
    small = Image.fromarray(bright).resize((dw, dh), resample=Image.Resampling.BILINEAR)
    inner = np.asarray(small.filter(ImageFilter.GaussianBlur(radius=3.0)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    outer = np.asarray(small.filter(ImageFilter.GaussianBlur(radius=9.0)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    glow = (inner * 0.65 + outer * 0.50) * strength
    return np.clip(img_rgb.astype(np.float32) + glow, 0.0, 255.0).astype(np.uint8)


def _split_hands_rgb(source_img: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Split the source image into left and right RGB hand images."""
    rgb = source_img.convert("RGB")
    w, h = rgb.size
    mid = w // 2
    return rgb.crop((0, 0, mid, h)), rgb.crop((mid, 0, w, h))


def _place_hand_rgb(
    canvas_rgb: np.ndarray,
    hand_img: Image.Image,
    x_offset: float,
    y_offset: float,
    scale_x: float,
    scale_y: float,
    angle_deg: float = 0.0,
    pivot_norm: tuple[float, float] = (0.0, 0.5),
) -> None:
    """Composite an RGB hand onto the target (H, W, 3) canvas with optional joint pivot rotation."""
    src_img = hand_img
    if abs(angle_deg) > 1e-3:
        hw, hh = hand_img.size
        src_img = hand_img.rotate(
            angle_deg,
            resample=Image.Resampling.BILINEAR,
            center=(hw * pivot_norm[0], hh * pivot_norm[1]),
            fillcolor=(0, 0, 0),
        )
    ch, cw, _ = canvas_rgb.shape
    inv_sx = 1.0 / max(1e-6, scale_x)
    inv_sy = 1.0 / max(1e-6, scale_y)
    matrix = (
        inv_sx,
        0.0,
        -x_offset * inv_sx,
        0.0,
        inv_sy,
        -y_offset * inv_sy,
    )
    warped = src_img.transform(
        (cw, ch),
        Image.Transform.AFFINE,
        matrix,
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    patch = np.asarray(warped, dtype=np.float32)
    np.maximum(canvas_rgb, patch, out=canvas_rgb)


def _bilinear_warp(
    field: np.ndarray,
    src_x: np.ndarray,
    src_y: np.ndarray,
) -> np.ndarray:
    """Warp a (rows, cols) luminance field using sub-pixel displacement coordinates."""
    h, w = field.shape
    sx = np.clip(src_x, 0.0, w - 1.001)
    sy = np.clip(src_y, 0.0, h - 1.001)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = sx - x0
    fy = sy - y0
    v00 = field[y0, x0]
    v10 = field[y0, x1]
    v01 = field[y1, x0]
    v11 = field[y1, x1]
    return (
        v00 * (1.0 - fx) * (1.0 - fy)
        + v10 * fx * (1.0 - fy)
        + v01 * (1.0 - fx) * fy
        + v11 * fx * fy
    )


_TOKEN_RE = re.compile(
    r"(#.*$)"
    r"|(\"\"\".*?\"\"\"|\".*?\"|'.*?')"
    r"|(\b(?:def|return|if|else|for|in|import|from|as|with|class|None|True|False)\b)"
    r"|(\b\d+(?:\.\d+)?\b)"
)


def _draw_syntax_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    line: str,
    font: ImageFont.ImageFont,
    accent: tuple[int, int, int],
) -> None:
    """Fast regex-based Python syntax highlighting."""
    pos = 0
    cur_x = x
    default_col = (198, 208, 218)
    comment_col = (98, 128, 118)
    string_col = (165, 214, 167)
    kw_col = accent
    num_col = (240, 198, 116)

    for m in _TOKEN_RE.finditer(line):
        start, end = m.span()
        if start > pos:
            seg = line[pos:start]
            draw.text((cur_x, y), seg, font=font, fill=default_col)
            cur_x += int(draw.textlength(seg, font=font))
        tok = m.group(0)
        if m.group(1) is not None:
            col = comment_col
        elif m.group(2) is not None:
            col = string_col
        elif m.group(3) is not None:
            col = kw_col
        else:
            col = num_col
        draw.text((cur_x, y), tok, font=font, fill=col)
        cur_x += int(draw.textlength(tok, font=font))
        pos = end

    if pos < len(line):
        draw.text((cur_x, y), line[pos:], font=font, fill=default_col)


def _render_code_strip(
    code_lines: list[str],
    width: int,
    line_h: int,
    font: ImageFont.ImageFont,
    accent: tuple[int, int, int],
) -> Image.Image:
    """Pre-render all code lines into a single tall strip image."""
    total_h = max(1, len(code_lines) * line_h)
    strip = Image.new("RGB", (width, total_h), (6, 8, 10))
    draw = ImageDraw.Draw(strip)
    for idx, raw_line in enumerate(code_lines):
        y = idx * line_h + 2
        lineno = f"{idx + 1:3d}"
        draw.text((28, y), lineno, font=font, fill=(78, 88, 98))
        trimmed = raw_line[:88]
        _draw_syntax_line(draw, 92, y, trimmed, font, accent)
    return strip


def render_ascii_in_motion_video(
    source_image: Path,
    output_video: Path,
    config: AsciiMotionConfig = AsciiMotionConfig(),
    project_root: Path | None = None,
) -> Path:
    """Render a 9:16 split-screen ASCII-in-motion video from a source image."""
    if not source_image.exists():
        raise FileNotFoundError(f"Source image not found: {source_image}")

    root = project_root or Path(__file__).resolve().parents[2]
    pal = PALETTES.get(config.palette, PALETTES["ice"])
    ramp: list[tuple[int, int, int]] = pal["ramp"]  # type: ignore[assignment]
    hud_col: tuple[int, int, int] = pal["hud"]  # type: ignore[assignment]
    accent_col: tuple[int, int, int] = pal["accent"]  # type: ignore[assignment]
    hl_bg: tuple[int, int, int] = pal["highlight_bg"]  # type: ignore[assignment]

    font_bold = find_monospace_font(root, bold=True)
    font_reg = find_monospace_font(root, bold=False)

    top_h = int(round(config.height * config.top_ratio))
    bot_h = config.height - top_h

    # Top ASCII canvas grid (high density)
    cell_w = config.width // config.cols
    cell_h = max(10, int(round(cell_w * 1.75)))
    rows = top_h // cell_h
    grid_w = config.cols * cell_w
    grid_h = rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = (top_h - grid_h) // 2

    # Choose glyph mask atlas (Braille 2x4, circular LED dots, or classic/detailed/pools ASCII + edges)
    is_braille = config.detail == "braille"
    is_dots = config.detail == "dots"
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

    base_lut = _palette_lut(ramp)
    # 3-stop cosmic purple gradient LUTs: lavender -> electric violet -> deep blue-purple
    lavender_lut = _palette_lut([
        (0, 0, 0),
        (115, 62, 145),
        (145, 84, 175),
        (172, 108, 202),
        (195, 132, 224),
        (214, 156, 238),
        (228, 180, 248),
        (240, 205, 252),
        (248, 228, 255),
        (255, 248, 255),
    ])
    violet_lut = _palette_lut([
        (0, 0, 0),
        (82, 24, 165),
        (108, 34, 200),
        (134, 46, 228),
        (158, 62, 248),
        (178, 86, 255),
        (198, 118, 255),
        (218, 154, 255),
        (236, 194, 255),
        (252, 234, 255),
    ])
    indigo_lut = _palette_lut([
        (0, 0, 0),
        (46, 24, 155),
        (62, 34, 192),
        (80, 48, 222),
        (98, 66, 245),
        (118, 88, 255),
        (142, 116, 255),
        (168, 148, 255),
        (198, 186, 255),
        (232, 226, 255),
    ])

    # HUD and code-pane fonts
    hud_font = ImageFont.truetype(str(font_bold), 24) if font_bold else ImageFont.load_default()
    code_font = ImageFont.truetype(str(font_reg), 20) if font_reg else ImageFont.load_default()
    code_line_h = 28

    # Load this module's own source code for the live-scrolling bottom pane
    self_path = Path(__file__).resolve()
    raw_code = self_path.read_text(encoding="utf-8").splitlines()
    # Highlight the core shader, supernova, and disintegration loop
    code_lines = raw_code[450:625] if len(raw_code) > 625 else raw_code
    code_strip = _render_code_strip(code_lines, config.width, code_line_h, code_font, accent_col)
    code_strip_arr = np.asarray(code_strip, dtype=np.uint8)

    with Image.open(source_image) as img:
        left_hand_img, right_hand_img = _split_hands_rgb(img)
        full_w, full_h = img.size

    # Fit source image at its native aspect ratio and horizontal alignment (no vertical skew)
    hand_scale = (config.cols * 1.04) / full_w
    scaled_h = full_h * hand_scale * (cell_w / cell_h)
    scaled_half_w = left_hand_img.size[0] * hand_scale
    center_y = (rows - scaled_h) * 0.5

    total_frames = int(round(config.duration * config.fps))
    output_video.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{config.width}x{config.height}",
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    yy, xx = np.mgrid[0:rows, 0:config.cols]
    rng = np.random.default_rng(7)
    phase_map = rng.uniform(0.0, 2.0 * math.pi, size=(rows, config.cols)).astype(np.float32)

    # Faint diagonal volumetric light shafts in the background
    shaft_1 = np.exp(-(((xx - yy * 0.65 - 18.0) / 14.0) ** 2))
    shaft_2 = np.exp(-(((xx - yy * 0.65 - 78.0) / 18.0) ** 2))
    ambient_shafts = (shaft_1 * 22.0 + shaft_2 * 16.0).astype(np.float32)

    # Supernova ejecta sparks (high-velocity plasma particles)
    n_embers = 380
    ember_angles = rng.uniform(0.0, 2.0 * math.pi, size=n_embers)
    ember_speeds = rng.exponential(32.0, size=n_embers) + rng.uniform(16.0, 46.0, size=n_embers)
    ember_vx = np.cos(ember_angles) * ember_speeds * 1.25
    ember_vy = np.sin(ember_angles) * ember_speeds * 0.85
    ember_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_embers)
    ember_freq = rng.uniform(4.0, 10.0, size=n_embers)
    ember_life = rng.uniform(2.0, 4.4, size=n_embers)
    t_impact = config.duration * 0.52

    # Multi-octave angular noise map for an organic, asymmetric supernova front
    dx_grid = (xx - config.cols * 0.50) * 1.0
    dy_grid = (yy - rows * 0.49) * 1.75
    dist_grid = np.sqrt(dx_grid ** 2 + dy_grid ** 2)
    ang_grid = np.arctan2(dy_grid, dx_grid)
    organic_warp = (
        np.sin(ang_grid * 3.0 + 0.7) * 3.8
        + np.cos(ang_grid * 5.0 - 1.2) * 2.6
        + np.sin(ang_grid * 9.0 + 2.1) * 1.5
        + (phase_map - math.pi) * 1.6
    ).astype(np.float32)
    erode_noise = rng.uniform(0.0, 1.0, size=(rows, config.cols)).astype(np.float32)

    # Hand pixels captured at impact for synchronized Thanos-style disintegration
    dust_data: dict[str, np.ndarray] | None = None
    trail_buf: np.ndarray | None = None

    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)

    # 4x2 Bayer dither matrix (normalized 0..1) for Braille and ordered luminance dithering
    bayer_4x2 = np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0
    braille_bits = np.array([[1, 8], [2, 16], [4, 32], [64, 128]], dtype=np.int32)
    bayer_full = np.tile(bayer_4x2, (rows, config.cols))
    bayer_cell = np.tile(bayer_4x2, ((rows + 3) // 4, (config.cols + 1) // 2))[:rows, : config.cols]

    header_h = 54
    visible_code_h = bot_h - header_h
    max_scroll = max(0, code_strip_arr.shape[0] - visible_code_h)

    try:
        for frame_idx in range(total_frames):
            t_sec = frame_idx / config.fps
            t_norm = frame_idx / max(1, total_frames - 1)

            # 1) Fade in from darkness + smooth approach (horizontal or diagonal)
            reveal = _ease_out_quart(min(1.0, t_sec / 1.2))
            t_app = max(0.0, min(1.0, t_sec / t_impact))
            approach = 0.5 * (1.0 - math.cos(math.pi * t_app))
            breathe = math.sin(t_norm * 2.0 * math.pi) * 0.14

            base_x = (config.cols - scaled_half_w * 2.0) * 0.5
            left_angle = 0.0
            right_angle = 0.0
            if config.motion == "diagonal":
                # Smoothly arc around the off-screen elbow/wrist directly into the painting pose
                t_settle = _ease_in_out_cubic(min(1.0, t_sec / t_impact))
                approach = t_settle

                shift_x = (1.0 - t_settle) * 10.0
                left_x = base_x - shift_x
                right_x = base_x + scaled_half_w + shift_x

                left_y = center_y - (1.0 - t_settle) * 2.0 + breathe
                right_y = center_y + (1.0 - t_settle) * 1.0 + breathe
                left_angle = (1.0 - t_settle) * 9.0
                right_angle = -(1.0 - t_settle) * 5.5
            else:
                shift_x = (1.0 - approach) * 14.0
                left_x = base_x - shift_x
                right_x = base_x + scaled_half_w + shift_x
                left_y = center_y + breathe
                right_y = center_y + breathe

            scale_y = hand_scale * (cell_w / cell_h)
            if is_braille:
                sub_rgb = np.zeros((rows * 4, config.cols * 2, 3), dtype=np.float32)
                _place_hand_rgb(sub_rgb, left_hand_img, left_x * 2.0, left_y * 4.0, hand_scale * 2.0, scale_y * 4.0, left_angle, (-0.25, 0.55))
                _place_hand_rgb(sub_rgb, right_hand_img, right_x * 2.0, right_y * 4.0, hand_scale * 2.0, scale_y * 4.0, right_angle, (1.25, 0.45))
                grid_rgb = sub_rgb.reshape(rows, 4, config.cols, 2, 3).mean(axis=(1, 3))
                sub_lum = (0.299 * sub_rgb[:, :, 0] + 0.587 * sub_rgb[:, :, 1] + 0.114 * sub_rgb[:, :, 2]) * reveal
                grid_lum = sub_lum.reshape(rows, 4, config.cols, 2).mean(axis=(1, 3))
            elif config.supersample:
                # 2x2 sub-cell supersampling for smooth edges during slow motion/rotation
                ss_rgb = np.zeros((rows * 2, config.cols * 2, 3), dtype=np.float32)
                _place_hand_rgb(ss_rgb, left_hand_img, left_x * 2.0, left_y * 2.0, hand_scale * 2.0, scale_y * 2.0, left_angle, (-0.25, 0.55))
                _place_hand_rgb(ss_rgb, right_hand_img, right_x * 2.0, right_y * 2.0, hand_scale * 2.0, scale_y * 2.0, right_angle, (1.25, 0.45))
                grid_rgb = ss_rgb.reshape(rows, 2, config.cols, 2, 3).mean(axis=(1, 3))
                grid_lum = 0.299 * grid_rgb[:, :, 0] + 0.587 * grid_rgb[:, :, 1] + 0.114 * grid_rgb[:, :, 2]
            else:
                grid_rgb = np.zeros((rows, config.cols, 3), dtype=np.float32)
                _place_hand_rgb(grid_rgb, left_hand_img, left_x, left_y, hand_scale, scale_y, left_angle, (-0.25, 0.55))
                _place_hand_rgb(grid_rgb, right_hand_img, right_x, right_y, hand_scale, scale_y, right_angle, (1.25, 0.45))
                grid_lum = 0.299 * grid_rgb[:, :, 0] + 0.587 * grid_rgb[:, :, 1] + 0.114 * grid_rgb[:, :, 2]

            # Traveling light wave and subtle high-frequency ASCII shimmer
            wave = np.sin(xx * 0.12 + yy * 0.08 - t_sec * 2.8) * 10.0
            shimmer = np.sin(phase_map + t_sec * 8.0) * 5.5
            active = grid_lum > 14.0
            grid_lum[active] = np.clip(
                grid_lum[active] + wave[active] + shimmer[active], 0.0, 255.0
            )
            grid_lum *= reveal
            grid_rgb *= reveal

            # Background volumetric shafts (fade out with the hands after impact)
            bg_fade = 1.0 if t_sec < t_impact else max(0.0, 1.0 - (t_sec - t_impact) / 3.2)
            bg_tex = ambient_shafts * (0.65 + 0.35 * math.sin(t_sec * 1.4)) * reveal * bg_fade
            bg_dots = bg_tex + np.sin(phase_map + t_sec * 2.5) * 4.0 * bg_fade

            # 2) Pre-impact repelling energy barrier + supernova + Thanos disintegration
            burst_weight = np.zeros((rows, config.cols), dtype=np.float32)
            spark_pct = 0
            cx, cy = config.cols * 0.50, rows * 0.49
            warped_dist = np.maximum(0.0, dist_grid + organic_warp * 0.85)

            # Tension energy barrier in the gap right before touch
            t_barrier_start = max(0.0, t_impact - 0.75)
            if t_barrier_start <= t_sec < t_impact:
                bt = (t_sec - t_barrier_start) / max(0.01, t_impact - t_barrier_start)
                buildup = bt ** 1.8
                pinpoint = np.exp(-(dist_grid ** 2) / (1.8 + buildup * 4.5)) * buildup
                v_barrier = np.exp(-((dx_grid) ** 2) / 1.4) * np.exp(-((dy_grid) ** 2) / (12.0 + buildup * 28.0)) * buildup
                barrier_field = np.clip(pinpoint * 1.15 + v_barrier * 0.85, 0.0, 1.0)
                grid_lum = np.maximum(grid_lum, barrier_field * 255.0)
                burst_weight = np.maximum(burst_weight, np.clip(barrier_field * 1.3, 0.0, 1.0))
                spark_pct = int(round(buildup * 65))

            if t_sec >= t_impact:
                dt = t_sec - t_impact

                # Capture hand pixels once at impact for synchronized dust disintegration
                if dust_data is None:
                    dy_idx, dx_idx = np.where(grid_lum > 18.0)
                    n_d = len(dy_idx)
                    d_ang = np.arctan2(dy_idx - cy, dx_idx - cx) + rng.normal(0.0, 0.42, size=n_d)
                    d_spd = rng.uniform(9.0, 28.0, size=n_d)
                    d_trig = np.maximum(0.0, (warped_dist[dy_idx, dx_idx] - 3.0) / 38.0)
                    dust_data = {
                        "x0": dx_idx.astype(np.float32),
                        "y0": dy_idx.astype(np.float32),
                        "vx": (np.cos(d_ang) * d_spd * 1.25).astype(np.float32),
                        "vy": (np.sin(d_ang) * d_spd * 0.85 - rng.uniform(1.5, 5.5, size=n_d)).astype(np.float32),
                        "trig": d_trig.astype(np.float32),
                        "lum": grid_lum[dy_idx, dx_idx].astype(np.float32),
                        "life": rng.uniform(1.8, 3.4, size=n_d).astype(np.float32),
                        "phase": rng.uniform(0.0, 2.0 * math.pi, size=n_d).astype(np.float32),
                    }

                # Erode and dissolve hands where the expanding supernova front reaches them
                blast_r = dt * 38.0
                dissolve_prog = np.clip((blast_r - warped_dist + 4.0) / 14.0, 0.0, 1.0)
                solid_mask = (dissolve_prog < 0.05) | (erode_noise >= dissolve_prog)
                edge_band = np.clip((dissolve_prog + 0.35) * 1.6, 0.0, 1.0)
                burst_weight = np.maximum(burst_weight, edge_band)
                grid_lum = np.where(solid_mask, grid_lum, 0.0)

                # Composite background shafts behind the eroding hands
                grid_lum = np.maximum(grid_lum, np.clip(bg_dots, 0.0, 42.0))

                # Supernova: blinding white core + diffraction spikes + dense plasma shell
                flash = math.exp(-dt * 3.8)
                sw_env = math.exp(-dt * 0.72)

                # Horizontal, vertical, and diagonal star diffraction spikes
                spike_h = np.exp(-(dy_grid ** 2) / (1.8 + flash * 4.5)) * np.exp(-np.abs(dx_grid) / (24.0 + dt * 40.0))
                spike_v = np.exp(-(dx_grid ** 2) / (1.8 + flash * 4.0)) * np.exp(-np.abs(dy_grid) / (18.0 + dt * 30.0))
                diag1 = np.abs(dx_grid * 0.7 + dy_grid * 0.7)
                diag2 = np.abs(dx_grid * 0.7 - dy_grid * 0.7)
                spike_d = (np.exp(-(diag1 ** 2) / 2.2) + np.exp(-(diag2 ** 2) / 2.2)) * np.exp(-dist_grid / 26.0)
                starburst = (spike_h * 1.0 + spike_v * 0.9 + spike_d * 0.55) * math.exp(-dt * 2.1)

                # Wide dense plasma wavefront + concentrated blinding core
                front = np.exp(-((warped_dist - blast_r) ** 2) / 26.0)
                secondary = np.exp(-((warped_dist - max(0.0, blast_r - 12.0)) ** 2) / 32.0) * 0.6
                core = np.exp(-(warped_dist ** 2) / (7.5 + dt * 22.0)) * (flash * 1.65 + sw_env * 0.65)
                flicker = 0.86 + 0.14 * np.sin(phase_map * 2.0 + t_sec * 16.0)

                shock_field = np.clip((front * sw_env * 0.9 + secondary * sw_env + core + starburst * 0.88) * flicker, 0.0, 1.0)
                grid_lum = np.maximum(grid_lum, shock_field * 255.0)
                burst_weight = np.maximum(burst_weight, np.clip(shock_field * 1.8, 0.0, 1.0))
                spark_pct = int(round(min(1.0, max(flash, sw_env)) * 100))

                # Glowing dust/ash cloud formed from the disintegrated hand pixels
                d_dt = dt - dust_data["trig"]
                d_alive = (d_dt > 0.0) & (d_dt < dust_data["life"])
                if np.any(d_alive):
                    adt = d_dt[d_alive]
                    drag_d = (1.0 - np.exp(-1.3 * adt)) / 1.3
                    dpx = dust_data["x0"][d_alive] + dust_data["vx"][d_alive] * drag_d + np.sin(dust_data["phase"][d_alive] + adt * 6.0) * 1.4
                    dpy = dust_data["y0"][d_alive] + dust_data["vy"][d_alive] * drag_d + np.cos(dust_data["phase"][d_alive] + adt * 5.0) * 0.9
                    dix = np.rint(dpx).astype(np.int32)
                    diy = np.rint(dpy).astype(np.int32)
                    in_bounds = (dix >= 0) & (dix < config.cols) & (diy >= 0) & (diy < rows)
                    if np.any(in_bounds):
                        dfade = np.clip(1.0 - (adt[in_bounds] / dust_data["life"][d_alive][in_bounds]), 0.0, 1.0) ** 1.1
                        dlum = np.clip(dust_data["lum"][d_alive][in_bounds] * dfade * 1.45, 0.0, 255.0).astype(np.float32)
                        vx_i = dix[in_bounds]
                        vy_i = diy[in_bounds]
                        np.maximum.at(grid_lum, (vy_i, vx_i), dlum)
                        burst_weight[vy_i, vx_i] = 1.0

                # High-brightness plasma sparks ejecting from the supernova core
                for trail_k, trail_fade in ((0, 1.0), (1, 0.65), (2, 0.35)):
                    tdt = dt - trail_k * 0.032
                    if tdt <= 0.0:
                        continue
                    drag = (1.0 - np.exp(-1.1 * tdt)) / 1.1
                    px = cx + ember_vx * drag + np.sin(ember_phase + tdt * ember_freq) * 1.9
                    py = cy + ember_vy * drag + np.cos(ember_phase + tdt * ember_freq * 0.8) * 1.3
                    ix = np.rint(px).astype(np.int32)
                    iy = np.rint(py).astype(np.int32)
                    alive = (
                        (tdt < ember_life)
                        & (ix >= 0)
                        & (ix < config.cols)
                        & (iy >= 0)
                        & (iy < rows)
                    )
                    if np.any(alive):
                        sparkle = 0.72 + 0.28 * np.sin(ember_phase[alive] + tdt * 18.0)
                        fade = np.clip(1.0 - (tdt / ember_life[alive]), 0.0, 1.0)
                        lum_vals = (255.0 * fade * trail_fade * sparkle).astype(np.float32)
                        vx_idx = ix[alive]
                        vy_idx = iy[alive]
                        np.maximum.at(grid_lum, (vy_idx, vx_idx), lum_vals)
                        burst_weight[vy_idx, vx_idx] = 1.0
            else:
                grid_lum = np.maximum(grid_lum, np.clip(bg_dots, 0.0, 42.0))

            # Map luminance -> glyph mask indices (with optional ordered Bayer dithering)
            dither_lum = grid_lum
            if config.dither > 0.0 and not is_braille:
                dither_lum = np.clip(
                    grid_lum + (bayer_cell - 0.5) * (255.0 * config.dither),
                    0.0,
                    255.0,
                )

            if is_braille:
                # Combine sub-pixel hand detail with dynamic supernova/particle luminance
                dyn_lum = np.repeat(np.repeat(grid_lum, 4, axis=0), 2, axis=1)
                eff_sub = np.maximum(sub_lum, dyn_lum * 0.85)
                dot_on = eff_sub > (14.0 + bayer_full * 95.0)
                dot_blocks = dot_on.reshape(rows, 4, config.cols, 2)
                indices = (dot_blocks * braille_bits[None, :, None, :]).sum(axis=(1, 3))
            elif is_dots:
                indices = None
            else:
                norm = np.clip((dither_lum - 10.0) / 245.0, 0.0, 1.0)
                indices = np.where(
                    dither_lum <= 10.0,
                    0,
                    np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1),
                )
                if config.shimmer_pools and (pool_bounds is not None or n_levels >= 20):
                    indices = _apply_pool_shimmer(
                        indices, grid_lum, yy, xx, frame_idx, n_levels, pool_bounds
                    )
                if config.edge_aware:
                    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)

            # Compute per-cell RGB color (source RGB or smooth palette LUT)
            lum_u8 = np.clip(dither_lum, 0.0, 255.0).astype(np.uint8)
            if config.color_mode == "rgb":
                # Preserve source RGB where hands exist; fall back to palette LUT for particles/shafts
                pal_rgb = base_lut[lum_u8].astype(np.float32)
                src_max = grid_rgb.max(axis=2, keepdims=True)
                has_src = np.clip((src_max - 12.0) / 24.0, 0.0, 1.0)
                # Gentle contrast/vibrance lift so RGB characters pop on pure black
                lifted_rgb = np.clip(grid_rgb * 1.18, 0.0, 255.0)
                cell_rgb = pal_rgb * (1.0 - has_src) + lifted_rgb * has_src
            else:
                cell_rgb = base_lut[lum_u8].astype(np.float32)

            if np.any(burst_weight > 0.01):
                # Multi-hue spatial gradient across the burst: lavender -> electric violet -> deep blue-purple
                dt_g = max(0.0, t_sec - t_impact)
                hue_pos = np.clip(
                    (warped_dist / 38.0) + np.sin(ang_grid * 2.0 - dt_g * 2.2) * 0.16,
                    0.0,
                    1.0,
                )
                lav_rgb = lavender_lut[lum_u8].astype(np.float32)
                vio_rgb = violet_lut[lum_u8].astype(np.float32)
                ind_rgb = indigo_lut[lum_u8].astype(np.float32)

                w1 = np.clip(hue_pos * 2.0, 0.0, 1.0)[:, :, None]
                w2 = np.clip((hue_pos - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
                mid_rgb = lav_rgb * (1.0 - w1) + vio_rgb * w1
                burst_rgb = np.where(
                    (hue_pos <= 0.5)[:, :, None],
                    mid_rgb,
                    vio_rgb * (1.0 - w2) + ind_rgb * w2,
                )
                bw = burst_weight[:, :, None]
                cell_rgb = cell_rgb * (1.0 - bw) + burst_rgb * bw

            if is_dots and dot_mask is not None:
                # Anti-aliased circular LED/CRT dot matrix scaled by cell color
                cell_rgb_f = np.clip(cell_rgb, 0.0, 255.0)[:, :, None, None, :]
                tiles = np.clip(cell_rgb_f * dot_mask[None, None, :, :, None], 0.0, 255.0).astype(np.uint8)
            else:
                cell_rgb_u16 = np.clip(cell_rgb, 0.0, 255.0).astype(np.uint16)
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
            if config.glitch > 0.0 and t_impact <= t_sec < t_impact + 0.55:
                g_env = math.exp(-(t_sec - t_impact) * 6.5) * config.glitch
                rendered_top = _apply_chromatic_glitch(rendered_top, g_env, seed=frame_idx + 17)
            if config.bloom > 0.0:
                rendered_top = _apply_bloom(rendered_top, config.bloom)

            frame_rgb[:top_h, :, :] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered_top

            # Crisp monospace HUD overlays on the top canvas
            top_img = Image.fromarray(frame_rgb[:top_h])
            tdraw = ImageDraw.Draw(top_img)
            gap_px = max(0.4, (1.0 - approach) * 14.8 + 0.4)
            tdraw.text((48, 44), f"gap {gap_px:4.1f} px   creation", font=hud_font, fill=hud_col)
            brand_w = tdraw.textlength(config.hud_brand, font=hud_font)
            tdraw.text((config.width - brand_w - 48, 44), config.hud_brand, font=hud_font, fill=hud_col)
            tdraw.text(
                (48, top_h - 46),
                f"frame {frame_idx + 1:03d}   spark {spark_pct:3d}%",
                font=hud_font,
                fill=hud_col,
            )
            frame_rgb[:top_h] = np.asarray(top_img, dtype=np.uint8)

            # Horizontal divider line
            frame_rgb[top_h - 2 : top_h, :] = (42, 48, 54)

            # Bottom code pane (calm scrolling + slow active line highlight)
            bot_canvas = np.full((bot_h, config.width, 3), (6, 8, 10), dtype=np.uint8)
            scroll_y = int(round(t_norm * max_scroll * 0.45))
            slice_h = min(visible_code_h, code_strip_arr.shape[0] - scroll_y)
            if slice_h > 0:
                bot_canvas[header_h : header_h + slice_h] = code_strip_arr[
                    scroll_y : scroll_y + slice_h
                ]

            # Active line highlight bar advancing slowly through the code pane
            active_row = int((t_norm * 5.0) % max(1, (visible_code_h // code_line_h) - 2)) + 1
            hl_y0 = header_h + active_row * code_line_h
            hl_y1 = min(bot_h, hl_y0 + code_line_h)
            if hl_y0 < bot_h:
                region = bot_canvas[hl_y0:hl_y1].astype(np.int16)
                region = np.clip(region + np.array(hl_bg, dtype=np.int16), 0, 255).astype(np.uint8)
                bot_canvas[hl_y0:hl_y1] = region

            bot_img = Image.fromarray(bot_canvas)
            bdraw = ImageDraw.Draw(bot_img)
            bdraw.text((28, 16), config.code_title, font=code_font, fill=(140, 152, 165))
            if hl_y0 < bot_h:
                bdraw.text((8, hl_y0 + 2), ">", font=code_font, fill=accent_col)
            frame_rgb[top_h:] = np.asarray(bot_img, dtype=np.uint8)

            proc.stdin.write(frame_rgb.tobytes())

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
    parser = argparse.ArgumentParser(
        description="Render a 9:16 split-screen ASCII-in-motion video."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("input/video/creation_hands_source.jpg"),
        help="Path to the source image",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/shorts/creation_hands_in_motion.mp4"),
        help="Output MP4 path",
    )
    parser.add_argument(
        "--palette",
        choices=sorted(PALETTES.keys()),
        default="ice",
        help="Color palette (ice, sistine, currents)",
    )
    parser.add_argument(
        "--motion",
        choices=["horizontal", "diagonal"],
        default="horizontal",
        help="Hand approach trajectory (horizontal or diagonal)",
    )
    parser.add_argument("--cols", type=int, default=160, help="Horizontal ASCII column count")
    parser.add_argument(
        "--detail",
        choices=["classic", "detailed", "pools", "braille", "dots"],
        default="detailed",
        help="Character detail mode (classic, detailed, pools, braille, or circular LED dots)",
    )
    parser.add_argument(
        "--no-edge-aware",
        action="store_true",
        help="Disable Sobel directional edge glyphs (|, -, /, \\)",
    )
    parser.add_argument(
        "--no-shimmer-pools",
        action="store_true",
        help="Disable deterministic character pool shimmer",
    )
    parser.add_argument(
        "--no-supersample",
        action="store_true",
        help="Disable 2x2 sub-cell supersampling",
    )
    parser.add_argument("--dither", type=float, default=0.08, help="Ordered Bayer dither strength (0.0 disables)")
    parser.add_argument("--glitch", type=float, default=0.65, help="Impact chromatic RGB-split glitch strength (0.0 disables)")
    parser.add_argument(
        "--color-mode",
        choices=["rgb", "palette"],
        default="rgb",
        help="Color mode: source true-color RGB or stylized palette LUT",
    )
    parser.add_argument("--bloom", type=float, default=0.55, help="Bloom glow strength (0.0 disables)")
    parser.add_argument("--trail", type=float, default=0.38, help="Motion persistence trail decay (0.0 disables)")
    parser.add_argument("--duration", type=float, default=12.0, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=60, help="Frame rate (FPS)")
    args = parser.parse_args()

    cfg = AsciiMotionConfig(
        cols=args.cols,
        palette=args.palette,
        detail=args.detail,
        edge_aware=not args.no_edge_aware,
        shimmer_pools=not args.no_shimmer_pools,
        supersample=not args.no_supersample,
        dither=args.dither,
        glitch=args.glitch,
        color_mode=args.color_mode,
        bloom=args.bloom,
        trail=args.trail,
        motion=args.motion,
        duration=args.duration,
        fps=args.fps,
    )
    out = render_ascii_in_motion_video(args.input, args.output, cfg)
    print(f"ASCII-in-motion video created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
