"""Shared JIN2-style 3D point-cloud / procedural ASCII raster engine for 9:16 60 FPS videos."""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ascii_animator import (
    DENSE_CHARS,
    DETAILED_CHARS,
    EDGE_CHARS,
    JIN2_POOLS,
    PALETTES,
    _build_braille_mask_atlas,
    _build_dot_mask,
    _build_glyph_mask_atlas,
    _draw_syntax_line,
    find_monospace_font,
)

# Unified JIN2-style glyph table: special symbols + 4 brightness pools (dark -> bright)
POOLS: tuple[str, ...] = ("1il!;:", "rtfjcvxz=+", "aeoun0{}[]<>", "08B$#&%Q")
SPECIAL_CHARS: str = " .,:~+*^01|/\\-_#()x"
CHARS: str = SPECIAL_CHARS + "".join(POOLS)
AT: dict[str, int] = {ch: idx for idx, ch in enumerate(CHARS)}
FILL: np.ndarray = np.array(
    [[AT[pool[k % len(pool)]] for k in range(12)] for pool in POOLS],
    dtype=np.int32,
)


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    """Cubic Hermite smoothstep clamped to [0, 1]."""
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def rot_x(points: np.ndarray, angle: float) -> np.ndarray:
    """Rotate (N, 3) points around the X axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([points[:, 0], c * points[:, 1] - s * points[:, 2], s * points[:, 1] + c * points[:, 2]], axis=1)


def rot_y(points: np.ndarray, angle: float) -> np.ndarray:
    """Rotate (N, 3) points around the Y axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([c * points[:, 0] + s * points[:, 2], points[:, 1], -s * points[:, 0] + c * points[:, 2]], axis=1)


def rot_z(points: np.ndarray, angle: float) -> np.ndarray:
    """Rotate (N, 3) points around the Z axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1], points[:, 2]], axis=1)


def hermite_spline(keys: list[tuple[float, ...]], times: np.ndarray, pause_atol: float = 0.06) -> np.ndarray:
    """Evaluate a smooth C1 cubic Hermite spline with automatic zero-tangent pauses."""
    arr = np.asarray(keys, dtype=np.float64)
    kt = arr[:, 0]
    kv = arr[:, 1:]
    m = np.zeros_like(kv)
    if len(kv) > 2:
        m[1:-1] = (kv[2:] - kv[:-2]) / (kt[2:] - kt[:-2])[:, None]
    if len(kv) >= 2:
        m[0] = (kv[1] - kv[0]) / max(1e-6, kt[1] - kt[0])
        m[-1] = (kv[-1] - kv[-2]) / max(1e-6, kt[-1] - kt[-2])
    for j in range(1, len(kv) - 1):
        if np.allclose(kv[j], kv[j - 1], atol=pause_atol) or np.allclose(kv[j], kv[j + 1], atol=pause_atol):
            m[j] = 0.0

    idx = np.clip(np.searchsorted(kt, times) - 1, 0, max(0, len(kt) - 2))
    h = np.maximum(1e-6, kt[idx + 1] - kt[idx])
    s = np.clip((times - kt[idx]) / h, 0.0, 1.0)[:, None]
    h_col = h[:, None]
    return (
        (2.0 * s ** 3 - 3.0 * s ** 2 + 1.0) * kv[idx]
        + (s ** 3 - 2.0 * s ** 2 + s) * h_col * m[idx]
        + (-2.0 * s ** 3 + 3.0 * s ** 2) * kv[idx + 1]
        + (s ** 3 - s ** 2) * h_col * m[idx + 1]
    )


def make_camera(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Create a perspective projection camera returning (cam_x, cam_y, cam_z, view_dir)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    target_v = np.asarray(target, dtype=np.float64)
    fwd = target_v - eye_v
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    r_norm = float(np.linalg.norm(right))
    right = right / r_norm if r_norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, fwd)

    def look(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rel = points - eye_v
        return rel @ right, rel @ up, rel @ fwd, -fwd

    return look


def outline_letter(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Map geometric silhouette normal (gx, gy) to directional ASCII edge glyph indices."""
    ax, ay = np.abs(gx), np.abs(gy)
    horiz = np.where(gy > 0, AT["_"], AT["-"])
    diag = np.where(gx * gy > 0, AT["/"], AT["\\"])
    ch = np.where(ax > 2.0 * ay, AT["|"], np.where(ay > 2.0 * ax, horiz, diag))
    return np.where((ax + ay) == 0, AT["+"], ch)


@dataclass
class RasterFrame:
    """Output of a single 3D-to-ASCII rasterization pass."""

    char: np.ndarray  # (rows, cols) index into CHARS
    lum: np.ndarray  # (rows, cols) float32 luminance [0..1+]
    tag: np.ndarray  # (rows, cols) int32 palette tag
    sparkle: np.ndarray  # (rows, cols) bool highlight mask
    cell_hash: np.ndarray  # (rows, cols) deterministic spatial hash
    rows: int
    cols: int
    count: int


def raster_3d(
    t: float,
    cols: int,
    rows: int,
    aspect: float,
    points: np.ndarray,
    shade: np.ndarray,
    tags: np.ndarray,
    part_ids: np.ndarray,
    look: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    fov: float = 2.9,
    depth_gap: float = 0.035,
    glint_tags: tuple[int, ...] = (),
    edge_min: float = 0.85,
    inner_lum_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    particle_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> RasterFrame:
    """Project a 3D point cloud into a flicker-free ASCII grid with Z-buffering and geometric outlines.

    part_ids >= 0 represent solid geometry (participates in Z-buffer & silhouette outline).
    part_ids < 0 represent particles/water/sparks (occluded by solid geometry in front).
    """
    x, y, z, _ = look(points)
    zz = np.maximum(z, 0.2)
    sx = (0.5 + (x / zz) * fov * 0.5) * cols
    sy = (0.5 - (y / zz) * fov * 0.5 * aspect) * rows

    order = np.argsort(-z)  # far-to-near painter's order
    sx, sy, z = sx[order], sy[order], z[order]
    shade_s, tags_s, parts_s = shade[order], tags[order], part_ids[order]

    ix = sx.astype(np.int32)
    iy = sy.astype(np.int32)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (z > 0.2)

    part = np.full((rows, cols), -1, dtype=np.int32)
    depth = np.full((rows, cols), 99.0, dtype=np.float32)
    lum = np.zeros((rows, cols), dtype=np.float32)
    tag = np.zeros((rows, cols), dtype=np.int32)

    solid_mask = ok & (parts_s >= 0)
    if np.any(solid_mask):
        si, sj = iy[solid_mask], ix[solid_mask]
        part[si, sj] = parts_s[solid_mask]
        depth[si, sj] = z[solid_mask]
        lum[si, sj] = shade_s[solid_mask]
        tag[si, sj] = tags_s[solid_mask]
    body = part >= 0

    # Geometric silhouette detection (no luminance-threshold flicker)
    pp = np.pad(part, 1, constant_values=-1)
    pd = np.pad(depth, 1, constant_values=99.0)
    edge = np.zeros_like(body)
    gx = np.zeros((rows, cols), dtype=np.float32)
    gy = np.zeros((rows, cols), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = pp[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
            nz = pd[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
            out = body & ((nb < 0) | ((nb != part) & (nz > depth + depth_gap)))
            gx += dx * out
            gy += dy * out
            if dx == 0 or dy == 0:
                edge |= out

    rr, cc = np.mgrid[0:rows, 0:cols]
    cell_hash = (rr * 7919 + cc * 104729) % 9973
    level = np.clip((lum * 3.2).astype(np.int32), 0, 3)
    # Slow, asynchronous per-cell shimmer (never flashes the whole screen in lockstep)
    fill = FILL[level, (cell_hash + (t * 4.0 + (cell_hash % 11)).astype(np.int32)) % 12]

    sparkle = body & np.isin(tag, glint_tags) if glint_tags else np.zeros_like(body)
    char = np.where(body, np.where(edge, outline_letter(gx, gy), fill), AT[" "])
    char = np.where(sparkle, AT["*"], char)

    inner_lum = inner_lum_fn(lum) if inner_lum_fn else np.clip(0.45 + 0.55 * lum / 0.9, 0.45, 1.0)
    lum = np.where(body, np.where(edge, np.maximum(edge_min, lum), inner_lum), 0.0)

    # Occluded particles / water / dust behind solid parts
    fx = ok & (parts_s < 0) & (shade_s > 0.02)
    if np.any(fx):
        hidden = body[iy[fx], ix[fx]] & (depth[iy[fx], ix[fx]] < z[fx])
        fi = iy[fx][~hidden]
        fj = ix[fx][~hidden]
        fs = shade_s[fx][~hidden]
        ft = tags_s[fx][~hidden]
        keep = ~body[fi, fj]
        fi, fj, fs, ft = fi[keep], fj[keep], fs[keep], ft[keep]
        if len(fi) > 0:
            if particle_fn is not None:
                p_chars = particle_fn(ft, fs, fi, fj)
            else:
                p_chars = np.where(fs > 0.6, AT["*"], np.where(fs > 0.25, AT["+"], AT["."]))
            char[fi, fj] = p_chars
            lum[fi, fj] = np.clip(fs, 0.0, 1.0)
            tag[fi, fj] = ft

    return RasterFrame(
        char=char,
        lum=lum,
        tag=tag,
        sparkle=sparkle,
        cell_hash=cell_hash,
        rows=rows,
        cols=cols,
        count=int(body.sum()),
    )


def draw_star_rays(
    rf: RasterFrame,
    cy: int,
    cx: int,
    reach: int,
    glint_tag: int,
    strength: float = 1.0,
    diag: float = 0.7,
) -> None:
    """Draw a crisp 4-point + short-diagonal ASCII starburst on a RasterFrame."""
    for dist in range(1, reach + 1):
        fade = (1.0 - dist / (reach + 1)) * strength
        for dy, dx, ch in ((0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")):
            yy, xx = cy + dy * dist, cx + dx * dist * 2
            if 0 <= yy < rf.rows and 0 <= xx < rf.cols and rf.lum[yy, xx] < fade:
                rf.char[yy, xx] = AT[ch]
                rf.lum[yy, xx] = fade
                rf.tag[yy, xx] = glint_tag
        if dist <= reach // 2:
            for dy, dx, ch in ((1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")):
                yy, xx = cy + dy * dist, cx + dx * dist
                if 0 <= yy < rf.rows and 0 <= xx < rf.cols and rf.lum[yy, xx] < fade * diag:
                    rf.char[yy, xx] = AT[ch]
                    rf.lum[yy, xx] = fade * diag
                    rf.tag[yy, xx] = glint_tag
    if 0 <= cy < rf.rows and 0 <= cx < rf.cols:
        rf.char[cy, cx] = AT["*"]
        rf.lum[cy, cx] = 1.0


def apply_starbursts(rf: RasterFrame, t: float, glint_tag: int, count: int = 4, base: int = 4, swing: int = 6) -> None:
    """Add pulsing starburst rays on the brightest sparkle cells."""
    score = np.where(rf.sparkle, rf.lum + (rf.cell_hash % 7) * 0.01, 0.0)
    flat_top = np.argsort(score.ravel())[::-1][:count]
    for n, idx in enumerate(flat_top):
        if score.ravel()[idx] <= 0.0:
            break
        cy, cx = divmod(int(idx), rf.cols)
        reach = int(base + swing * (0.5 + 0.5 * math.sin(t * 7.0 + n * 1.7)))
        draw_star_rays(rf, cy, cx, reach, glint_tag)


def apply_bloom_dual(img_rgb: np.ndarray, strength: float = 0.6, threshold: float = 0.0) -> np.ndarray:
    """JIN2-style dual-radius (1/4 + 1/8) additive Gaussian bloom without harsh dark cutoffs."""
    if strength <= 0.0:
        return img_rgb
    h, w, _ = img_rgb.shape
    src = img_rgb if threshold <= 0.0 else np.clip((img_rgb.astype(np.float32) - threshold) * (255.0 / max(1.0, 255.0 - threshold)), 0.0, 255.0).astype(np.uint8)
    pil_src = Image.fromarray(src)

    w4, h4 = max(1, w // 4), max(1, h // 4)
    w8, h8 = max(1, w // 8), max(1, h // 8)
    inner = pil_src.resize((w4, h4), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=1.5)).resize((w, h), Image.Resampling.BILINEAR)
    outer = pil_src.resize((w8, h8), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=3.0)).resize((w, h), Image.Resampling.BILINEAR)

    glow = (np.asarray(inner, dtype=np.float32) * 0.75 + np.asarray(outer, dtype=np.float32) * 0.45) * strength
    return np.clip(img_rgb.astype(np.float32) + glow, 0.0, 255.0).astype(np.uint8)


def _render_safe_code_strip(
    code_lines: list[str],
    width: int,
    line_h: int,
    font: ImageFont.ImageFont,
    accent: tuple[int, int, int],
) -> Image.Image:
    """Pre-render code lines with Reels/Shorts safe-zone margins (76px lineno, 134px code, max 74 chars)."""
    total_h = max(1, len(code_lines) * line_h)
    strip = Image.new("RGB", (width, total_h), (6, 8, 10))
    draw = ImageDraw.Draw(strip)
    for idx, raw_line in enumerate(code_lines):
        y = idx * line_h + 2
        draw.text((76, y), f"{idx + 1:3d}", font=font, fill=(78, 88, 98))
        clean = raw_line.split("# type: ignore")[0].rstrip()
        trimmed = clean if len(clean) <= 74 else clean[:71] + "..."
        _draw_syntax_line(draw, 134, y, trimmed, font, accent)
    return strip


@dataclass(frozen=True)
class Ascii3DConfig:
    """Configuration for 9:16 (or standalone) 60 FPS 3D ASCII video rendering."""

    width: int = 1080
    height: int = 1920
    fps: int = 60
    duration: float = 12.0
    cols: int = 160
    top_ratio: float = 0.60
    detail: str = "pools"  # pools | detailed | classic | braille | dots
    palette: str = "ice"
    trail: float = 0.32
    bloom: float = 0.60
    split_screen: bool = True
    hud_brand: str = "@sungurcasina"
    code_title: str = "scene_3d.py"
    crf: int = 18
    preset: str = "medium"
    tag_colors: list[tuple[int, int, int]] = field(default_factory=list)


def _map_detail_indices(
    rf: RasterFrame,
    detail: str,
    bayer_cell: np.ndarray,
) -> np.ndarray | None:
    """Map RasterFrame (char/lum) into the active detail mode's glyph atlas indices."""
    if detail == "pools":
        return rf.char
    if detail == "dots":
        return None
    if detail == "braille":
        # Pack luminance into 2x4 dot density thresholds using ordered Bayer dithering
        lum_n = np.clip(rf.lum, 0.0, 1.0)
        bits = np.array([1, 8, 2, 16, 4, 32, 64, 128], dtype=np.int32)
        idx = np.zeros((rf.rows, rf.cols), dtype=np.int32)
        for k, b_val in enumerate(bits):
            thresh = ((k + 0.5) / 8.0) * 0.85 + (bayer_cell - 0.5) * 0.25
            idx += np.where(lum_n > thresh, b_val, 0)
        return idx

    ramp = DETAILED_CHARS if detail == "detailed" else DENSE_CHARS
    n_levels = len(ramp)
    lum_n = np.clip(rf.lum, 0.0, 1.0)
    idx = np.where(
        lum_n <= 0.02,
        0,
        np.clip(1 + (lum_n * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1),
    )
    return idx


def render_3d_ascii_video(
    frame_fn: Callable[[float, int, int, float], tuple[RasterFrame, str | tuple[str, str]]],
    output_video: Path,
    config: Ascii3DConfig = Ascii3DConfig(),
    source_code_path: Path | None = None,
    code_section_lines: list[int] | None = None,
    project_root: Path | None = None,
    audio_path: Path | None = None,
    audio_start: float = 0.0,
) -> Path:
    """Render a 60 FPS 3D/procedural ASCII video with optional 9:16 split-screen code pane."""
    root = project_root or Path(__file__).resolve().parents[2]
    pal = PALETTES.get(config.palette, PALETTES["ice"])
    hud_col: tuple[int, int, int] = pal["hud"]  # type: ignore[assignment]
    accent_col: tuple[int, int, int] = pal["accent"]  # type: ignore[assignment]
    hl_bg: tuple[int, int, int] = pal["highlight_bg"]  # type: ignore[assignment]

    font_bold = find_monospace_font(root, bold=True)
    font_reg = find_monospace_font(root, bold=False)

    top_h = int(round(config.height * config.top_ratio)) if config.split_screen else config.height
    bot_h = config.height - top_h

    cell_w = max(4, config.width // config.cols)
    cell_h = max(8, int(round(cell_w * 1.67)))
    rows = max(1, top_h // cell_h)
    grid_w = config.cols * cell_w
    grid_h = rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = (top_h - grid_h) // 2
    aspect = grid_w / max(1, grid_h)

    # Build atlas for selected detail mode
    dot_mask: np.ndarray | None = None
    if config.detail == "pools":
        mask_atlas = _build_glyph_mask_atlas(CHARS, font_bold, cell_w, cell_h)
    elif config.detail == "braille":
        mask_atlas = _build_braille_mask_atlas(cell_w, cell_h)
    elif config.detail == "dots":
        mask_atlas = np.empty((0, cell_h, cell_w), dtype=np.uint8)
        dot_mask = _build_dot_mask(cell_w, cell_h)
    elif config.detail == "detailed":
        mask_atlas = _build_glyph_mask_atlas(DETAILED_CHARS + "".join(EDGE_CHARS), font_bold, cell_w, cell_h)
    else:
        mask_atlas = _build_glyph_mask_atlas(DENSE_CHARS + "".join(EDGE_CHARS), font_bold, cell_w, cell_h)

    tag_palette = np.asarray(
        config.tag_colors if config.tag_colors else [(255, 255, 255)],
        dtype=np.float32,
    )

    hud_font = ImageFont.truetype(str(font_bold), 22) if font_bold else ImageFont.load_default()
    code_font = ImageFont.truetype(str(font_reg), 19) if font_reg else ImageFont.load_default()
    code_line_h = 28

    code_strip_arr: np.ndarray | None = None
    max_scroll = 0
    header_h = 54
    visible_code_h = max(0, bot_h - header_h)
    if config.split_screen and source_code_path and source_code_path.exists():
        code_lines = source_code_path.read_text(encoding="utf-8").splitlines()
        code_strip = _render_safe_code_strip(code_lines, config.width, code_line_h, code_font, accent_col)
        code_strip_arr = np.asarray(code_strip, dtype=np.uint8)
        max_scroll = max(0, code_strip_arr.shape[0] - visible_code_h)

    total_frames = int(round(config.duration * config.fps))
    output_video.parent.mkdir(parents=True, exist_ok=True)

    has_audio = audio_path is not None and audio_path.exists()
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "warning",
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
    ]
    if has_audio:
        ffmpeg_cmd.extend(["-ss", f"{audio_start:.3f}", "-i", str(audio_path)])
    ffmpeg_cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            config.preset,
            "-crf",
            str(config.crf),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if has_audio:
        ffmpeg_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    ffmpeg_cmd.extend(["-movflags", "+faststart", str(output_video)])

    err_file = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=err_file,
    )
    assert proc.stdin is not None

    bayer_4x2 = np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0
    bayer_cell = np.tile(bayer_4x2, ((rows + 3) // 4, (config.cols + 1) // 2))[:rows, : config.cols]
    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)

    try:
        for frame_idx in range(total_frames):
            t_sec = frame_idx / config.fps
            t_norm = frame_idx / max(1, total_frames - 1)

            rf, hud_info = frame_fn(t_sec, config.cols, rows, aspect)
            if isinstance(hud_info, tuple):
                top_hud, bot_hud = hud_info
            else:
                top_hud, bot_hud = hud_info, f"letters {rf.count:05,d}   t {t_sec:05.2f}s"
            indices = _map_detail_indices(rf, config.detail, bayer_cell)

            tag_idx = np.clip(rf.tag, 0, len(tag_palette) - 1)
            cell_rgb = tag_palette[tag_idx] * np.clip(rf.lum, 0.0, 1.3)[..., None]

            if config.detail == "dots" and dot_mask is not None:
                tiles = np.clip(cell_rgb[:, :, None, None, :] * dot_mask[None, None, :, :, None], 0.0, 255.0).astype(np.uint8)
            else:
                assert indices is not None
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

            if config.bloom > 0.0:
                rendered_top = apply_bloom_dual(rendered_top, strength=config.bloom)

            frame_rgb[:top_h] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered_top

            # Safe-zone HUD overlay (84px left/right, 86px top)
            top_img = Image.fromarray(frame_rgb[:top_h])
            tdraw = ImageDraw.Draw(top_img)
            tdraw.text((84, 86), top_hud, font=hud_font, fill=hud_col)
            brand_w = tdraw.textlength(config.hud_brand, font=hud_font)
            tdraw.text((config.width - brand_w - 84, 86), config.hud_brand, font=hud_font, fill=hud_col)
            tdraw.text(
                (84, top_h - 52),
                bot_hud,
                font=hud_font,
                fill=hud_col,
            )
            frame_rgb[:top_h] = np.asarray(top_img, dtype=np.uint8)

            if config.split_screen:
                frame_rgb[top_h - 2 : top_h, :] = (42, 48, 54)
                bot_canvas = np.full((bot_h, config.width, 3), (6, 8, 10), dtype=np.uint8)
                if code_strip_arr is not None:
                    if code_section_lines:
                        n_sec = len(code_section_lines)
                        sec_idx = min(n_sec - 1, int(t_norm * n_sec))
                        target_y = min(max_scroll, max(0, (code_section_lines[sec_idx] - 3) * code_line_h))
                        local_t = (t_norm * n_sec) - sec_idx
                        scroll_y = int(round(min(max_scroll, target_y + local_t * 6.0 * code_line_h)))
                    else:
                        scroll_y = int(round(t_norm * max_scroll))
                    slice_h = min(visible_code_h, code_strip_arr.shape[0] - scroll_y)
                    if slice_h > 0:
                        bot_canvas[header_h : header_h + slice_h] = code_strip_arr[scroll_y : scroll_y + slice_h]

                active_row = int((t_norm * 5.0) % max(1, (visible_code_h // code_line_h) - 2)) + 1
                hl_y0 = header_h + active_row * code_line_h
                hl_y1 = min(bot_h, hl_y0 + code_line_h)
                if hl_y0 < bot_h:
                    region = bot_canvas[hl_y0:hl_y1].astype(np.int16)
                    bot_canvas[hl_y0:hl_y1] = np.clip(region + np.array(hl_bg, dtype=np.int16), 0, 255).astype(np.uint8)

                bot_img = Image.fromarray(bot_canvas)
                bdraw = ImageDraw.Draw(bot_img)
                bdraw.text((76, 16), config.code_title, font=code_font, fill=(140, 152, 165))
                if hl_y0 < bot_h:
                    bdraw.text((48, hl_y0 + 2), ">", font=code_font, fill=accent_col)
                frame_rgb[top_h:] = np.asarray(bot_img, dtype=np.uint8)

            proc.stdin.write(frame_rgb.tobytes())
            if (frame_idx + 1) % 150 == 0 or (frame_idx + 1) == total_frames:
                print(f"Progress: {frame_idx + 1}/{total_frames} frames", flush=True)

        proc.stdin.close()
        ret = proc.wait()
        err_file.seek(0)
        stderr_out = err_file.read().decode("utf-8", errors="replace")
        if ret != 0:
            raise RuntimeError(f"FFmpeg error (code {ret}): {stderr_out}")
    except Exception:
        proc.kill()
        raise
    finally:
        err_file.close()

    return output_video

