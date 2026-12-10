"""Standalone 60 FPS true-color ASCII-in-motion renderer for Dr. Doom on his Latverian throne."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageFont

DETAILED_CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
EDGE_CHARS = ("|", "-", "/", "\\")


def find_monospace_font() -> Path | None:
    """Locate a monospace font across Windows, macOS, and Linux."""
    for path in (
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ):
        if path.exists():
            return path
    return None


def _ease_out_quart(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - pow(1.0 - t, 4)


def _bilinear_warp(grid: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    h, w = grid.shape
    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    dx = (src_x - x0).astype(np.float32)
    dy = (src_y - y0).astype(np.float32)
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    v00 = grid[y0c, x0c]
    v10 = grid[y0c, x1c]
    v01 = grid[y1c, x0c]
    v11 = grid[y1c, x1c]
    out = (v00 * (1 - dx) * (1 - dy) + v10 * dx * (1 - dy) + v01 * (1 - dx) * dy + v11 * dx * dy)
    in_b = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
    return np.where(in_b, out, 0.0)


def _build_glyph_mask_atlas(chars: str, font_path: Path | None, cell_w: int, cell_h: int) -> np.ndarray:
    font_size = max(7, int(cell_h * 0.92))
    font = ImageFont.truetype(str(font_path), font_size) if font_path else ImageFont.load_default()
    atlas = np.zeros((len(chars), cell_h, cell_w), dtype=np.uint8)
    for idx, ch in enumerate(chars):
        if ch == " ":
            continue
        im = Image.new("L", (cell_w, cell_h), 0)
        from PIL import ImageDraw
        ImageDraw.Draw(im).text((0, 0), ch, font=font, fill=255)
        atlas[idx] = np.asarray(im, dtype=np.uint8)
    return atlas


def _apply_bloom(img_rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return img_rgb
    pil = Image.fromarray(img_rgb)
    b1 = np.asarray(pil.filter(ImageFilter.GaussianBlur(3.0)), dtype=np.float32)
    b2 = np.asarray(pil.filter(ImageFilter.GaussianBlur(9.0)), dtype=np.float32)
    out = img_rgb.astype(np.float32) + b1 * (strength * 0.55) + b2 * (strength * 0.35)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _apply_edge_chars(indices: np.ndarray, grid_lum: np.ndarray, edge_base_idx: int, thresh: float = 48.0) -> np.ndarray:
    gx = np.zeros_like(grid_lum)
    gy = np.zeros_like(grid_lum)
    gx[:, 1:-1] = grid_lum[:, 2:] - grid_lum[:, :-2]
    gy[1:-1, :] = grid_lum[2:, :] - grid_lum[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.abs(np.degrees(np.arctan2(gy, gx)))
    edge_idx = np.where(
        (ang < 22.5) | (ang >= 157.5),
        edge_base_idx + 0,
        np.where((ang >= 67.5) & (ang < 112.5), edge_base_idx + 1, np.where(gx * gy >= 0, edge_base_idx + 3, edge_base_idx + 2)),
    )
    return np.where(mag > thresh, edge_idx, indices)


@dataclass(frozen=True)
class DoomConfig:
    width: int = 1080
    height: int = 1350
    fps: int = 60
    duration: float = 15.0
    cols: int = 280
    dither: float = 0.06
    trail: float = 0.26
    bloom: float = 0.54
    crf: int = 18
    preset: str = "medium"


def render_doom_ascii(source_image: Path, output_video: Path, config: DoomConfig = DoomConfig()) -> Path:
    """Render standalone full-canvas 60 FPS Dr. Doom ASCII-in-motion video."""
    with Image.open(source_image) as img:
        base_rgb = img.convert("RGB")
        src_w, src_h = base_rgb.size
        hi_rgb = base_rgb.resize((src_w * 2, src_h * 2), Image.Resampling.LANCZOS)
        hi_edges = hi_rgb.convert("L").filter(ImageFilter.FIND_EDGES)

    font_bold = find_monospace_font()
    cell_w = max(3, config.width // config.cols)
    cell_h = max(5, int(round(cell_w * 1.75)))
    cell_aspect = cell_w / cell_h
    rows = config.height // cell_h
    grid_w, grid_h = config.cols * cell_w, rows * cell_h
    pad_x, pad_y = (config.width - grid_w) // 2, (config.height - grid_h) // 2

    target_w = config.cols
    target_h = max(1, int(round(config.cols * (src_h / src_w) * cell_aspect)))
    if target_h > rows - 4:
        target_h = rows - 4
        target_w = max(1, int(round(target_h / ((src_h / src_w) * cell_aspect))))
    x_off = max(0, (config.cols - target_w) // 2)
    y_off = max(0, (rows - target_h) // 2)

    n_levels = len(DETAILED_CHARS)
    mask_atlas = _build_glyph_mask_atlas(DETAILED_CHARS + "".join(EDGE_CHARS), font_bold, cell_w, cell_h)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{config.width}x{config.height}", "-r", str(config.fps),
            "-i", "-", "-c:v", "libx264", "-preset", config.preset, "-crf", str(config.crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_video),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    yy, xx = np.mgrid[0:rows, 0:config.cols]
    rng = np.random.default_rng(77)
    eye_l_x, eye_l_y = x_off + target_w * 0.428, y_off + target_h * 0.224
    eye_r_x, eye_r_y = x_off + target_w * 0.474, y_off + target_h * 0.228
    mask_cx, mask_cy = x_off + target_w * 0.451, y_off + target_h * 0.238

    n_embers = 140
    emb_x0 = rng.uniform(0.0, float(config.cols), size=n_embers)
    emb_y0 = rng.uniform(0.0, float(rows), size=n_embers)
    emb_vy = rng.uniform(9.0, 24.0, size=n_embers)
    emb_vx = rng.normal(0.0, 2.2, size=n_embers)
    emb_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_embers)
    emb_lum = rng.uniform(110.0, 230.0, size=n_embers)

    bayer4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0
    bayer_cell = np.tile(bayer4, (rows // 4 + 1, config.cols // 4 + 1))[:rows, : config.cols]

    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    trail_buf: np.ndarray | None = None
    total_frames = int(round(config.duration * config.fps))
    t_flash, t_surge, t_hold = 4.00, 5.20, 13.80
    hi_w, hi_h = hi_rgb.size
    sx, sy = hi_w / max(1, target_w), hi_h / max(1, target_h)

    try:
        for frame_idx in range(total_frames):
            t_sec = frame_idx / config.fps
            cur_zoom = 1.0
            if t_sec >= t_surge:
                u = min(1.0, (t_sec - t_surge) / max(0.1, t_hold - t_surge))
                cur_zoom = 1.0 + (u * u * (3.0 - 2.0 * u)) * 2.40

            if t_sec < t_flash:
                reveal = 0.08 + 0.18 * _ease_out_quart(t_sec / t_flash)
                flash_boost, amber_flare = 0.0, 0.0
            else:
                dt_f = t_sec - t_flash
                reveal = 0.26 + 0.74 * _ease_out_quart(min(1.0, dt_f / 0.85))
                flash_boost, amber_flare = math.exp(-dt_f * 5.2) * 0.85, math.exp(-dt_f * 2.1) * 0.85

            a, e = sx / cur_zoom, sy / cur_zoom
            c, f = (mask_cx - mask_cx / cur_zoom - x_off) * sx, (mask_cy - mask_cy / cur_zoom - y_off) * sy
            rgb_view = np.asarray(hi_rgb.transform((config.cols, rows), Image.Transform.AFFINE, (a, 0.0, c, 0.0, e, f), resample=Image.Resampling.BICUBIC), dtype=np.float32)
            edge_view = np.asarray(hi_edges.transform((config.cols, rows), Image.Transform.AFFINE, (a, 0.0, c, 0.0, e, f), resample=Image.Resampling.BILINEAR), dtype=np.float32)
            edge_view[:2, :] = edge_view[-2:, :] = edge_view[:, :2] = edge_view[:, -2:] = 0.0

            r_ch, g_ch, b_ch = rgb_view[:, :, 0], rgb_view[:, :, 1], rgb_view[:, :, 2]
            gray_view = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
            is_dark = (gray_view < 24.0) & (edge_view < 18.0)
            is_cloak = (g_ch > r_ch + 4.0) & (g_ch >= b_ch) & (gray_view > 26.0)
            is_amber = (r_ch > b_ch + 32.0) & (gray_view > 55.0)
            is_steel = (~is_dark) & (~is_cloak) & (~is_amber) & (gray_view > 58.0)

            raw_lum = np.where(is_dark, np.clip(edge_view * 0.65, 0.0, 34.0), np.maximum(np.clip(edge_view * 1.45, 0.0, 255.0) * 0.72, np.clip((gray_view - 12.0) * 1.15, 0.0, 255.0)))
            cloak_f = is_cloak.astype(np.float32)
            c_dx = np.sin(yy * 0.14 - t_sec * 1.7) * 0.65 * cloak_f
            c_dy = np.cos(xx * 0.12 - t_sec * 1.4) * 0.25 * cloak_f
            grid_lum = _bilinear_warp(raw_lum, xx - c_dx, yy - c_dy) * reveal
            grid_rgb = np.stack([_bilinear_warp(rgb_view[:, :, k], xx - c_dx, yy - c_dy) for k in range(3)], axis=-1)

            sweep_pos = ((t_sec * 0.28) % 1.35) - 0.18
            diag_coord = (yy / max(1, rows)) * 0.78 + (xx / max(1, config.cols)) * 0.22
            sweep_band = np.exp(-((diag_coord - sweep_pos) ** 2) / 0.0038)
            core_glint = sweep_band ** 2.2
            shimmer = np.where(is_steel, (sweep_band * 78.0 + core_glint * 58.0) * reveal, 0.0)
            grid_lum = np.clip(grid_lum * (1.0 + 0.08 * math.sin(t_sec * 5.7)) + shimmer + flash_boost * 42.0 + amber_flare * 38.0, 0.0, 255.0)

            for k in range(n_embers):
                ex = int(round(emb_x0[k] + emb_vx[k] * t_sec + math.sin(t_sec * 1.9 + emb_phase[k]) * 1.1)) % config.cols
                ey = int(round(emb_y0[k] - emb_vy[k] * t_sec)) % rows
                if is_dark[ey, ex]:
                    val = emb_lum[k] * 0.72 * (0.45 + 0.55 * math.sin(t_sec * 6.5 + emb_phase[k])) * min(1.0, t_sec / 0.7)
                    if val > grid_lum[ey, ex]:
                        grid_lum[ey, ex] = val
                        grid_rgb[ey, ex] = (255.0, 138.0, 52.0)

            eye_rad2 = 0.95 * (cur_zoom ** 1.35)
            for ex_b, ey_b in ((eye_l_x, eye_l_y), (eye_r_x, eye_r_y)):
                ex_c, ey_c = mask_cx + (ex_b - mask_cx) * cur_zoom, mask_cy + (ey_b - mask_cy) * cur_zoom
                eglow = np.exp(-((xx - ex_c) ** 2 + ((yy - ey_c) / max(0.4, cell_aspect)) ** 2) / eye_rad2) * 235.0 * (0.8 + 0.2 * math.sin(t_sec * 3.8)) * min(1.0, t_sec / 0.45)
                grid_lum = np.maximum(grid_lum, eglow)
                grid_rgb[eglow > 42.0] = (255.0, 62.0, 32.0)

            dither_lum = np.clip(grid_lum + (bayer_cell - 0.5) * (255.0 * config.dither), 0.0, 255.0)
            indices = np.where(dither_lum <= 8.0, 0, np.clip(1 + (np.clip((dither_lum - 8.0) / 247.0, 0.0, 1.0) * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)

            tiles = ((mask_atlas[indices][:, :, :, :, None].astype(np.uint16) * np.clip(grid_rgb * 1.15, 0.0, 255.0).astype(np.uint16)[:, :, None, None, :]) >> 8).astype(np.uint8)
            rendered = tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)
            if trail_buf is None:
                trail_buf = rendered.astype(np.float32)
            else:
                np.maximum(trail_buf * config.trail, rendered.astype(np.float32), out=trail_buf)
            rendered = _apply_bloom(np.clip(trail_buf, 0.0, 255.0).astype(np.uint8), config.bloom)
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered
            proc.stdin.write(frame_rgb.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg error ({ret})")
    except Exception:
        proc.kill()
        raise
    return output_video


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Standalone 60 FPS Dr. Doom ASCII-in-motion renderer.")
    p.add_argument("--input", type=Path, default=Path("dr_doom_source.jpg"))
    p.add_argument("--output", type=Path, default=Path("dr_doom_throne.mp4"))
    args = p.parse_args()
    print(f"Created: {render_doom_ascii(args.input, args.output)}")
