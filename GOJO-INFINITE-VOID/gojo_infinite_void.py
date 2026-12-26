"""Standalone Gojo Satoru — Six Eyes to Infinite Void ASCII renderer (1080x1152, 60 FPS, pools)."""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CHAR_POOLS = (" .,:;!il1", "rtfjcvxz=+", "aeoun0{}[]<>", "08B$#&%Q")
EDGE_CHARS = ("|", "-", "/", "\\")


@dataclass(frozen=True)
class GojoVoidConfig:
    """Configuration for standalone 1080x1152 Gojo Six Eyes -> Infinite Void ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 180
    bloom: float = 0.50
    trail: float = 0.34
    dither: float = 0.02
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _find_monospace_font() -> Path | None:
    for p in (
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
    ):
        if p.exists():
            return p
    return None


def _build_glyph_mask_atlas(chars: str, font_path: Path | None, cell_w: int, cell_h: int) -> np.ndarray:
    font_size = max(8, int(round(cell_h * 0.92)))
    font = ImageFont.truetype(str(font_path), font_size) if font_path else ImageFont.load_default()
    atlas = np.zeros((len(chars), cell_h, cell_w), dtype=np.uint8)
    for idx, ch in enumerate(chars):
        if ch == " ":
            continue
        im = Image.new("L", (cell_w, cell_h), 0)
        draw = ImageDraw.Draw(im)
        bbox = draw.textbbox((0, 0), ch, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((cell_w - tw) / 2 - bbox[0], (cell_h - th) / 2 - bbox[1]), ch, font=font, fill=255)
        atlas[idx] = np.asarray(im, dtype=np.uint8)
    return atlas


def _apply_pool_shimmer(
    indices: np.ndarray,
    grid_lum: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    frame_idx: int,
    n_levels: int,
    pool_bounds: list[tuple[int, int]],
) -> np.ndarray:
    h = (xx * 374761393 + yy * 668265263 + (frame_idx // 2) * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    out = indices.copy()
    for lo, hi in pool_bounds:
        span = max(1, hi - lo)
        mask = (indices >= lo) & (indices < hi)
        if np.any(mask):
            out[mask] = lo + (h[mask] % span)
    return np.where(grid_lum > 10.0, np.clip(out, 1, n_levels - 1), 0)


def _apply_edge_chars(
    indices: np.ndarray,
    grid_lum: np.ndarray,
    edge_base_idx: int,
    edge_threshold: float = 46.0,
) -> np.ndarray:
    gx = np.zeros_like(grid_lum)
    gy = np.zeros_like(grid_lum)
    gx[:, 1:-1] = grid_lum[:, 2:] - grid_lum[:, :-2]
    gy[1:-1, :] = grid_lum[2:, :] - grid_lum[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    strong = mag > edge_threshold
    ang = np.arctan2(gy, gx)
    # 0 -> '|', 1 -> '-', 2 -> '/', 3 -> '\'
    edge_type = np.where(
        (np.abs(ang) < math.pi / 8) | (np.abs(ang) > 7 * math.pi / 8),
        0,
        np.where((np.abs(np.abs(ang) - math.pi / 2) < math.pi / 8), 1, np.where(ang * 1.0 > 0, 3, 2)),
    )
    return np.where(strong, edge_base_idx + edge_type, indices)


def _apply_bloom(img_rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.01:
        return img_rgb
    pil = Image.fromarray(img_rgb)
    glow_sm = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=3.0)), dtype=np.float32)
    glow_lg = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=9.0)), dtype=np.float32)
    blended = img_rgb.astype(np.float32) + (0.55 * glow_sm + 0.45 * glow_lg) * strength
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _prepare_gojo_color_foreground(src_path: Path) -> Image.Image:
    with Image.open(src_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    nx, ny = xx / float(w), yy / float(h)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    eye_left = ((nx - 0.4494) ** 2 + (ny - 0.3489) ** 2) < (0.055**2)
    eye_right = ((nx - 0.5628) ** 2 + (ny - 0.3476) ** 2) < (0.055**2)
    in_eyes = eye_left | eye_right
    is_sky = (~in_eyes) & (b > r + 6.0) & (lum < 205.0) & (lum > 52.0)
    bg_scale = np.where(is_sky, 0.52, 1.0).astype(np.float32)
    dist_c = np.sqrt(((nx - 0.50) / 0.62) ** 2 + ((ny - 0.48) / 0.62) ** 2)
    vig = np.clip(1.0 - np.maximum(0.0, dist_c - 0.74) * 0.42, 0.58, 1.0).astype(np.float32)
    return Image.fromarray(np.clip(arr * (bg_scale[:, :, None] * vig[:, :, None]), 0.0, 255.0).astype(np.uint8))


def _sample_portrait_zoom(
    src_img: Image.Image,
    cols: int,
    rows: int,
    canvas_aspect: float,
    zoom: float,
    focus_nx: float,
    focus_ny: float,
) -> np.ndarray:
    sw, sh = src_img.size
    base_h = float(sh)
    base_w = base_h * canvas_aspect
    crop_w, crop_h = max(12.0, base_w / zoom), max(12.0, base_h / zoom)
    shift_t = _smoothstep(min(1.0, (zoom - 1.0) / 1.8))
    cx = (0.50 * (1.0 - shift_t) + focus_nx * shift_t) * sw
    cy = (0.50 * (1.0 - shift_t) + focus_ny * shift_t) * sh
    box = (cx - crop_w * 0.5, cy - crop_h * 0.5, cx + crop_w * 0.5, cy + crop_h * 0.5)
    cropped = src_img.transform((cols, rows), Image.Transform.EXTENT, box, resample=Image.Resampling.BICUBIC)
    return np.asarray(cropped, dtype=np.float32)


def _infinite_void_cosmos(
    xx: np.ndarray,
    yy: np.ndarray,
    cols: int,
    rows: int,
    cell_aspect: float,
    t_sec: float,
    void_strength: float,
    star_angles: np.ndarray,
    star_radii: np.ndarray,
    star_speeds: np.ndarray,
    star_hues: np.ndarray,
) -> np.ndarray:
    dx = (xx - cols * 0.5) / (cols * 0.5)
    dy = ((yy - rows * 0.5) / (rows * 0.5)) / cell_aspect
    r = np.sqrt(dx * dx + dy * dy) + 1e-4
    theta = np.arctan2(dy, dx)
    spin = t_sec * 1.55
    arm_1 = np.clip(np.sin(2.0 * theta - 6.8 * np.log(r + 0.07) + spin), 0.0, 1.0) ** 1.4
    arm_2 = np.clip(np.cos(4.0 * theta - 10.5 * r + spin * 1.3), 0.0, 1.0) ** 1.6
    nebula_turb = 0.5 + 0.5 * np.sin(dx * 5.2 + np.cos(dy * 4.8 + t_sec * 1.2))
    galaxy = (0.70 * arm_1 + 0.45 * arm_2 + 0.30 * nebula_turb) * np.exp(-r * 0.85)
    core_glow = np.exp(-r * 4.8)
    ring_inner = np.exp(-((r - 0.28 - 0.02 * math.sin(t_sec * 2.8)) ** 2) / (2.0 * 0.040**2))
    ring_outer = np.exp(-((r - 0.56 + 0.025 * math.cos(t_sec * 2.1)) ** 2) / (2.0 * 0.055**2))

    cosmos = np.zeros((rows, cols, 3), dtype=np.float32)
    cosmos[:, :, 0] = galaxy * 195.0 + ring_outer * 185.0 + ring_inner * 140.0 + core_glow * 220.0
    cosmos[:, :, 1] = galaxy * 135.0 + ring_outer * 95.0 + ring_inner * 235.0 + core_glow * 245.0
    cosmos[:, :, 2] = galaxy * 255.0 + ring_outer * 255.0 + ring_inner * 255.0 + core_glow * 255.0

    for s_ang, s_rad, s_spd, s_hue in zip(star_angles, star_radii, star_speeds, star_hues):
        ang = s_ang + t_sec * s_spd * 0.45
        rad = ((s_rad + t_sec * 0.38 * s_spd) % 1.32) ** 1.25
        sx = int(round(cols * 0.5 + rad * math.cos(ang) * (cols * 0.49)))
        sy = int(round(rows * 0.5 + rad * math.sin(ang) * (rows * 0.49) * cell_aspect))
        if 1 <= sx < cols - 1 and 1 <= sy < rows - 1:
            bright = 210.0 + 45.0 * math.sin(t_sec * 7.5 + s_ang * 5.0)
            col_rgb = (
                (bright * 0.55, bright * 0.95, bright)
                if s_hue < 0.35
                else ((bright * 0.92, bright * 0.65, bright) if s_hue < 0.70 else (bright, bright, bright))
            )
            cosmos[sy, sx, 0] = max(cosmos[sy, sx, 0], col_rgb[0])
            cosmos[sy, sx, 1] = max(cosmos[sy, sx, 1], col_rgb[1])
            cosmos[sy, sx, 2] = max(cosmos[sy, sx, 2], col_rgb[2])
    return np.clip(cosmos * void_strength, 0.0, 255.0)


def render_gojo_infinite_void(src_path: Path, out_path: Path, config: GojoVoidConfig) -> Path:
    """Render standalone 1080x1152 60 FPS Gojo Six Eyes -> Infinite Void ASCII animation."""
    font_path = _find_monospace_font()
    cell_w = config.width / config.cols
    cell_h = cell_w * 1.72
    rows = max(24, int(config.height / cell_h))
    cell_w_int = max(4, int(round(cell_w)))
    cell_h_int = max(6, int(round(cell_h)))
    cell_aspect = cell_w_int / max(1.0, cell_h_int)

    ramp_chars = "".join(CHAR_POOLS)
    pool_bounds: list[tuple[int, int]] = []
    offset = 0
    for p_str in CHAR_POOLS:
        pool_bounds.append((offset, offset + len(p_str)))
        offset += len(p_str)
    n_levels = len(ramp_chars)
    mask_atlas = _build_glyph_mask_atlas(ramp_chars + "".join(EDGE_CHARS), font_path, cell_w_int, cell_h_int)
    src_img = _prepare_gojo_color_foreground(src_path)

    rng = np.random.default_rng(777)
    star_angles = rng.uniform(0.0, 2.0 * math.pi, 360)
    star_radii = rng.uniform(0.04, 1.25, 360)
    star_speeds = rng.uniform(0.35, 1.35, 360)
    star_hues = rng.uniform(0.0, 1.0, 360)

    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0 - 0.5
    bayer_grid = np.tile(bayer, (rows // 4 + 1, config.cols // 4 + 1))[:rows, : config.cols]
    yy, xx = np.mgrid[0:rows, 0:config.cols]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{config.width}x{config.height}", "-r", str(config.fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(config.crf), "-preset", config.preset, str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = int(round(config.duration * config.fps))
    trail_rgb = np.zeros((rows, config.cols, 3), dtype=np.float32)
    focus_nx, focus_ny = 0.5628, 0.3476
    canvas_aspect = config.width / float(config.height)

    try:
        for frame_idx in range(total_frames):
            t_sec = frame_idx / config.fps
            if t_sec < 1.8:
                zoom, iris_w, void_w, fade_out = 1.0, 0.0, 0.0, 1.0
                eye_glow_strength, bloom_cur, use_shimmer = 0.45, 0.22, False
            elif t_sec < 4.2:
                u = _smoothstep((t_sec - 1.8) / 1.4)
                zoom, iris_w, void_w, fade_out = 1.0 + 2.35 * u, 0.0, 0.0, 1.0
                eye_glow_strength = 0.45 + 1.15 * _smoothstep((t_sec - 2.2) / 1.2)
                bloom_cur = 0.22 + 0.36 * _smoothstep((t_sec - 2.2) / 1.2)
                use_shimmer = True
            elif t_sec < 8.2:
                u = _smoothstep((t_sec - 4.2) / 4.0)
                zoom = 3.35 + 1.85 * min(1.0, u * 1.4)
                iris_w = _smoothstep((t_sec - 4.2) / 1.2) * (1.0 - _smoothstep((t_sec - 7.5) / 0.7))
                void_w = _smoothstep((t_sec - 7.5) / 0.7)
                fade_out, eye_glow_strength, bloom_cur, use_shimmer = 1.0, 1.60, config.bloom, True
            else:
                zoom, iris_w, void_w = 5.2, 0.0, 1.0
                fade_out = 1.0 - _smoothstep((t_sec - 13.5) / 1.5)
                eye_glow_strength, bloom_cur, use_shimmer = 1.0, config.bloom * fade_out, True

            if void_w < 0.99:
                portrait_rgb = _sample_portrait_zoom(src_img, config.cols, rows, canvas_aspect, zoom, focus_nx, focus_ny)
                cyan_mask = np.clip((portrait_rgb[:, :, 2] - portrait_rgb[:, :, 0]) / 40.0, 0.0, 1.0)
                boost = cyan_mask * eye_glow_strength * (1.0 + 0.35 * math.sin(t_sec * 7.5))
                portrait_rgb[:, :, 0] = np.clip(portrait_rgb[:, :, 0] + boost * 22.0, 0, 255)
                portrait_rgb[:, :, 1] = np.clip(portrait_rgb[:, :, 1] + boost * 95.0, 0, 255)
                portrait_rgb[:, :, 2] = np.clip(portrait_rgb[:, :, 2] + boost * 155.0, 0, 255)
            else:
                portrait_rgb = np.zeros((rows, config.cols, 3), dtype=np.float32)

            if iris_w > 0.01:
                dx = (xx - config.cols * 0.5) / (config.cols * 0.5)
                dy = ((yy - rows * 0.5) / (rows * 0.5)) / cell_aspect
                r, theta = np.sqrt(dx * dx + dy * dy) + 1e-4, np.arctan2(dy, dx)
                fibers = 0.5 + 0.5 * np.sin(22.0 * theta + 10.0 * np.log(r + 0.06) - t_sec * 5.2)
                tunnel = np.zeros_like(portrait_rgb)
                tunnel[:, :, 0], tunnel[:, :, 1], tunnel[:, :, 2] = fibers * 60.0, fibers * 215.0, fibers * 255.0
                sing = np.exp(-r * 13.0) * _smoothstep((t_sec - 7.1) / 0.6)
                tunnel += sing[:, :, None] * np.array([180.0, 240.0, 255.0], dtype=np.float32)
                portrait_rgb = portrait_rgb * (1.0 - iris_w * 0.88) + tunnel * iris_w

            grid_rgb = (
                portrait_rgb * (1.0 - void_w)
                + _infinite_void_cosmos(
                    xx, yy, config.cols, rows, cell_aspect, t_sec, void_w, star_angles, star_radii, star_speeds, star_hues
                )
                if void_w > 0.01
                else portrait_rgb
            ) * fade_out

            trail_rgb = np.maximum(grid_rgb, trail_rgb * ((0.12 if t_sec < 4.2 else config.trail) * fade_out))
            grid_lum = 0.2126 * trail_rgb[:, :, 0] + 0.7152 * trail_rgb[:, :, 1] + 0.0722 * trail_rgb[:, :, 2]

            dither_lum = np.clip(grid_lum + bayer_grid * (config.dither * 255.0 * fade_out), 0.0, 255.0)
            norm = np.clip((dither_lum - 10.0) / 245.0, 0.0, 1.0)
            indices = np.where(dither_lum <= 10.0, 0, np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            if use_shimmer:
                indices = _apply_pool_shimmer(indices, grid_lum, yy, xx, frame_idx, n_levels, pool_bounds)
            if t_sec >= 4.2:
                indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)

            cell_rgb = np.clip(trail_rgb * 1.15, 0.0, 255.0).astype(np.uint8)
            masks = mask_atlas[indices].astype(np.float32) / 255.0
            top_arr = np.clip(
                (masks[:, :, :, :, None] * cell_rgb[:, :, None, None, :])
                .transpose(0, 2, 1, 3, 4)
                .reshape(rows * cell_h_int, config.cols * cell_w_int, 3),
                0,
                255,
            ).astype(np.uint8)

            canvas = Image.new("RGB", (config.width, config.height), (0, 0, 0))
            cell_img = Image.fromarray(top_arr)
            if cell_img.size != (config.width, config.height):
                cell_img = cell_img.resize((config.width, config.height), Image.Resampling.BILINEAR)
            canvas.paste(cell_img, (0, 0))
            proc.stdin.write(Image.fromarray(_apply_bloom(np.asarray(canvas), bloom_cur)).tobytes())
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed.")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render standalone Gojo Six Eyes -> Infinite Void ASCII video.")
    parser.add_argument("--src", type=Path, default=Path("gojo_six_eyes.jpg"))
    parser.add_argument("--out", type=Path, default=Path("gojo_infinite_void.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    args = parser.parse_args()
    print(f"Rendered: {render_gojo_infinite_void(args.src, args.out, GojoVoidConfig(duration=args.duration))}")


if __name__ == "__main__":
    main()
