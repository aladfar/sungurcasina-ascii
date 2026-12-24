"""Standalone Berserk — The Eclipse ASCII-in-motion renderer (detailed 70-char + Sobel edges)."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

DETAILED_CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
EDGE_CHARS = ("|", "-", "/", "\\")


@dataclass(frozen=True)
class BerserkConfig:
    """Configuration for standalone 1080x1152 Berserk — The Eclipse ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 148
    bloom: float = 0.42
    trail: float = 0.30
    dither: float = 0.03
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
        draw.text(((cell_w - tw) * 0.5 - bbox[0], (cell_h - th) * 0.5 - bbox[1]), ch, font=font, fill=255)
        atlas[idx] = np.asarray(im, dtype=np.uint8)
    return atlas


def _apply_edge_chars(indices: np.ndarray, lum: np.ndarray, edge_base_idx: int, threshold: float = 75.0) -> np.ndarray:
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    gy[1:-1, :] = lum[2:, :] - lum[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    edge_idx = np.where(
        (ang < 22.5) | (ang >= 157.5),
        edge_base_idx,
        np.where(ang < 67.5, edge_base_idx + 2, np.where(ang < 112.5, edge_base_idx + 1, edge_base_idx + 3)),
    )
    return np.where(mag > threshold, edge_idx, indices)


def _apply_bloom(img_rgb: np.ndarray, intensity: float) -> np.ndarray:
    if intensity <= 0.0:
        return img_rgb
    pil_im = Image.fromarray(img_rgb, mode="RGB")
    glow_tight = np.asarray(pil_im.filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.float32)
    glow_wide = np.asarray(pil_im.filter(ImageFilter.GaussianBlur(radius=11.0)), dtype=np.float32)
    out = img_rgb.astype(np.float32) + glow_tight * (intensity * 0.75) + glow_wide * (intensity * 0.45)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _prepare_berserk_source(
    ref_path: Path,
    cols: int,
    rows: int,
    cell_aspect: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Load reference art and extract Sun/Behelit/Griffith foreground masks."""
    with Image.open(ref_path) as im:
        src = im.convert("RGB")
        sw, sh = src.size
        cropped = src.crop((int(sw * 0.08), 0, int(sw * 0.94), sh))
        cw, ch = cropped.size
        target_h = max(1, int(round(cols * (ch / cw) / cell_aspect)))
        arr = np.asarray(cropped.resize((cols, target_h), Image.Resampling.LANCZOS), dtype=np.float32)

    grid_rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    y_off = max(0, (rows - target_h) // 2 + 2)
    y_end = min(rows, y_off + target_h)
    grid_rgb[y_off:y_end] = arr[: y_end - y_off]
    grid_lum = 0.299 * grid_rgb[..., 0] + 0.587 * grid_rgb[..., 1] + 0.114 * grid_rgb[..., 2]

    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    y_rel = (yy - y_off) / max(1, target_h)
    x_rel = xx / max(1, cols)

    is_arm_fg = (x_rel >= 0.35) & (x_rel <= 0.79) & (y_rel >= 0.285) & (y_rel <= 0.405) & (grid_lum < 98.0)
    is_griffith_body = (x_rel <= 0.41) & (y_rel >= 0.0) & (y_rel <= 1.0) & (grid_lum < 140.0)
    fg_mask = (is_arm_fg | is_griffith_body).astype(np.float32)

    sky_mask = np.clip((0.82 - y_rel) / 0.14, 0.0, 1.0).astype(np.float32)
    lake_mask = ((y_rel >= 0.82) & (y_rel <= 1.0) & (fg_mask < 0.5)).astype(np.float32)

    return grid_rgb, grid_lum, fg_mask, sky_mask, lake_mask, int(y_off), int(target_h)


def render_berserk_eclipse(output_video: Path, cfg: BerserkConfig) -> Path:
    """Render standalone 1080x1152 Berserk — The Eclipse ASCII animation."""
    ref_path = Path(__file__).resolve().parent / "berserk_eclipse_ref.jpg"
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference image not found: {ref_path}")

    font_path = _find_monospace_font()
    cell_w = max(4, cfg.width // cfg.cols)
    cell_h = cell_w * 2
    rows = cfg.height // cell_h
    grid_w, grid_h = cfg.cols * cell_w, rows * cell_h
    pad_x, pad_y = (cfg.width - grid_w) // 2, (cfg.height - grid_h) // 2
    cell_aspect = cell_h / float(cell_w)

    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    n_levels = len(DETAILED_CHARS)
    mask_atlas = _build_glyph_mask_atlas(all_chars, font_path, cell_w, cell_h)

    base_rgb, base_lum, fg_mask, sky_mask, lake_mask, y_off, target_h = _prepare_berserk_source(
        ref_path, cfg.cols, rows, cell_aspect
    )

    output_video.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{cfg.width}x{cfg.height}", "-pix_fmt", "rgb24", "-r", str(cfg.fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
        "-pix_fmt", "yuv420p",
        str(output_video),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    bayer_4x2 = np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0
    bayer_cell = np.tile(bayer_4x2, ((rows + 3) // 4, (cfg.cols + 1) // 2))[:rows, :cfg.cols]

    yy_g, xx_g = np.mgrid[0:rows, 0:cfg.cols].astype(np.float32)
    sun_x = cfg.cols * 0.634
    sun_y = y_off + target_h * 0.250
    sun_r = cfg.cols * 0.102
    dist_s_full = np.hypot(xx_g - sun_x, (yy_g - sun_y) * cell_aspect)

    def _seg_dist(px: np.ndarray, py: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        vx, vy = x1 - x0, y1 - y0
        t = np.clip(((px - x0) * vx + (py - y0) * vy) / max(1e-6, vx * vx + vy * vy), 0.0, 1.0)
        return np.hypot(px - (x0 + t * vx), py - (y0 + t * vy))

    brand_cy = sun_y - (sun_r * 0.14) / cell_aspect
    brand_scale = sun_r * 0.76
    bx = (xx_g - sun_x) / brand_scale
    by = ((yy_g - brand_cy) * cell_aspect) / brand_scale
    brand_segs = [
        (0.0, -0.95, 0.0, 0.92),
        (-0.56, -0.45, 0.0, -0.95),
        (0.56, -0.45, 0.0, -0.95),
        (-0.56, -0.45, 0.56, 0.16),
        (0.56, -0.45, -0.56, 0.16),
        (-0.56, 0.16, 0.0, 0.64),
        (0.56, 0.16, 0.0, 0.64),
        (0.0, 0.54, -0.46, 0.92),
        (0.0, 0.54, 0.46, 0.92),
    ]
    b_min_d = np.full_like(bx, 999.0)
    for x0, y0, x1, y1 in brand_segs:
        b_min_d = np.minimum(b_min_d, _seg_dist(bx, by, x0, y0, x1, y1))
    brand_core = np.exp(-(b_min_d ** 2) / 0.011) * (fg_mask < 0.5)

    gh_specs = [
        (0.50, 0.64, 0.022, 0.24),
        (0.58, 0.59, 0.025, 0.28),
        (0.67, 0.57, 0.027, 0.30),
        (0.76, 0.60, 0.024, 0.27),
        (0.85, 0.66, 0.021, 0.22),
    ]
    gh_mask = np.zeros((rows, cfg.cols), dtype=np.float32)
    for gx, gy_top, gw, gh_h in gh_specs:
        fx = cfg.cols * gx
        fy0 = y_off + target_h * gy_top
        fy1 = y_off + target_h * (gy_top + gh_h)
        fw = cfg.cols * gw
        in_x = np.exp(-((xx_g - fx) ** 2) / max(0.8, fw * fw * 0.5))
        in_y = np.clip((yy_g - fy0) / 1.8, 0.0, 1.0) * np.clip((fy1 - yy_g) / 2.4, 0.0, 1.0)
        gh_mask = np.maximum(gh_mask, in_x * in_y)
    gh_mask *= (fg_mask < 0.5)

    rng = np.random.default_rng(1997)
    n_embers = 220
    emb_x = rng.uniform(0.0, cfg.cols, size=n_embers).astype(np.float32)
    emb_y0 = rng.uniform(y_off + target_h * 0.55, y_off + target_h * 1.02, size=n_embers).astype(np.float32)
    emb_vy = rng.uniform(7.0, 17.0, size=n_embers).astype(np.float32)
    emb_sway = rng.uniform(0.0, 2 * math.pi, size=n_embers).astype(np.float32)

    vy_p, vx_p = np.mgrid[0:grid_h, 0:grid_w].astype(np.float32)
    vig_r = np.hypot((vx_p - grid_w * 0.50) / (grid_w * 0.58), (vy_p - grid_h * 0.50) / (grid_h * 0.55))
    vig_mask = np.clip((vig_r - 0.34) / 0.85, 0.0, 1.0)[..., None]

    total_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)

    try:
        for f in range(total_frames):
            t_sec = f / cfg.fps
            grid_rgb = base_rgb.copy()
            grid_lum = base_lum.copy()
            eclipse = _smoothstep((t_sec - 3.0) / 4.5)

            breath = 0.5 + 0.5 * math.sin(t_sec * 2.1)
            body_mask = (xx_g <= cfg.cols * 0.41) & (fg_mask > 0.5)
            if eclipse > 0.01:
                rim_boost = 0.08 + 0.12 * eclipse * (0.7 + 0.3 * breath)
                grid_rgb = np.where(
                    body_mask[..., None],
                    np.clip(grid_rgb * (1.0 + rim_boost * 0.3) + np.array([45.0, 4.0, 6.0], dtype=np.float32) * (eclipse * 0.30), 0.0, 255.0),
                    grid_rgb,
                )

            if eclipse > 0.01:
                crimson_world = np.stack([
                    grid_rgb[..., 0] * (1.0 - 0.18 * eclipse),
                    grid_rgb[..., 1] * (1.0 - 0.86 * eclipse),
                    grid_rgb[..., 2] * (1.0 - 0.82 * eclipse),
                ], axis=-1)
                grid_rgb = grid_rgb * (1.0 - 0.90 * eclipse) + crimson_world * (0.90 * eclipse)
                grid_lum = grid_lum * (1.0 - 0.52 * eclipse)
                grid_rgb = grid_rgb * (1.0 - 0.35 * eclipse)

            eye_d = np.hypot(xx_g - cfg.cols * 0.321, (yy_g - (y_off + target_h * 0.166)) * cell_aspect)
            eye_flare = np.exp(-(eye_d ** 2) / 1.4) * (0.35 + 0.65 * eclipse) * (0.75 + 0.25 * math.sin(t_sec * 4.5))
            eye_col = np.array([255.0, 210.0 - 135.0 * eclipse, 160.0 - 105.0 * eclipse], dtype=np.float32)
            grid_lum = np.clip(grid_lum + eye_flare * 215.0, 0.0, 255.0)
            grid_rgb = grid_rgb * (1.0 - np.clip(eye_flare, 0.0, 1.0)[..., None]) + eye_col * np.clip(eye_flare, 0.0, 1.0)[..., None]

            if eclipse > 0.01:
                moon_x = sun_x - sun_r * 2.1 * (1.0 - eclipse)
                moon_y = sun_y - sun_r * 0.25 * (1.0 - eclipse)
                dist_m = np.hypot(xx_g - moon_x, (yy_g - moon_y) * cell_aspect)
                in_sun = (dist_s_full <= sun_r * 1.03).astype(np.float32)
                moon_occ = np.clip((sun_r * 1.00 - dist_m) / 1.35, 0.0, 1.0) * in_sun * (1.0 - fg_mask)

                corona_pulse = 0.86 + 0.14 * math.sin(t_sec * 5.2)
                corona = np.exp(-((dist_s_full - sun_r * 1.05) ** 2) / 4.2) * eclipse * (1.0 - fg_mask)
                corona_w = np.clip(corona * 0.94, 0.0, 1.0)[..., None]

                grid_lum = grid_lum * (1.0 - moon_occ)
                grid_rgb = grid_rgb * (1.0 - moon_occ[..., None])
                grid_lum = np.clip(grid_lum + corona * 245.0 * corona_pulse, 0.0, 255.0)
                grid_rgb = grid_rgb * (1.0 - corona_w) + np.array([255.0, 62.0, 28.0], dtype=np.float32) * corona_w

                if t_sec >= 7.2:
                    br_in = _smoothstep((t_sec - 7.2) / 0.55)
                    br_pulse = 0.88 + 0.12 * math.sin(t_sec * 3.4)
                    br_c = brand_core * br_in * br_pulse
                    grid_lum = np.clip(grid_lum + br_c * 245.0, 0.0, 255.0)
                    grid_rgb = grid_rgb * (1.0 - br_c[..., None]) + np.array([255.0, 68.0, 56.0], dtype=np.float32) * br_c[..., None]

            if t_sec >= 7.8:
                gh_w = gh_mask * _smoothstep((t_sec - 7.8) / 2.2) * (0.78 + 0.22 * math.sin(t_sec * 1.6))
                grid_lum = np.clip(grid_lum + gh_w * 52.0, 0.0, 255.0)
                grid_rgb = np.clip(grid_rgb + np.array([185.0, 22.0, 26.0], dtype=np.float32) * (gh_w[..., None] * 0.45), 0.0, 255.0)

            beh_sway = 0.25 * math.sin(t_sec * 1.9)
            beh_cx = cfg.cols * 0.770 + beh_sway
            beh_cy = y_off + target_h * 0.582
            in_cord = (np.abs(xx_g - beh_cx) <= 0.55) & (yy_g >= y_off + target_h * 0.415) & (yy_g <= beh_cy - 1.5) & (fg_mask < 0.5)
            grid_lum = np.where(in_cord, np.maximum(grid_lum, 185.0), grid_lum)
            grid_rgb = np.where(in_cord[..., None], np.array([235.0, 52.0, 48.0], dtype=np.float32), grid_rgb)

            beh_r = np.hypot((xx_g - beh_cx) / 1.85, ((yy_g - beh_cy) * cell_aspect) / 2.35)
            beh_halo = (beh_r > 1.0) & (beh_r <= 1.55) & (fg_mask < 0.5)
            beh_core = (beh_r <= 1.0) & (fg_mask < 0.5)
            beh_glint = (np.hypot(xx_g - (beh_cx - 0.5), (yy_g - (beh_cy - 0.5)) * cell_aspect) <= 0.85) & beh_core
            beh_pulse = 0.82 + 0.18 * math.sin(t_sec * 4.2)
            beh_aura = np.exp(-(beh_r ** 2) / (3.6 + 2.4 * eclipse)) * (0.30 + 0.55 * eclipse) * beh_pulse * (fg_mask < 0.5)

            grid_lum = np.where(beh_halo, grid_lum * 0.25, grid_lum)
            grid_rgb = np.where(beh_halo[..., None], grid_rgb * 0.25, grid_rgb)
            grid_lum = np.clip(grid_lum + beh_aura * 115.0, 0.0, 255.0)
            grid_rgb = np.clip(grid_rgb + np.array([255.0, 32.0, 38.0], dtype=np.float32) * (beh_aura[..., None] * 0.65), 0.0, 255.0)
            grid_lum = np.where(beh_core, 228.0 * beh_pulse, grid_lum)
            grid_rgb = np.where(beh_core[..., None], np.array([255.0, 34.0, 44.0], dtype=np.float32), grid_rgb)
            grid_lum = np.where(beh_glint, 254.0, grid_lum)
            grid_rgb = np.where(beh_glint[..., None], np.array([255.0, 200.0, 200.0], dtype=np.float32), grid_rgb)

            lake_wave = 1.0 + (0.16 + 0.14 * eclipse) * np.sin(xx_g * 0.28 + t_sec * (2.4 + 1.5 * eclipse)) * np.cos(yy_g * 0.55 - t_sec * 1.8)
            grid_lum = np.where(lake_mask > 0.5, np.clip(grid_lum * lake_wave, 0.0, 255.0), grid_lum)
            if eclipse > 0.01:
                lake_crimson = np.stack([
                    grid_rgb[..., 0] * (1.0 + 0.45 * eclipse),
                    grid_rgb[..., 1] * (1.0 - 0.78 * eclipse),
                    grid_rgb[..., 2] * (1.0 - 0.75 * eclipse),
                ], axis=-1)
                grid_rgb = np.where(lake_mask[..., None] > 0.5, lake_crimson, grid_rgb)

            if t_sec > 4.2:
                emb_prog = t_sec - 4.2
                emb_alpha = _smoothstep(emb_prog / 1.5)
                for i in range(n_embers):
                    ey_i = int(round(emb_y0[i] - emb_vy[i] * emb_prog)) % rows
                    ex_i = int(round(emb_x[i] + 2.4 * math.sin(emb_sway[i] + t_sec * 2.0))) % cfg.cols
                    if 6 <= ey_i < rows - 2:
                        grid_lum[ey_i, ex_i] = max(grid_lum[ey_i, ex_i], 240.0 * emb_alpha)
                        grid_rgb[ey_i, ex_i] = np.array([255.0, 95.0, 38.0], dtype=np.float32)

            boost_lum = np.where(grid_lum > 10.0, np.clip((grid_lum - 6.0) * 1.32, 0.0, 255.0), grid_lum)
            dither_lum = np.clip(boost_lum + (bayer_cell - 0.5) * (255.0 * cfg.dither), 0.0, 255.0)
            norm = np.clip((dither_lum - 10.0) / 245.0, 0.0, 1.0)
            indices = np.where(dither_lum <= 10.0, 0, np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            indices = _apply_edge_chars(indices, boost_lum, edge_base_idx=n_levels)

            masks = mask_atlas[indices].astype(np.float32) / 255.0
            cell_rgb = np.clip(grid_rgb * 1.40, 0.0, 255.0)
            rendered_top = (
                np.clip(cell_rgb[:, :, None, None, :] * masks[:, :, :, :, None], 0.0, 255.0)
                .astype(np.uint8)
                .transpose(0, 2, 1, 3, 4)
                .reshape(grid_h, grid_w, 3)
            )

            if cfg.trail > 0.0:
                cur_f = rendered_top.astype(np.float32)
                trail_buf = cur_f if trail_buf is None else np.maximum(trail_buf * cfg.trail, cur_f)
                rendered_top = np.clip(trail_buf, 0.0, 255.0).astype(np.uint8)
            if cfg.bloom > 0.0:
                rendered_top = _apply_bloom(rendered_top, cfg.bloom)

            zoom = 1.0 + 0.065 * _smoothstep(t_sec / 13.0)
            if zoom > 1.001:
                zw = int(round(grid_w / zoom))
                zh = int(round(grid_h / zoom))
                zx0 = int(round((grid_w - zw) * 0.52))
                zy0 = int(round((grid_h - zh) * 0.42))
                rendered_top = np.asarray(
                    Image.fromarray(rendered_top[zy0 : zy0 + zh, zx0 : zx0 + zw]).resize((grid_w, grid_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )

            if t_sec > cfg.duration - 2.5:
                v_amt = 0.52 * _smoothstep((t_sec - (cfg.duration - 2.5)) / 2.5)
                end_fade = 1.0 - _smoothstep((t_sec - (cfg.duration - 1.8)) / 1.8)
                rendered_top = np.clip(rendered_top.astype(np.float32) * (1.0 - vig_mask * v_amt) * end_fade, 0.0, 255.0).astype(np.uint8)

            frame_rgb[:, :, :] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered_top
            proc.stdin.write(frame_rgb.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}")
    except Exception:
        proc.kill()
        raise

    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render standalone Berserk — The Eclipse ASCII animation.")
    parser.add_argument("--output", type=Path, default=Path("berserk_eclipse.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    out = render_berserk_eclipse(args.output, BerserkConfig(duration=args.duration, fps=args.fps))
    print(f"Created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
