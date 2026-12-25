"""Standalone Tokyo Ghoul — Kaneki 1000-7 ASCII-in-motion renderer (detailed 70-char + Sobel edges)."""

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
class KanekiConfig:
    """Configuration for standalone 1080x1152 Tokyo Ghoul — Kaneki 1000-7 ASCII animation."""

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


def _load_portrait_grid(img_path: Path, cols: int, rows: int, cell_aspect: float) -> tuple[np.ndarray, np.ndarray, int, int]:
    with Image.open(img_path) as im:
        src = im.convert("RGB")
        sw, sh = src.size
        target_h = max(1, int(round(cols * (sh / sw) / cell_aspect)))
        arr = np.asarray(src.resize((cols, target_h), Image.Resampling.LANCZOS), dtype=np.float32)

    grid_rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    if target_h > rows:
        src_y0 = max(0, (target_h - rows) // 2)
        grid_rgb[:] = arr[src_y0 : src_y0 + rows]
        y_off = -src_y0
    else:
        y_off = max(0, (rows - target_h) // 2)
        y_end = min(rows, y_off + target_h)
        grid_rgb[y_off:y_end] = arr[: y_end - y_off]
    grid_lum = 0.299 * grid_rgb[..., 0] + 0.587 * grid_rgb[..., 1] + 0.114 * grid_rgb[..., 2]
    return grid_rgb, grid_lum, int(y_off), int(target_h)


def render_kaneki_1000_7(output_video: Path, cfg: KanekiConfig) -> Path:
    """Render standalone 1080x1152 Tokyo Ghoul — Kaneki 1000-7 ASCII animation."""
    here = Path(__file__).resolve().parent
    smile_path = here / "kaneki_smile_face.jpg"
    human_path = here / "kaneki_human.jpg"
    for p in (smile_path, human_path):
        if not p.exists():
            raise FileNotFoundError(f"Portrait image not found: {p}")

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

    base_rgb, base_lum, y_off, target_h = _load_portrait_grid(smile_path, cfg.cols, rows, cell_aspect)
    hum_rgb, hum_lum, _, _ = _load_portrait_grid(human_path, cfg.cols, rows, cell_aspect)

    yy_g, xx_g = np.mgrid[0:rows, 0:cfg.cols].astype(np.float32)
    y_rel = (yy_g - y_off) / max(1, target_h)
    x_rel = xx_g / max(1, cfg.cols)

    smoke_side = np.clip((np.abs(x_rel - 0.50) - 0.25) / 0.14, 0.0, 1.0) * np.clip((y_rel - 0.16) / 0.12, 0.0, 1.0)
    right_cheek_smoke = (
        np.clip((x_rel - 0.71) / 0.08, 0.0, 1.0)
        * np.clip((y_rel - 0.24) / 0.08, 0.0, 1.0)
        * np.clip((0.64 - y_rel) / 0.10, 0.0, 1.0)
    )
    smoke_lum = np.clip((215.0 - base_lum) / 55.0, 0.0, 1.0)
    smoke_clean = np.maximum(smoke_side, right_cheek_smoke) * smoke_lum
    base_rgb = base_rgb * (1.0 - 0.96 * smoke_clean[..., None])
    base_lum = base_lum * (1.0 - 0.96 * smoke_clean)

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

    eye_x = cfg.cols * 0.654
    eye_y = y_off + target_h * 0.391
    eye_d = np.hypot(xx_g - eye_x, (yy_g - eye_y) * cell_aspect)
    eye_ang = np.arctan2((yy_g - eye_y) * cell_aspect, xx_g - eye_x)
    org_rng = np.random.default_rng(777)
    cell_jitter = org_rng.uniform(-7.0, 7.0, size=(rows, cfg.cols)).astype(np.float32)
    org_warp = (
        8.5 * np.sin(eye_ang * 3.0 + eye_d * 0.06)
        + 6.0 * np.cos(eye_ang * 5.0 - eye_d * 0.05)
        + 5.5 * np.sin(xx_g * 0.14 - yy_g * 0.19)
        + cell_jitter
    )
    org_d = np.maximum(0.0, eye_d + org_warp)

    top_hair_w = np.clip((0.30 - y_rel) / 0.14, 0.0, 1.0)
    side_hair_w = np.clip((np.abs(x_rel - 0.50) - 0.24) / 0.14, 0.0, 1.0) * np.clip((0.54 - y_rel) / 0.14, 0.0, 1.0)
    hum_wind_w = np.maximum(top_hair_w, side_hair_w)
    hair_wind_w = hum_wind_w * (base_lum > 110.0).astype(np.float32)

    torso_half_w = np.where(y_rel < 0.68, 0.25, 0.25 + 0.14 * np.clip((y_rel - 0.68) / 0.32, 0.0, 1.0))
    fg_face_hair = (np.abs(x_rel - 0.50) < torso_half_w) | (base_lum > 110.0)
    kag_bg_ok = (~fg_face_hair).astype(np.float32)
    kag_tentacles = np.zeros((rows, cfg.cols), dtype=np.float32)
    tentacle_curves = [
        (0.34, 0.82, 0.18, 0.07, 0.36, 0.036),
        (0.36, 0.90, 0.15, 0.04, 0.60, 0.030),
        (0.66, 0.82, 0.82, 0.93, 0.36, 0.036),
        (0.64, 0.90, 0.85, 0.96, 0.60, 0.030),
    ]
    for sx, sy, bx, ex, ey, tw in tentacle_curves:
        for step_i in range(28):
            u = step_i / 27.0
            cx = ((1 - u) ** 2 * sx + 2 * (1 - u) * u * bx + u ** 2 * ex) * cfg.cols
            cy = y_off + ((1 - u) ** 2 * sy + 2 * (1 - u) * u * ((sy + ey) * 0.48) + u ** 2 * ey) * target_h
            rad = max(0.9, tw * cfg.cols * (1.0 - 0.65 * u))
            d = np.hypot(xx_g - cx, (yy_g - cy) * cell_aspect)
            kag_tentacles = np.maximum(kag_tentacles, np.exp(-(d ** 2) / (rad * rad)))
    kag_tentacles *= kag_bg_ok

    vy_p, vx_p = np.mgrid[0:grid_h, 0:grid_w].astype(np.float32)
    vig_r = np.hypot((vx_p - grid_w * 0.50) / (grid_w * 0.58), (vy_p - grid_h * 0.50) / (grid_h * 0.55))
    vig_mask = np.clip((vig_r - 0.34) / 0.85, 0.0, 1.0)[..., None]

    total_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)

    try:
        for f in range(total_frames):
            t_sec = f / cfg.fps

            def _sample_sway(src_rgb: np.ndarray, w_map: np.ndarray, amp: float, spd: float) -> tuple[np.ndarray, np.ndarray]:
                dx = w_map * amp * np.sin(t_sec * spd - yy_g * 0.22 + xx_g * 0.08)
                dy = w_map * (amp * 0.42) * np.cos(t_sec * (spd * 0.82) + xx_g * 0.15)
                sx = np.clip(xx_g - dx, 0.0, cfg.cols - 1.001)
                sy = np.clip(yy_g - dy, 0.0, rows - 1.001)
                x0, y0 = sx.astype(np.int32), sy.astype(np.int32)
                fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
                rgb = (
                    src_rgb[y0, x0] * (1.0 - fx) * (1.0 - fy)
                    + src_rgb[y0, x0 + 1] * fx * (1.0 - fy)
                    + src_rgb[y0 + 1, x0] * (1.0 - fx) * fy
                    + src_rgb[y0 + 1, x0 + 1] * fx * fy
                )
                lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
                return rgb, lum

            if t_sec < 3.6:
                grid_rgb, grid_lum = _sample_sway(hum_rgb, hum_wind_w, 0.55, 3.1)
                kakugan_on = 0.0
            elif t_sec < 7.65:
                h_rgb, h_lum = _sample_sway(hum_rgb, hum_wind_w, 0.55, 3.1)
                g_rgb, g_lum = _sample_sway(base_rgb, hair_wind_w, 0.65, 3.6)
                dim_w = _smoothstep((t_sec - 3.6) / 1.45)
                h_rgb = h_rgb * (1.0 - 0.90 * dim_w)
                h_lum = h_lum * (1.0 - 0.90 * dim_w)

                rev_p = _smoothstep((t_sec - 5.05) / 2.55)
                rev_r = -10.0 + rev_p * (cfg.cols * 1.45)
                if rev_p > 0.0:
                    t_vals = np.clip((rev_r - org_d) / 28.0, 0.0, 1.0)
                    reveal_w = t_vals * t_vals * (3.0 - 2.0 * t_vals)
                else:
                    reveal_w = np.zeros_like(org_d)
                grid_rgb = h_rgb * (1.0 - reveal_w[..., None]) + g_rgb * reveal_w[..., None]
                grid_lum = h_lum * (1.0 - reveal_w) + g_lum * reveal_w
                kakugan_on = _smoothstep((t_sec - 4.15) / 1.05)
            else:
                wind_amp = 0.65 + 0.75 * _smoothstep((t_sec - 8.5) / 2.0)
                grid_rgb, grid_lum = _sample_sway(base_rgb, hair_wind_w, wind_amp, 3.6)
                kakugan_on = 1.0

            drop = _smoothstep((t_sec - 9.0) / 1.2)
            if drop > 0.01:
                dark_w = np.clip((145.0 - grid_lum) / 115.0, 0.0, 1.0)
                grid_lum = grid_lum * (1.0 - 0.68 * drop * dark_w)
                grid_rgb = grid_rgb * (1.0 - 0.55 * drop * dark_w[..., None])

            if t_sec >= 7.5:
                kag_in = _smoothstep((t_sec - 7.5) / 1.8)
                kag_wave = 0.72 + 0.28 * np.sin(yy_g * 0.24 - t_sec * 4.0 + xx_g * 0.10)
                kag_w = kag_tentacles * kag_in * kag_wave
                grid_lum = np.clip(grid_lum + kag_w * 155.0, 0.0, 255.0)
                grid_rgb = np.clip(grid_rgb + np.array([245.0, 24.0, 34.0], dtype=np.float32) * (kag_w[..., None] * 0.90), 0.0, 255.0)

            eye_pulse = 0.82 + 0.18 * math.sin(t_sec * 5.8)
            eye_glow = np.exp(-(eye_d ** 2) / (12.0 + 4.0 * drop)) * kakugan_on * eye_pulse
            eye_core = np.exp(-(eye_d ** 2) / 2.6) * kakugan_on
            grid_lum = np.clip(grid_lum + eye_glow * 140.0 + eye_core * 215.0, 0.0, 255.0)
            grid_rgb = np.clip(
                grid_rgb * (1.0 - np.clip(eye_glow + eye_core, 0.0, 1.0)[..., None] * 0.75)
                + np.array([255.0, 24.0, 36.0], dtype=np.float32) * (eye_glow[..., None] * 0.85 + eye_core[..., None] * 0.95),
                0.0,
                255.0,
            )

            boost_lum = np.where(grid_lum > 10.0, np.clip((grid_lum - 6.0) * 1.26, 0.0, 255.0), grid_lum)
            dither_lum = np.clip(boost_lum + (bayer_cell - 0.5) * (255.0 * cfg.dither), 0.0, 255.0)
            norm = np.clip((dither_lum - 10.0) / 245.0, 0.0, 1.0)
            indices = np.where(dither_lum <= 10.0, 0, np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            indices = _apply_edge_chars(indices, boost_lum, edge_base_idx=n_levels)

            masks = mask_atlas[indices].astype(np.float32) / 255.0
            cell_rgb = np.clip(grid_rgb * 1.30, 0.0, 255.0)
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

            zoom = 1.0 + 0.065 * _smoothstep(t_sec / 13.5)
            if zoom > 1.001:
                zw = int(round(grid_w / zoom))
                zh = int(round(grid_h / zoom))
                zx0 = int(round((grid_w - zw) * 0.55))
                zy0 = int(round((grid_h - zh) * 0.38))
                rendered_top = np.asarray(
                    Image.fromarray(rendered_top[zy0 : zy0 + zh, zx0 : zx0 + zw]).resize((grid_w, grid_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )

            if t_sec > cfg.duration - 2.2:
                v_amt = 0.50 * _smoothstep((t_sec - (cfg.duration - 2.2)) / 2.2)
                end_fade = 1.0 - _smoothstep((t_sec - (cfg.duration - 1.5)) / 1.5)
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
    parser = argparse.ArgumentParser(description="Render standalone Tokyo Ghoul — Kaneki 1000-7 ASCII animation.")
    parser.add_argument("--output", type=Path, default=Path("kaneki_1000_7.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    out = render_kaneki_1000_7(args.output, KanekiConfig(duration=args.duration, fps=args.fps))
    print(f"Created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
