"""Standalone Blade Runner 2049 — 'You Look Lonely' ASCII-in-motion renderer (detailed 70-char + Sobel edges)."""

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
class BladeRunnerConfig:
    """Configuration for standalone 1080x1152 Blade Runner 2049 ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 135
    bloom: float = 0.18
    dither: float = 0.0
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


def _apply_crisp_edges(indices: np.ndarray, lum: np.ndarray, edge_base_idx: int, threshold: float = 68.0) -> np.ndarray:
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


def _apply_bloom(img_arr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return img_arr
    im = Image.fromarray(img_arr)
    g1 = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32)
    g2 = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=6.5)), dtype=np.float32)
    out = img_arr.astype(np.float32) + g1 * (0.48 * strength) + g2 * (0.34 * strength)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _prepare_blade_runner_source(
    ref_path: Path,
    cols: int,
    rows: int,
    cell_aspect: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    with Image.open(ref_path) as im:
        src = im.convert("RGB")
        sw, sh = src.size
        cropped = src.crop((int(sw * 0.02), 0, int(sw * 0.90), sh))
        cw, ch = cropped.size
        target_h = max(1, int(round(cols * (ch / cw) / cell_aspect)))
        arr = np.asarray(cropped.resize((cols, target_h), Image.Resampling.LANCZOS), dtype=np.float32)

    grid_rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    y_off = max(0, (rows - target_h) // 2 + 2)
    y_end = min(rows, y_off + target_h)
    grid_rgb[y_off:y_end] = arr[: y_end - y_off]
    raw_lum = 0.299 * grid_rgb[..., 0] + 0.587 * grid_rgb[..., 1] + 0.114 * grid_rgb[..., 2]

    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    y_rel = (yy - y_off) / max(1, target_h)
    x_rel = xx / max(1, cols)

    k_glow = np.exp(-(((x_rel - 0.88) / 0.11) ** 2 + ((y_rel - 0.68) / 0.20) ** 2))
    k_dark = (x_rel >= 0.84) & (x_rel <= 0.93) & (y_rel >= 0.55) & (y_rel <= 0.88) & (raw_lum < 34.0)
    k_dil = np.zeros_like(k_dark)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        k_dil |= np.roll(np.roll(k_dark, dy, axis=0), dx, axis=1)
    k_rim = k_dil & (~k_dark)

    grid_lum = np.where(raw_lum > 10.0, np.clip((raw_lum - 36.0) * 1.55, 14.0, 255.0), 0.0)
    grid_lum = np.where(k_dark, 0.0, np.clip(grid_lum + k_glow * 130.0 * (raw_lum >= 26.0), 0.0, 255.0))
    grid_lum = np.where(k_rim, np.maximum(grid_lum, 185.0), grid_lum)
    grid_rgb = np.where(k_rim[..., None], np.array([185.0, 235.0, 255.0], dtype=np.float32), grid_rgb)

    joi_x = 1.0 - np.clip((x_rel - 0.48) / 0.18, 0.0, 1.0)
    joi_y = ((y_rel >= 0.0) & (y_rel <= 1.0)).astype(np.float32)
    joi_mask = np.clip(joi_x * joi_y, 0.0, 1.0)
    return grid_rgb, grid_lum, joi_mask, int(y_off), int(target_h)


def render_blade_runner(output_video: Path, ref_path: Path, cfg: BladeRunnerConfig) -> Path:
    """Render standalone 1080x1152 Blade Runner 2049 ASCII animation."""
    font_bold = _find_monospace_font()
    cell_w = max(4, cfg.width // cfg.cols)
    cell_h = cell_w * 2
    rows = cfg.height // cell_h
    grid_w, grid_h = cfg.cols * cell_w, rows * cell_h
    pad_x, pad_y = (cfg.width - grid_w) // 2, (cfg.height - grid_h) // 2

    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    n_levels = len(DETAILED_CHARS)
    mask_atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    base_rgb, base_lum, joi_mask, y_off, target_h = _prepare_blade_runner_source(
        ref_path, cfg.cols, rows, cell_h / float(cell_w)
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

    rng = np.random.default_rng(2049)
    n_rain = 220
    rain_x0 = rng.uniform(0, cfg.cols, size=n_rain).astype(np.float32)
    rain_y0 = rng.uniform(0, rows, size=n_rain).astype(np.float32)
    rain_spd = rng.uniform(28.0, 46.0, size=n_rain).astype(np.float32)
    rain_len = rng.integers(2, 4, size=n_rain)

    yy_g, _ = np.mgrid[0:rows, 0:cfg.cols].astype(np.float32)
    vy_p, vx_p = np.mgrid[0:grid_h, 0:grid_w].astype(np.float32)
    vig_r = np.hypot((vx_p - grid_w * 0.72) / (grid_w * 0.58), (vy_p - grid_h * 0.62) / (grid_h * 0.55))
    vig_mask = np.clip((vig_r - 0.32) / 0.85, 0.0, 1.0)[..., None]

    total_frames = int(round(cfg.duration * cfg.fps))
    frame_rgb = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)
    rain_col_pink = np.array([235.0, 155.0, 235.0], dtype=np.float32)
    rain_col_cyan = np.array([150.0, 225.0, 250.0], dtype=np.float32)

    try:
        for f in range(total_frames):
            t_sec = f / cfg.fps
            grid_rgb = base_rgb.copy()
            grid_lum = base_lum.copy()

            scan_wave = 1.0 + 0.12 * np.sin(yy_g * 0.42 - t_sec * 3.8)
            grid_lum = np.where(joi_mask > 0.25, np.clip(grid_lum * scan_wave, 0.0, 255.0), grid_lum)
            if 5.5 <= t_sec <= 6.0 and math.sin(f * 3.1) > 0.45:
                grid_rgb = np.where((joi_mask > 0.3)[..., None], np.roll(grid_rgb, 1, axis=1), grid_rgb)

            for i in range(n_rain):
                ry_head = (rain_y0[i] + rain_spd[i] * t_sec) % rows
                rx_head = (rain_x0[i] - rain_spd[i] * 0.14 * t_sec) % cfg.cols
                for k in range(int(rain_len[i])):
                    ry_i = int(ry_head - k) % rows
                    rx_i = int(rx_head + k * 0.15) % cfg.cols
                    if y_off <= ry_i < y_off + target_h:
                        r_lum = 145.0 * (1.0 - k * 0.28)
                        if r_lum > grid_lum[ry_i, rx_i]:
                            grid_lum[ry_i, rx_i] = r_lum
                            grid_rgb[ry_i, rx_i] = rain_col_pink if rx_i < cfg.cols * 0.52 else rain_col_cyan

            norm = np.clip((grid_lum - 10.0) / 245.0, 0.0, 1.0)
            indices = np.where(grid_lum <= 10.0, 0, np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            indices = _apply_crisp_edges(indices, grid_lum, edge_base_idx=n_levels, threshold=68.0)

            masks = mask_atlas[indices].astype(np.float32) / 255.0
            cell_rgb = np.clip(grid_rgb * 1.32, 0.0, 255.0)
            rendered_top = (
                np.clip(cell_rgb[:, :, None, None, :] * masks[:, :, :, :, None], 0.0, 255.0)
                .astype(np.uint8)
                .transpose(0, 2, 1, 3, 4)
                .reshape(grid_h, grid_w, 3)
            )

            if cfg.bloom > 0.0:
                rendered_top = _apply_bloom(rendered_top, cfg.bloom)

            if t_sec > cfg.duration - 2.5:
                v_amt = 0.52 * _smoothstep((t_sec - (cfg.duration - 2.5)) / 2.5)
                end_fade = 1.0 - _smoothstep((t_sec - (cfg.duration - 1.8)) / 1.8)
                rendered_top = np.clip(rendered_top.astype(np.float32) * (1.0 - vig_mask * v_amt) * end_fade, 0.0, 255.0).astype(np.uint8)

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
    parser = argparse.ArgumentParser(description="Render Blade Runner 2049 ASCII animation.")
    parser.add_argument("--output", type=Path, default=Path("blade_runner.mp4"))
    parser.add_argument("--ref", type=Path, default=Path(__file__).resolve().parent / "blade_runner_ref.jpg")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    out = render_blade_runner(args.output, args.ref, BladeRunnerConfig(duration=args.duration, fps=args.fps))
    print(f"Created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
