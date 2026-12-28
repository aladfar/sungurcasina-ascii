"""Naruto — Gaara: Lonely Memory (60 FPS Pure ASCII Animation, detailed 70-char + Sobel edges)."""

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
class GaaraConfig:
    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 25.0
    cols: int = 148
    bloom: float = 0.42
    trail: float = 0.12
    dither: float = 0.03
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _find_monospace_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
    ]
    for p in candidates:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _build_glyph_mask_atlas(chars: str, font: ImageFont.ImageFont, cell_w: int, cell_h: int) -> np.ndarray:
    atlas = np.zeros((len(chars), cell_h, cell_w), dtype=np.uint8)
    for idx, ch in enumerate(chars):
        tile = Image.new("L", (cell_w, cell_h), 0)
        draw = ImageDraw.Draw(tile)
        draw.text((0, 0), ch, font=font, fill=255)
        atlas[idx] = np.asarray(tile, dtype=np.uint8)
    return atlas


def _apply_edge_chars(indices: np.ndarray, lum: np.ndarray, edge_base_idx: int, threshold: float = 46.0) -> np.ndarray:
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = (lum[:, 2:] - lum[:, :-2]) * 0.5
    gy[1:-1, :] = (lum[2:, :] - lum[:-2, :]) * 0.5
    mag = np.hypot(gx, gy)
    strong = mag > threshold
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    edge_idx = np.where(
        (angle < 22.5) | (angle >= 157.5),
        edge_base_idx,
        np.where(
            angle < 67.5,
            edge_base_idx + 2,
            np.where(angle < 112.5, edge_base_idx + 1, edge_base_idx + 3),
        ),
    )
    return np.where(strong, edge_idx, indices)


def _apply_bloom(rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return rgb
    pil = Image.fromarray(rgb)
    bright = np.where(rgb > 110, rgb, 0).astype(np.uint8)
    b_pil = Image.fromarray(bright)
    glow1 = np.asarray(b_pil.filter(ImageFilter.GaussianBlur(radius=3)), dtype=np.float32)
    glow2 = np.asarray(b_pil.filter(ImageFilter.GaussianBlur(radius=9)), dtype=np.float32)
    out = np.asarray(pil, dtype=np.float32) + (glow1 * 0.6 + glow2 * 0.4) * strength
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _prepare_hi_res_canvas(img_path: Path, canvas_w: int, canvas_h: int, shadow_lift: float = 0.86) -> Image.Image:
    with Image.open(img_path) as im:
        src = im.convert("RGB")
        sw, sh = src.size
        fit_h = canvas_h
        fit_w = max(1, int(round(fit_h * (sw / sh))))
        if fit_w > canvas_w:
            fit_w = canvas_w
            fit_h = max(1, int(round(fit_w * (sh / sw))))
        resized = src.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float32)
        if shadow_lift != 1.0:
            arr = np.power(np.clip(arr / 255.0, 0.0, 1.0), shadow_lift) * 255.0
        canvas = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))
        canvas.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), ((canvas_w - fit_w) // 2, (canvas_h - fit_h) // 2))
        return canvas


def _build_dual_moon_worlds(
    teddy_ref: Path,
    naruto_ref: Path,
    canvas_w: int,
    canvas_h: int,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    teddy_hi = _prepare_hi_res_canvas(teddy_ref, canvas_w, canvas_h, shadow_lift=0.86)
    naruto_src = _prepare_hi_res_canvas(naruto_ref, canvas_w, canvas_h, shadow_lift=0.88)

    mx, my, mr = 0.666, 0.131, 0.105
    mw = max(32, int(round(canvas_w * mr * 2.0)))
    mh = max(32, int(round(canvas_h * mr * 2.0)))
    mini_naruto = naruto_src.resize((mw, mh), Image.Resampling.LANCZOS)

    naruto_world = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))
    naruto_world.paste(mini_naruto, (max(0, int(round(mx * canvas_w - mw * 0.5))), max(0, int(round(my * canvas_h - mh * 0.5)))))

    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    dist = np.hypot((xx / canvas_w - mx) / mr, (yy / canvas_h - my) / (mr * canvas_w / canvas_h))
    disc = np.clip(1.0 - (dist - 0.80) / 0.25, 0.0, 1.0)
    disc_img = Image.fromarray((disc * 255.0).astype(np.uint8), "L").convert("RGB")

    t_arr = np.asarray(teddy_hi, dtype=np.float32)
    n_arr = np.asarray(naruto_world, dtype=np.float32)
    d_arr = disc[..., None] * 0.30
    n_lum = (0.299 * n_arr[..., 0] + 0.587 * n_arr[..., 1] + 0.114 * n_arr[..., 2])[..., None]
    ghost = n_arr * 0.45 + n_lum * 0.55
    t_arr = t_arr * (1.0 - d_arr) + ghost * d_arr
    return Image.fromarray(np.clip(t_arr, 0, 255).astype(np.uint8)), naruto_world, disc_img


def _sample_zoomed_ascii_grid(
    hi_img: Image.Image,
    cols: int,
    rows: int,
    zoom: float,
    focus_x: float,
    focus_y: float,
    max_zoom: float = 4.8,
) -> tuple[np.ndarray, np.ndarray]:
    hw, hh = hi_img.size
    if zoom <= 1.0001:
        sampled = hi_img.resize((cols, rows), Image.Resampling.LANCZOS)
    else:
        cw, ch = hw / zoom, hh / zoom
        cw_end, ch_end = hw / max_zoom, hh / max_zoom
        x0_end = max(0.0, min(hw - cw_end, hw * focus_x - cw_end * 0.5))
        y0_end = max(0.0, min(hh - ch_end, hh * focus_y - ch_end * 0.5))
        alpha = max(0.0, min(1.0, (1.0 - 1.0 / zoom) / max(1e-5, 1.0 - 1.0 / max_zoom)))
        x0 = max(0.0, min(hw - cw, x0_end * alpha))
        y0 = max(0.0, min(hh - ch, y0_end * alpha))
        sampled = hi_img.transform(
            (cols, rows),
            Image.Transform.AFFINE,
            (cw / cols, 0.0, x0, 0.0, ch / rows, y0),
            resample=Image.Resampling.BICUBIC,
        )
    grid_rgb = np.asarray(sampled, dtype=np.float32)
    grid_lum = 0.299 * grid_rgb[..., 0] + 0.587 * grid_rgb[..., 1] + 0.114 * grid_rgb[..., 2]
    return grid_rgb, grid_lum


def _moon_zoom_trajectory(t_sec: float) -> tuple[float, float, float]:
    moon_x, moon_y = 0.666, 0.131
    if t_sec <= 3.0:
        return 1.0, moon_x, moon_y
    u = min(1.0, (t_sec - 3.0) / 9.8)
    eased = u * u * (3.0 - 2.0 * u)
    return math.exp(math.log(4.8) * eased), moon_x, moon_y


def render(teddy_ref: Path, naruto_ref: Path, output_video: Path, cfg: GaaraConfig) -> Path:
    cell_w = max(4, cfg.width // cfg.cols)
    cell_h = cell_w * 2
    rows = cfg.height // cell_h
    grid_w, grid_h = cfg.cols * cell_w, rows * cell_h
    pad_x, pad_y = (cfg.width - grid_w) // 2, (cfg.height - grid_h) // 2

    font_bold = _find_monospace_font(cell_h)
    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    n_levels = len(DETAILED_CHARS)
    mask_atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    teddy_world, naruto_world, disc_img = _build_dual_moon_worlds(teddy_ref, naruto_ref, grid_w * 4, grid_h * 4)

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
    total_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)

    try:
        for f in range(total_frames):
            t_sec = f / cfg.fps
            zoom, fx, fy = _moon_zoom_trajectory(t_sec)
            grid_rgb, grid_lum = _sample_zoomed_ascii_grid(teddy_world, cfg.cols, rows, zoom, fx, fy, max_zoom=4.8)

            if t_sec < 1.5:
                s = _smoothstep(t_sec / 1.5)
                grid_rgb *= s
                grid_lum *= s

            if zoom > 1.35:
                n_rgb, n_lum = _sample_zoomed_ascii_grid(naruto_world, cfg.cols, rows, zoom, fx, fy, max_zoom=4.8)
                _, d_lum = _sample_zoomed_ascii_grid(disc_img, cfg.cols, rows, zoom, fx, fy, max_zoom=4.8)
                mix = np.clip(d_lum / 255.0, 0.0, 1.0) * _smoothstep((zoom - 1.35) / 3.2)
                grid_rgb = grid_rgb * (1.0 - mix[..., None]) + n_rgb * mix[..., None]
                grid_lum = grid_lum * (1.0 - mix) + n_lum * mix

            if t_sec > cfg.duration - 1.8:
                ef = 1.0 - _smoothstep((t_sec - (cfg.duration - 1.8)) / 1.8)
                grid_rgb *= ef
                grid_lum *= ef

            boost_lum = np.where(grid_lum > 10.0, np.clip((grid_lum - 6.0) * 1.28, 0.0, 255.0), grid_lum)
            dither_lum = np.clip(boost_lum + (bayer_cell - 0.5) * (255.0 * cfg.dither), 0.0, 255.0)
            norm = np.clip((dither_lum - 10.0) / 245.0, 0.0, 1.0)
            indices = np.where(dither_lum <= 10.0, 0, np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            indices = _apply_edge_chars(indices, boost_lum, edge_base_idx=n_levels)

            masks = mask_atlas[indices].astype(np.float32) / 255.0
            cell_rgb = np.clip(grid_rgb * 1.38, 0.0, 255.0)
            tiles = np.clip(cell_rgb[:, :, None, None, :] * masks[:, :, :, :, None], 0.0, 255.0).astype(np.uint8)
            rendered = tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

            if cfg.trail > 0.0:
                cur_f = rendered.astype(np.float32)
                trail_buf = cur_f if trail_buf is None else np.maximum(trail_buf * cfg.trail, cur_f)
                rendered = np.clip(trail_buf, 0.0, 255.0).astype(np.uint8)
            if cfg.bloom > 0.0:
                rendered = _apply_bloom(rendered, cfg.bloom)

            frame_rgb.fill(0)
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered
            proc.stdin.write(frame_rgb.tobytes())
            if (f + 1) % 300 == 0 or f == total_frames - 1:
                print(f"[GAARA] Rendered {f + 1}/{total_frames}", flush=True)

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed.")
    except Exception:
        proc.kill()
        raise
    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Gaara: Lonely Memory 60 FPS ASCII animation.")
    parser.add_argument("--teddy-ref", type=Path, default=Path("gaara_teddy_ref.jpg"))
    parser.add_argument("--naruto-ref", type=Path, default=Path("gaara_naruto_ref.jpg"))
    parser.add_argument("--output", type=Path, default=Path("gaara_lonely_memory.mp4"))
    parser.add_argument("--duration", type=float, default=25.0)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    out = render(args.teddy_ref, args.naruto_ref, args.output, GaaraConfig(duration=args.duration, fps=args.fps))
    print(f"Created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
