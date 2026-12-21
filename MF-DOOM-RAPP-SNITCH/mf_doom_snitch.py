"""Pure 1080x1152 60 FPS ASCII-in-motion renderer: MF DOOM — Rapp Snitch Knishes (4 States of Steel)."""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

DETAILED_CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
EDGE_CHARS = ("|", "-", "/", "\\")


@dataclass(frozen=True)
class SnitchConfig:
    """Configuration for 1080x1152 MF DOOM 60 FPS ASCII loop."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 21.25
    cols: int = 260
    dither: float = 0.06
    trail: float = 0.22
    bloom: float = 0.54
    music_path: Path | None = None
    music_start: float = 20.0
    crf: int = 18
    preset: str = "medium"


def _ease_out_quart(t: float) -> float:
    c = min(1.0, max(0.0, t))
    return 1.0 - (1.0 - c) ** 4


def _find_monospace_font() -> Path | None:
    candidates = [
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _build_glyph_mask_atlas(chars: str, font_path: Path | None, cell_w: int, cell_h: int) -> np.ndarray:
    atlas = np.zeros((len(chars), cell_h, cell_w), dtype=np.uint8)
    font = ImageFont.truetype(str(font_path), max(8, int(round(cell_h * 0.92)))) if font_path else ImageFont.load_default()
    for idx, ch in enumerate(chars):
        if ch == " ":
            continue
        img = Image.new("L", (cell_w, cell_h), 0)
        ImageDraw.Draw(img).text((0, 0), ch, font=font, fill=255)
        atlas[idx] = np.asarray(img, dtype=np.uint8)
    return atlas


def _apply_edge_chars(indices: np.ndarray, grid_lum: np.ndarray, edge_base_idx: int, edge_threshold: float = 36.0) -> np.ndarray:
    p = np.pad(grid_lum, 1, mode="edge")
    gx = (p[0:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[0:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[0:-2, 0:-2] + 2.0 * p[0:-2, 1:-1] + p[0:-2, 2:])
    mag = np.hypot(gx, gy) * 0.25
    edge_mask = (mag > edge_threshold) & (grid_lum > 18.0)
    if not np.any(edge_mask):
        return indices
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    edge_idx = np.where((ang < 22.5) | (ang >= 157.5), 0, np.where(ang < 67.5, 2, np.where(ang < 112.5, 1, 3)))
    return np.where(edge_mask, edge_base_idx + edge_idx, indices)


def _bilinear_warp(field: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    h, w = field.shape
    sx = np.clip(src_x, 0.0, w - 1.001)
    sy = np.clip(src_y, 0.0, h - 1.001)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = sx - x0, sy - y0
    return (
        field[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + field[y0, x1] * fx * (1.0 - fy)
        + field[y1, x0] * (1.0 - fx) * fy
        + field[y1, x1] * fx * fy
    )


def _apply_bloom(canvas: np.ndarray, strength: float) -> np.ndarray:
    u8 = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    pil = Image.fromarray(u8)
    b1 = np.asarray(pil.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32)
    b2 = np.asarray(pil.filter(ImageFilter.GaussianBlur(9)), dtype=np.float32)
    return np.clip(canvas + (b1 * 0.55 + b2 * 0.35) * strength, 0.0, 255.0)


def _prepare_source(source_image: Path, cols: int, rows: int, cell_aspect: float) -> tuple[Image.Image, Image.Image, int, int, int, int]:
    with Image.open(source_image) as img:
        base_rgb = img.convert("RGB")
        sw, sh = base_rgb.size
        hi_rgb = base_rgb.resize((sw * 2, sh * 2), Image.Resampling.LANCZOS)
        hi_edges = hi_rgb.convert("L").filter(ImageFilter.FIND_EDGES)
    tw = cols
    th = max(1, int(round(cols * (sh / sw) * cell_aspect)))
    if th > rows - 4:
        th = rows - 4
        tw = max(1, int(round(th / ((sh / sw) * cell_aspect))))
    return hi_rgb, hi_edges, max(0, (cols - tw) // 2), max(0, (rows - th) // 2 + 1), tw, th


def _sample_viewport(
    hi_rgb: Image.Image, hi_edges: Image.Image, cols: int, rows: int,
    xo: int, yo: int, tw: int, th: int, cx: float, cy: float, zoom: float,
) -> tuple[np.ndarray, np.ndarray]:
    sw, sh = hi_rgb.size
    sx, sy = sw / max(1, tw), sh / max(1, th)
    a, e = sx / max(1.0, zoom), sy / max(1.0, zoom)
    c, f = (cx - cx / max(1.0, zoom) - xo) * sx, (cy - cy / max(1.0, zoom) - yo) * sy
    rgb = np.asarray(hi_rgb.transform((cols, rows), Image.Transform.AFFINE, (a, 0.0, c, 0.0, e, f), resample=Image.Resampling.BICUBIC), dtype=np.float32)
    edg = np.asarray(hi_edges.transform((cols, rows), Image.Transform.AFFINE, (a, 0.0, c, 0.0, e, f), resample=Image.Resampling.BILINEAR), dtype=np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    fg_lum = np.maximum(np.clip(edg * 1.45, 0.0, 255.0) * 0.72, np.clip((gray - 12.0) * 1.15, 0.0, 255.0))
    return fg_lum, rgb


def render_mf_doom_ascii(source_image: Path, output_video: Path, cfg: SnitchConfig = SnitchConfig()) -> Path:
    """Render pure 1080x1152 60 FPS MF DOOM 4-States-of-Steel ASCII video."""
    if not source_image.exists():
        raise FileNotFoundError(f"Source image not found: {source_image}")

    font_path = _find_monospace_font()
    cell_w = max(3, cfg.width // cfg.cols)
    cell_h = max(5, int(round(cell_w * 1.75)))
    cell_aspect = cell_w / cell_h
    rows = cfg.height // cell_h
    grid_w, grid_h = cfg.cols * cell_w, rows * cell_h
    pad_x, pad_y = (cfg.width - grid_w) // 2, (cfg.height - grid_h) // 2

    n_levels = len(DETAILED_CHARS)
    mask_atlas = _build_glyph_mask_atlas(DETAILED_CHARS + "".join(EDGE_CHARS), font_path, cell_w, cell_h)
    hi_rgb, hi_edges, xo, yo, tw, th = _prepare_source(source_image, cfg.cols, rows, cell_aspect)

    total_frames = int(round(cfg.duration * cfg.fps))
    output_video.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{cfg.width}x{cfg.height}", "-r", str(cfg.fps), "-i", "-",
        "-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_video),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    yy, xx = np.mgrid[0:rows, 0:cfg.cols]
    rng = np.random.default_rng(777)
    bayer4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0
    bayer_cell = np.tile(bayer4, (rows // 4 + 1, cfg.cols // 4 + 1))[:rows, :cfg.cols]

    sp_x = rng.uniform(0.0, float(cfg.cols), size=110)
    sp_y = rng.uniform(0.0, float(rows), size=110)
    sp_vy = rng.uniform(14.0, 32.0, size=110)
    col_offset = rng.uniform(0.0, float(rows), size=cfg.cols).astype(np.float32)
    col_speed = rng.uniform(16.0, 34.0, size=cfg.cols).astype(np.float32)
    col_len = rng.uniform(8.0, 18.0, size=cfg.cols).astype(np.float32)

    cx_grid, cy_grid = xo + tw * 0.50, yo + th * 0.48
    eye_l = (cx_grid - tw * 0.13, cy_grid - th * 0.04)
    eye_r = (cx_grid + tw * 0.13, cy_grid - th * 0.04)

    base_ref, _ = _sample_viewport(hi_rgb, hi_edges, cfg.cols, rows, xo, yo, tw, th, cx_grid, cy_grid, 1.0)
    gy_n, gx_n = np.gradient(base_ref / 255.0)
    nz = np.full_like(gx_n, 0.35)
    n_len = np.sqrt(gx_n * gx_n + gy_n * gy_n + nz * nz) + 1e-6
    norm_x, norm_y, norm_z = -gx_n / n_len, -gy_n / n_len, nz / n_len
    trail_buf: np.ndarray | None = None

    try:
        for frame_idx in range(total_frames):
            t_sec = frame_idx / cfg.fps
            beat_phase = (t_sec * 1.9) % 1.0
            kick = max(0.0, 1.0 - beat_phase * 2.8)
            snare = max(0.0, 1.0 - (((t_sec + 0.26) * 1.9) % 1.0) * 3.0)

            zoom = 1.02 + 0.13 * kick + 0.04 * snare
            nod_y = -5.5 * kick
            sway_x = math.sin(t_sec * 3.1) * (4.0 + 4.0 * snare)

            fg_lum, base_rgb = _sample_viewport(
                hi_rgb, hi_edges, cfg.cols, rows, xo, yo, tw, th,
                cx_grid + sway_x * 0.35, cy_grid + nod_y * 0.35, zoom,
            )
            mask_solid = fg_lum > 18.0
            l_ang = t_sec * 1.35
            lx, ly, lz = math.cos(l_ang) * 0.72, math.sin(l_ang) * 0.45 - 0.25, 0.52
            ln = math.sqrt(lx * lx + ly * ly + lz * lz)
            ndotl = np.clip(norm_x * (lx / ln) + norm_y * (ly / ln) + norm_z * (lz / ln), 0.0, 1.0)
            spec_25d = (ndotl ** 4.0) * (95.0 + 85.0 * kick) * mask_solid

            if t_sec < 1.8:
                scan_y = _ease_out_quart(t_sec / 1.8) * float(rows)
                edge_only = np.abs(np.gradient(fg_lum)[0]) + np.abs(np.gradient(fg_lum)[1])
                wire = np.clip(edge_only * 2.1, 0.0, 255.0)
                solid_reveal = np.clip((scan_y - yy) / 6.0, 0.0, 1.0)
                laser = np.exp(-((yy - scan_y) ** 2) / 2.2) * mask_solid
                grid_lum = wire * (1.0 - solid_reveal) + fg_lum * solid_reveal + laser * 180.0
                wire_rgb = np.where(wire[:, :, None] > 30.0, np.array([245.0, 168.0, 66.0]), 0.0)
                grid_rgb = np.clip(wire_rgb * (1.0 - solid_reveal[:, :, None]) + base_rgb * solid_reveal[:, :, None] + laser[:, :, None] * np.array([255.0, 220.0, 140.0]), 0.0, 255.0)
            elif t_sec < 6.5:
                dx_p = (xx - cx_grid) * (0.04 * math.sin(t_sec * 3.1))
                sx, sy = xx.astype(np.float32) + dx_p.astype(np.float32), yy.astype(np.float32) + np.float32(nod_y * 0.65)
                w_lum = _bilinear_warp(fg_lum, sx, sy)
                w_rgb = np.stack([_bilinear_warp(base_rgb[:, :, c], sx, sy) for c in range(3)], axis=-1)
                split_pos = -0.3 + 1.6 * ((t_sec - 1.8) / 4.7)
                diag = (xx / cfg.cols) * 0.75 + (yy / rows) * 0.25
                is_wire = (diag > split_pos) & (diag < split_pos + 0.34)
                split_edge = np.exp(-(((diag - split_pos) * 45.0) ** 2)) * (w_lum > 18.0)
                wire = np.clip((np.abs(np.gradient(w_lum)[0]) + np.abs(np.gradient(w_lum)[1])) * 2.2, 0.0, 255.0)
                solid_lum = np.clip(w_lum * (0.90 + 0.35 * kick) + spec_25d, 0.0, 255.0)
                solid_rgb = np.clip(w_rgb * (1.0 + 0.22 * kick) + spec_25d[:, :, None] * np.array([1.0, 0.85, 0.65]), 0.0, 255.0)
                wire_rgb = np.where(wire[:, :, None] > 28.0, np.array([245.0, 168.0, 66.0]), 0.0)
                grid_lum = np.where(is_wire, wire, solid_lum) + split_edge * 170.0
                grid_rgb = np.clip(np.where(is_wire[:, :, None], wire_rgb, solid_rgb) + split_edge[:, :, None] * np.array([255.0, 230.0, 160.0]), 0.0, 255.0)
            elif t_sec < 11.9:
                dx_p = (xx - cx_grid) * (0.05 * math.sin(t_sec * 3.8))
                sx, sy = xx.astype(np.float32) + dx_p.astype(np.float32), yy.astype(np.float32) + np.float32(nod_y * 0.75)
                w_lum = _bilinear_warp(fg_lum, sx, sy)
                rgb_shift = 2.0 + 6.5 * snare + (5.0 if 7.6 <= t_sec <= 8.2 else 0.0)
                w_rgb = np.stack([
                    _bilinear_warp(base_rgb[:, :, 0], sx + rgb_shift, sy),
                    _bilinear_warp(base_rgb[:, :, 1], sx, sy),
                    _bilinear_warp(base_rgb[:, :, 2], sx - rgb_shift, sy),
                ], axis=-1)
                grid_lum = np.clip(w_lum * (0.92 + 0.38 * kick) + spec_25d, 0.0, 255.0)
                grid_rgb = np.clip(w_rgb * (1.0 + 0.25 * snare) + spec_25d[:, :, None] * np.array([1.0, 0.85, 0.65]), 0.0, 255.0)
            elif t_sec < 19.2:
                dx_p = (xx - cx_grid) * (0.04 * math.sin(t_sec * 3.2))
                sx, sy = xx.astype(np.float32) + dx_p.astype(np.float32), yy.astype(np.float32) + np.float32(nod_y * 0.65)
                w_lum = _bilinear_warp(fg_lum, sx, sy)
                liq = 0.5 + 0.5 * np.sin(norm_x * 9.0 + norm_y * 7.0 - t_sec * 5.2 + w_lum * 0.045)
                glum = w_lum * (0.85 + 0.35 * liq + 0.30 * kick) + spec_25d * 1.25
                grgb = np.stack([
                    np.clip(glum * 1.08 + 25.0 * liq, 0.0, 255.0),
                    np.clip(glum * 0.72 + 18.0 * liq, 0.0, 255.0),
                    np.clip(glum * 0.22 + 12.0 * (liq ** 2), 0.0, 255.0),
                ], axis=-1)
                grid_lum = np.where(w_lum > 18.0, np.clip(glum, 0.0, 255.0), 0.0)
                grid_rgb = np.where((w_lum > 18.0)[:, :, None], grgb, 0.0)
            else:
                scan_y = (1.0 - _ease_out_quart((t_sec - 19.2) / 1.8)) * float(rows)
                wire = np.clip((np.abs(np.gradient(fg_lum)[0]) + np.abs(np.gradient(fg_lum)[1])) * 2.1, 0.0, 255.0)
                solid_keep = np.clip((scan_y - yy) / 6.0, 0.0, 1.0)
                laser = np.exp(-((yy - scan_y) ** 2) / 2.2) * mask_solid
                grid_lum = wire * (1.0 - solid_keep) + fg_lum * solid_keep + laser * 180.0
                wire_rgb = np.where(wire[:, :, None] > 30.0, np.array([245.0, 168.0, 66.0]), 0.0)
                grid_rgb = np.clip(wire_rgb * (1.0 - solid_keep[:, :, None]) + base_rgb * solid_keep[:, :, None] + laser[:, :, None] * np.array([255.0, 220.0, 140.0]), 0.0, 255.0)

            for ex_c, ey_c in (eye_l, eye_r):
                ed2 = (xx - (ex_c - sway_x * 0.35)) ** 2 + ((yy - (ey_c - nod_y * 0.35)) / max(0.4, cell_aspect)) ** 2
                eglow = np.exp(-ed2 / 2.2) * 235.0 * (0.80 + 0.25 * kick)
                em = eglow > 45.0
                grid_lum = np.maximum(grid_lum, eglow)
                grid_rgb[em] = (255.0, 165.0, 55.0)

            bg_mask = grid_lum < 18.0
            head_y = (col_offset + col_speed * t_sec) % float(rows)
            rain_lum = (np.clip(1.0 - ((head_y[None, :] - yy) % float(rows)) / col_len[None, :], 0.0, 1.0) ** 2.0) * 34.0
            grid_lum = np.where(bg_mask, np.maximum(grid_lum, rain_lum), grid_lum)
            grid_rgb = np.where(bg_mask[:, :, None] & (rain_lum[:, :, None] > 8.0), np.array([195.0, 125.0, 48.0]), grid_rgb)

            ring_r = tw * (0.44 + 0.07 * kick + 0.03 * snare)
            ring_dist = np.hypot(xx - (cx_grid - sway_x * 0.25), (yy - (cy_grid - nod_y * 0.25)) / max(0.4, cell_aspect))
            ring_glow = np.exp(-((ring_dist - ring_r) ** 2) / 2.8) * (75.0 + 95.0 * kick)
            rm = bg_mask & (ring_glow > 14.0)
            grid_lum = np.where(rm, np.maximum(grid_lum, ring_glow), grid_lum)
            grid_rgb = np.where(rm[:, :, None], np.array([245.0, 168.0, 66.0]), grid_rgb)

            for s_i in range(len(sp_x)):
                sx, sy = int(sp_x[s_i]) % cfg.cols, int((sp_y[s_i] - sp_vy[s_i] * t_sec) % rows)
                if grid_lum[sy, sx] < 25.0:
                    grid_lum[sy, sx] = 175.0 + 50.0 * snare
                    grid_rgb[sy, sx] = (255.0, 185.0, 85.0)

            trail_buf = grid_lum.copy() if trail_buf is None else np.maximum(grid_lum, trail_buf * cfg.trail)
            lum_dith = np.clip(np.clip(trail_buf / 255.0, 0.0, 1.0) + (bayer_cell - 0.5) * cfg.dither, 0.0, 1.0)
            char_idx = _apply_edge_chars(np.clip((lum_dith * (n_levels - 1)).astype(np.int32), 0, n_levels - 1), trail_buf, n_levels, 36.0)

            colored = np.transpose((mask_atlas[char_idx].astype(np.float32) / 255.0)[:, :, :, :, None] * grid_rgb[:, :, None, None, :], (0, 2, 1, 3, 4))
            canvas = np.zeros((cfg.height, cfg.width, 3), dtype=np.float32)
            canvas[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = colored.reshape(grid_h, grid_w, 3)
            canvas = _apply_bloom(canvas, strength=cfg.bloom + 0.12 * kick)
            proc.stdin.write(np.clip(canvas, 0.0, 255.0).astype(np.uint8).tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg failed ({rc}): {stderr}")

    return output_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080x1152 MF DOOM 60 FPS ASCII loop.")
    parser.add_argument("--input", type=Path, default=Path("mf_doom_mask_source.jpg"))
    parser.add_argument("--output", type=Path, default=Path("mf_doom_snitch.mp4"))
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--duration", type=float, default=21.25)
    args = parser.parse_args()
    out = render_mf_doom_ascii(args.input, args.output, SnitchConfig(fps=args.fps, duration=args.duration))
    print(f"Rendered: {out}")


if __name__ == "__main__":
    main()
