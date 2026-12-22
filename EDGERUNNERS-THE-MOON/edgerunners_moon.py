"""Standalone Cyberpunk: Edgerunners — The Moon ASCII-in-motion renderer (detailed 70-char + Sobel edges)."""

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
class MoonConfig:
    """Configuration for standalone 1080x1152 Edgerunners Moon ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 148
    bloom: float = 0.44
    trail: float = 0.36
    dither: float = 0.03
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _find_monospace_font() -> Path | None:
    candidates = [
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
    ]
    for p in candidates:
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


def _apply_edge_chars(indices: np.ndarray, lum: np.ndarray, edge_base_idx: int) -> np.ndarray:
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    gy[1:-1, :] = lum[2:, :] - lum[:-2, :]
    mag = np.hypot(gx, gy)
    strong = mag > 52.0
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    edge_idx = np.where(
        (ang < 22.5) | (ang >= 157.5),
        edge_base_idx,
        np.where(ang < 67.5, edge_base_idx + 2, np.where(ang < 112.5, edge_base_idx + 1, edge_base_idx + 3)),
    )
    return np.where(strong, edge_idx, indices)


def _apply_bloom(img_arr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return img_arr
    im = Image.fromarray(img_arr)
    g1 = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32)
    g2 = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=6.5)), dtype=np.float32)
    out = img_arr.astype(np.float32) + g1 * (0.48 * strength) + g2 * (0.34 * strength)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _prepare_moon_source(
    ref_path: Path,
    cols: int,
    rows: int,
    cell_aspect: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    with Image.open(ref_path) as im:
        src = im.convert("RGB")
        sw, sh = src.size
        cropped = src.crop((int(sw * 0.11), 0, int(sw * 0.89), sh))
        cw, ch = cropped.size
        target_h = max(1, int(round(cols * (ch / cw) / cell_aspect)))
        arr = np.asarray(cropped.resize((cols, target_h), Image.Resampling.LANCZOS), dtype=np.float32)

    grid_rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    y_off = max(0, (rows - target_h) // 2 + 3)
    y_end = min(rows, y_off + target_h)
    grid_rgb[y_off:y_end] = arr[: y_end - y_off]
    grid_lum = 0.299 * grid_rgb[..., 0] + 0.587 * grid_rgb[..., 1] + 0.114 * grid_rgb[..., 2]

    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    y_rel = (yy - y_off) / max(1, target_h)
    x_rel = xx / max(1, cols)

    is_head = (x_rel >= 0.325) & (x_rel <= 0.415) & (y_rel >= 0.490) & (y_rel <= 0.585) & (grid_lum > 10.0)
    is_torso = (x_rel >= 0.265) & (x_rel <= 0.468) & (y_rel >= 0.585) & (y_rel <= 0.795) & (grid_lum > 12.0)
    is_base = (x_rel >= 0.255) & (x_rel <= 0.475) & (y_rel >= 0.795) & (y_rel <= 0.855)
    david_mask = (is_head | is_torso | is_base).astype(np.float32)

    lucy_head_mask = (
        (((x_rel - 0.585) / 0.036) ** 2 + ((y_rel - 0.562) / 0.044) ** 2 <= 1.0) & (grid_lum > 30.0)
    ).astype(np.float32)
    lucy_fg_mask = (
        (lucy_head_mask > 0.5)
        | ((x_rel >= 0.520) & (x_rel <= 0.650) & (y_rel >= 0.585) & (y_rel <= 0.855) & (grid_lum > 12.0))
    ).astype(np.float32)

    earth_tex_rgb = grid_rgb.copy()
    earth_tex_lum = grid_lum.copy()
    c_dl = max(0, int(round(0.255 * cols)))
    c_mid = int(round(0.495 * cols))
    c_lr = min(cols - 1, int(round(0.655 * cols)))
    for r in range(rows):
        yr = (r - y_off) / max(1, target_h)
        if 0.48 <= yr <= 0.71:
            for c in range(c_dl, c_mid + 1):
                if david_mask[r, c] > 0.5:
                    t = (c - c_dl) / max(1, c_mid - c_dl)
                    earth_tex_rgb[r, c] = grid_rgb[r, c_dl] * (1.0 - t) + grid_rgb[r, c_mid] * t
                    earth_tex_lum[r, c] = grid_lum[r, c_dl] * (1.0 - t) + grid_lum[r, c_mid] * t
            for c in range(c_mid, c_lr + 1):
                if lucy_fg_mask[r, c] > 0.5:
                    t = (c - c_mid) / max(1, c_lr - c_mid)
                    earth_tex_rgb[r, c] = grid_rgb[r, c_mid] * (1.0 - t) + grid_rgb[r, c_lr] * t
                    earth_tex_lum[r, c] = grid_lum[r, c_mid] * (1.0 - t) + grid_lum[r, c_lr] * t
            if 0.56 <= yr <= 0.71:
                for c in range(0, c_mid):
                    rc = cols - 1 - c
                    if rc >= c_lr and grid_lum[r, rc] < 16.0:
                        earth_tex_rgb[r, c] = 0.0
                        earth_tex_lum[r, c] = 0.0
        elif 0.71 < yr < 0.790:
            d_row = david_mask[r] > 0.5
            earth_tex_rgb[r, d_row] = 0.0
            earth_tex_lum[r, d_row] = 0.0

    moon_floor_mask = (y_rel >= 0.790) & (y_rel <= 1.02)
    floor_rgb = grid_rgb.copy()
    floor_lum = grid_lum.copy()
    x_fl, x_fr = max(0, int(round(0.245 * cols))), min(cols - 1, int(round(0.485 * cols)))
    for r in range(rows):
        if (r - y_off) / max(1, target_h) >= 0.785:
            for c in range(x_fl, x_fr + 1):
                t = (c - x_fl) / max(1, x_fr - x_fl)
                floor_rgb[r, c] = grid_rgb[r, x_fl] * (1.0 - t) + grid_rgb[r, x_fr] * t
                floor_lum[r, c] = grid_lum[r, x_fl] * (1.0 - t) + grid_lum[r, x_fr] * t

    return (
        grid_rgb, grid_lum, david_mask, lucy_head_mask, lucy_fg_mask,
        earth_tex_rgb, earth_tex_lum, floor_rgb, floor_lum,
        moon_floor_mask.astype(np.float32), int(y_off), int(target_h),
    )


def render_edgerunners_moon(output_video: Path, ref_path: Path, cfg: MoonConfig) -> Path:
    """Render standalone 1080x1152 Cyberpunk: Edgerunners Moon ASCII animation."""
    font_bold = _find_monospace_font()
    cell_w = max(4, cfg.width // cfg.cols)
    cell_h = cell_w * 2
    rows = cfg.height // cell_h
    grid_w, grid_h = cfg.cols * cell_w, rows * cell_h
    pad_x, pad_y = (cfg.width - grid_w) // 2, (cfg.height - grid_h) // 2

    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    n_levels = len(DETAILED_CHARS)
    mask_atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    (
        base_rgb, base_lum, david_mask, lucy_head_mask, lucy_fg_mask,
        earth_tex_rgb, earth_tex_lum, floor_rgb, floor_lum,
        moon_floor_mask, y_off_e, target_h_e,
    ) = _prepare_moon_source(ref_path, cfg.cols, rows, cell_h / float(cell_w))

    lucy_head_coords = np.where(lucy_head_mask > 0.5)
    lucy_body_only = (lucy_fg_mask > 0.5) & (lucy_head_mask < 0.5)
    yy_d, _ = np.mgrid[0:rows, 0:cfg.cols].astype(np.float32)
    david_head_only = (david_mask > 0.5) & (((yy_d - y_off_e) / max(1, target_h_e)) <= 0.585)

    earth_chords: list[tuple[int, int, int]] = []
    for r in range(rows):
        yr = (r - y_off_e) / max(1, target_h_e)
        if 0.04 <= yr <= 0.70:
            lit = np.where(earth_tex_lum[r] > 12.0)[0]
            if len(lit) >= 14:
                earth_chords.append((r, int(lit[0]), int(lit[-1])))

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

    rng = np.random.default_rng(2077)
    star_y = rng.integers(3, int(rows * 0.35), size=90)
    star_x = rng.integers(4, cfg.cols - 4, size=90)
    star_phase = rng.uniform(0, 2 * math.pi, size=90)

    dy_idx, dx_idx = np.where(david_mask > 0.5)
    n_dp = len(dy_idx)
    p_vy = rng.uniform(4.5, 11.5, size=n_dp).astype(np.float32)
    p_vx = rng.normal(0.0, 1.4, size=n_dp).astype(np.float32)
    p_delay = rng.uniform(0.0, 1.8, size=n_dp).astype(np.float32)

    yy_g, xx_g = np.mgrid[0:rows, 0:cfg.cols].astype(np.float32)
    solar_flare = np.exp(-(((xx_g - cfg.cols * 0.54) / 14.0) ** 2 + ((yy_g - rows * 0.42) / 7.5) ** 2)) * 28.0
    vy_p, vx_p = np.mgrid[0:grid_h, 0:grid_w].astype(np.float32)
    vig_r = np.hypot((vx_p - grid_w * 0.54) / (grid_w * 0.55), (vy_p - grid_h * 0.55) / (grid_h * 0.55))
    vig_mask = np.clip((vig_r - 0.35) / 0.85, 0.0, 1.0)[..., None]

    total_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)

    try:
        for f in range(total_frames):
            t_sec = f / cfg.fps
            d_vis = 1.0 if t_sec < 3.5 else 1.0 - _smoothstep((t_sec - 3.5) / 3.4)
            d_vis_head = 1.0 if t_sec < 3.5 else 1.0 - _smoothstep((t_sec - 4.7) / 3.5)
            p_prog = 0.0 if t_sec < 3.5 else t_sec - 3.5

            grid_lum = earth_tex_lum.copy()
            grid_rgb = earth_tex_rgb.copy()
            shift_f = t_sec * 3.4
            for r, c0, c1 in earth_chords:
                span = c1 - c0 + 1
                idx_f = c0 + np.mod(np.arange(span, dtype=np.float32) - shift_f, span)
                i0 = np.floor(idx_f).astype(np.int32)
                i1 = c0 + ((i0 - c0 + 1) % span)
                frac = (idx_f - i0).astype(np.float32)
                row_l = earth_tex_lum[r, i0] * (1.0 - frac) + earth_tex_lum[r, i1] * frac
                row_c = earth_tex_rgb[r, i0] * (1.0 - frac[:, None]) + earth_tex_rgb[r, i1] * frac[:, None]
                if span > 8:
                    be = np.ones(span, dtype=np.float32)
                    be[:2] = (0.0, 0.5)
                    be[-2:] = (0.5, 0.0)
                    grid_lum[r, c0 : c1 + 1] = earth_tex_lum[r, c0 : c1 + 1] * (1.0 - be) + row_l * be
                    grid_rgb[r, c0 : c1 + 1] = earth_tex_rgb[r, c0 : c1 + 1] * (1.0 - be[:, None]) + row_c * be[:, None]

            mf_m = moon_floor_mask > 0.5
            grid_lum[mf_m] = floor_lum[mf_m]
            grid_rgb[mf_m] = floor_rgb[mf_m]

            if d_vis_head > 0.01:
                dm = np.where(david_head_only, david_mask * d_vis_head, david_mask * d_vis)
                grid_lum = grid_lum * (1.0 - dm) + base_lum * dm
                grid_rgb = grid_rgb * (1.0 - dm[..., None]) + base_rgb * dm[..., None]

            grid_lum[lucy_body_only] = base_lum[lucy_body_only]
            grid_rgb[lucy_body_only] = base_rgb[lucy_body_only]

            tw = 0.55 + 0.45 * np.sin(star_phase + t_sec * 3.2)
            bg_ok = grid_lum[star_y, star_x] < 16.0
            grid_lum[star_y[bg_ok], star_x[bg_ok]] = 115.0 * tw[bg_ok]
            grid_rgb[star_y[bg_ok], star_x[bg_ok]] = np.array([205.0, 232.0, 255.0], dtype=np.float32)

            grid_lum = np.clip(grid_lum + solar_flare * (0.5 + 0.5 * math.sin(t_sec * 1.4)) * (grid_lum > 20.0), 0.0, 255.0)

            if 3.2 <= t_sec <= 3.7 and math.sin(f * 3.1) > 0.2:
                grid_rgb = np.where(david_mask[..., None] > 0.5, np.roll(grid_rgb, 2, axis=1), grid_rgb)

            turn = 0.0 if t_sec < 3.5 else _smoothstep((t_sec - 3.5) / 1.4)
            if len(lucy_head_coords[0]) > 0:
                ly, lx = lucy_head_coords
                nx = np.clip(lx - int(round(2.0 * turn)), 0, cfg.cols - 1)
                grid_lum[ly, nx] = np.maximum(grid_lum[ly, nx], base_lum[ly, lx])
                l_col = base_rgb[ly, lx].copy()
                if turn > 0.02:
                    is_left = (lx - lx.min()) <= 2
                    l_col[is_left] = l_col[is_left] * (1.0 - 0.65 * turn) + np.array([255.0, 220.0, 105.0], dtype=np.float32) * (0.65 * turn)
                grid_rgb[ly, nx] = l_col

            if p_prog > 0.0 and n_dp > 0:
                dt_arr = np.maximum(0.0, p_prog - p_delay)
                active = dt_arr > 0.0
                if np.any(active):
                    py = np.rint(dy_idx[active] - p_vy[active] * dt_arr[active]).astype(np.int32)
                    px = np.rint(dx_idx[active] + p_vx[active] * dt_arr[active]).astype(np.int32)
                    ok = (px >= 0) & (px < cfg.cols) & (py >= 0) & (py < rows)
                    fade = np.clip(1.0 - dt_arr[active][ok] / 4.2, 0.0, 1.0)
                    grid_lum[py[ok], px[ok]] = np.maximum(grid_lum[py[ok], px[ok]], 245.0 * fade)
                    grid_rgb[py[ok], px[ok]] = np.array([255.0, 224.0, 95.0], dtype=np.float32)

            boost_lum = np.where(grid_lum > 10.0, np.clip((grid_lum - 6.0) * 1.32, 0.0, 255.0), grid_lum)
            dither_lum = np.clip(boost_lum + (bayer_cell - 0.5) * (255.0 * cfg.dither), 0.0, 255.0)
            norm = np.clip((dither_lum - 10.0) / 245.0, 0.0, 1.0)
            indices = np.where(dither_lum <= 10.0, 0, np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1))
            indices = _apply_edge_chars(indices, boost_lum, edge_base_idx=n_levels)

            masks = mask_atlas[indices].astype(np.float32) / 255.0
            cell_rgb = np.clip(grid_rgb * 1.42, 0.0, 255.0)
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

            if t_sec > 3.5:
                zoom = 1.0 + 0.07 * _smoothstep((t_sec - 3.5) / max(0.1, cfg.duration - 3.5))
                cw, ch = grid_w / zoom, grid_h / zoom
                x0_z = max(0.0, min(grid_w - cw, grid_w * 0.53 - cw * 0.5))
                y0_z = max(0.0, min(grid_h - ch, grid_h * 0.56 - ch * 0.5))
                rendered_top = np.asarray(
                    Image.fromarray(rendered_top).crop((x0_z, y0_z, x0_z + cw, y0_z + ch)).resize((grid_w, grid_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )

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
    parser = argparse.ArgumentParser(description="Render Cyberpunk: Edgerunners Moon ASCII animation.")
    parser.add_argument("--output", type=Path, default=Path("edgerunners_moon.mp4"))
    parser.add_argument("--ref", type=Path, default=Path(__file__).resolve().parent / "edgerunners_moon_ref.jpg")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    out = render_edgerunners_moon(args.output, args.ref, MoonConfig(duration=args.duration, fps=args.fps))
    print(f"Created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
