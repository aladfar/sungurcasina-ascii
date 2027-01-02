"""9:16 60 FPS detailed-mode (70-char + Sobel edge) Kanye West: Graduation (I Wonder) ASCII video."""

from __future__ import annotations

import argparse
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_closing, binary_dilation, gaussian_filter

from ascii_animator import (
    DETAILED_CHARS,
    EDGE_CHARS,
    _apply_bloom,
    _apply_edge_chars,
    _bilinear_warp,
    _build_glyph_mask_atlas,
    _draw_syntax_line,
    find_monospace_font,
)

ROOT = Path(__file__).resolve().parent
GRAD_REF = ROOT / "assets" / "kanye_graduation_ref.png"
GRAD_AUDIO = ROOT / "assets" / "kanye_graduation.mp3"


def _build_tileable_fbm(size: int = 256, seed: int = 2007) -> np.ndarray:
    """Pre-compute seamless tileable FBM noise for Murakami sky clouds."""
    rng = np.random.default_rng(seed)
    n1 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=12.0, mode="wrap")
    n2 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=5.0, mode="wrap")
    n3 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)), sigma=2.2, mode="wrap")
    fbm = 0.55 * (n1 / max(1e-6, n1.std())) + 0.30 * (n2 / max(1e-6, n2.std())) + 0.15 * (n3 / max(1e-6, n3.std()))
    fbm = (fbm - fbm.min()) / max(1e-6, fbm.max() - fbm.min())
    return fbm.astype(np.float32)


FBM_TEX = _build_tileable_fbm(256, seed=2007)


@dataclass(frozen=True)
class GraduationConfig:
    """Configuration for 9:16 60 FPS Kanye West Graduation ASCII video."""

    width: int = 1080
    height: int = 1920
    fps: int = 60
    duration: float = 25.0
    cols: int = 216
    top_ratio: float = 0.60
    audio_start: float = 29.5
    trail: float = 0.05
    bloom: float = 0.20
    hud_brand: str = "@sungurcasina"
    code_title: str = "kanye_graduation.py"
    crf: int = 18
    preset: str = "medium"


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _render_safe_code_strip(
    code_lines: list[str],
    width: int,
    line_h: int,
    font: ImageFont.ImageFont,
    accent: tuple[int, int, int],
) -> Image.Image:
    """Pre-render code lines with Reels/Shorts safe-zone margins (76px lineno, 134px code, 74 chars)."""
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


def _prepare_graduation_audio(
    wav_path: Path,
    duration: float = 16.0,
    audio_start: float = 29.5,
    fps: int = 60,
    sr: int = 44100,
) -> np.ndarray:
    """Extract I Wonder (drop at t=4.0s) and return per-frame normalized beat energy."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    fade_env = np.minimum(1.0, t / 0.25) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 2.0))

    if GRAD_AUDIO.exists():
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "quiet",
                "-ss", f"{audio_start:.3f}", "-t", f"{duration:.3f}",
                "-i", str(GRAD_AUDIO),
                "-ac", "2", "-ar", str(sr), "-f", "f32le", "-",
            ],
            capture_output=True,
            check=True,
        )
        raw = np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2)
        raw = np.pad(raw, ((0, max(0, n - raw.shape[0])), (0, 0)))[:n]
        left = raw[:, 0].copy() * 0.96
        right = raw[:, 1].copy() * 0.96
    else:
        left = np.zeros(n, dtype=np.float32)
        right = np.zeros(n, dtype=np.float32)

    left *= fade_env
    right *= fade_env
    stereo = np.clip(np.stack([left, right], axis=1), -0.95, 0.95)
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    n_frames = int(round(duration * fps))
    spf = max(1, sr // fps)
    mono = 0.5 * (left + right)
    rms = np.zeros(n_frames, dtype=np.float32)
    for fi in range(n_frames):
        seg = mono[fi * spf : (fi + 1) * spf]
        if len(seg) > 0:
            rms[fi] = float(np.sqrt(np.mean(seg * seg)))
    peak = max(1e-5, float(np.percentile(rms, 97)))
    return np.clip(rms / peak, 0.0, 1.2).astype(np.float32)


def _graduation_envelope(t_sec: float, duration: float, beat: float) -> tuple[float, float, float, float]:
    """Return (energy [0..1], drop_flash [0..1], color_reveal [0..1], master_fade [0..1])."""
    drop_flash = 0.0
    if 3.95 <= t_sec < 5.15:
        drop_flash = math.sin(((t_sec - 3.95) / 1.20) * math.pi) ** 1.2

    # 0-3.6s hook: sleek violet-silver monochrome contour -> unlocks full color right at the 4.0s drop
    color_reveal = 0.0 if t_sec < 3.55 else _smoothstep((t_sec - 3.55) / 0.55)
    energy = 0.25 + 0.75 * beat
    master_fade = 1.0 if t_sec < 22.6 else 1.0 - _smoothstep((t_sec - 22.6) / max(0.1, duration - 22.6))
    return energy, drop_flash, color_reveal, master_fade


def _build_graduation_layers(src_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate foreground (Bear, Title, Universe City, Caps) from sky, and build a seamless scrolling cloud sky."""
    h, w, _ = src_arr.shape
    r, g, b = src_arr[:, :, 0], src_arr[:, :, 1], src_arr[:, :, 2]
    yy, xx = np.mgrid[0:h, 0:w]
    u = xx / float(w - 1)
    v = yy / float(h - 1)

    # Sky in Graduation is purple/magenta (B > G + 16, R > G + 12) or warm sunset (bottom-left only)
    is_purple_sky = (b > g + 16.0) & (r > g + 12.0) & (r < 220.0) & (g < 140.0)
    is_sunset_sky = (r > 130.0) & (r > g + 26.0) & (g >= b - 12.0) & (v > 0.56) & (u < 0.38)
    sky_raw = is_purple_sky | is_sunset_sky

    # Force key foreground regions: Dropout Bear, rocket rings + Universe City (exclude title, copyright & dark caps)
    is_bear_zone = (u < 0.36) & (v >= 0.05) & (v <= 0.56) & (~sky_raw) & ~((u >= 0.24) & (v <= 0.125))
    is_city_zone = (u >= 0.22) & (v >= 0.44) & (~sky_raw) & ~((u <= 0.31) & (v >= 0.88))

    fg_bin = is_bear_zone | is_city_zone
    fg_bin = binary_closing(fg_bin, iterations=3)
    fg_mask = gaussian_filter(binary_dilation(fg_bin, iterations=1).astype(np.float32), sigma=1.0)
    fg_mask = np.clip(fg_mask, 0.0, 1.0)

    # Normalized-convolution sky inpainting: fills behind Bear/City/Text/Caps using ONLY real sky pixels
    is_caps = (u >= 0.68) & (u <= 0.96) & (v >= 0.24) & (v <= 0.51) & (np.maximum(np.maximum(r, g), b) < 115.0)
    erase_mask = ((u >= 0.24) & (u <= 0.98) & (v >= 0.02) & (v <= 0.125)) | ((u <= 0.31) & (v >= 0.88)) | is_caps
    sky_w = np.where(erase_mask, 0.0, 1.0 - fg_mask).astype(np.float32)
    sky_fill = src_arr.copy()
    hole = (fg_mask > 0.10) | erase_mask
    for sig in (28.0, 14.0, 6.0):
        den = np.maximum(gaussian_filter(sky_w, sigma=sig, mode="nearest"), 1e-5)
        filled = np.stack(
            [gaussian_filter(src_arr[:, :, c] * sky_w, sigma=sig, mode="nearest") / den for c in range(3)],
            axis=2,
        )
        sky_fill[hole] = filled[hole]

    # Extract pure painted cloud wisps from the clean sky patch (no bear/city ghosting) & tile seamlessly
    sky_grad = np.stack([gaussian_filter(sky_fill[:, :, c], sigma=22.0, mode="nearest") for c in range(3)], axis=2)
    patch = sky_fill[55:245, 200:410]
    patch_smooth = np.stack([gaussian_filter(patch[:, :, c], sigma=22.0, mode="nearest") for c in range(3)], axis=2)
    pw = patch - patch_smooth
    ph, pw_w, _ = pw.shape
    wy = np.sin(np.linspace(0.0, math.pi, ph, dtype=np.float32))[:, None]
    wx = np.sin(np.linspace(0.0, math.pi, pw_w, dtype=np.float32))[None, :]
    win = (wy * wx) ** 2
    pw_s = np.roll(np.roll(pw, ph // 2, axis=0), pw_w // 2, axis=1)
    win_s = np.roll(np.roll(win, ph // 2, axis=0), pw_w // 2, axis=1)
    wisp_tile = ((pw * win[:, :, None] + pw_s * win_s[:, :, None]) / np.maximum(win + win_s, 1e-5)[:, :, None]).astype(np.float32)
    return fg_mask.astype(np.float32), sky_grad.astype(np.float32), wisp_tile


def _sky_and_launch_fx(
    un: np.ndarray,
    vn: np.ndarray,
    rows: int,
    cols: int,
    t_sec: float,
    duration: float,
    energy: float,
    drop_flash: float,
) -> np.ndarray:
    """Keep sky clean without stray single-cell $ / b character artifacts."""
    return np.zeros((rows, cols, 3), dtype=np.float32)


def _build_frame_top(
    src_arr: np.ndarray,
    fg_mask_src: np.ndarray,
    sky_grad: np.ndarray,
    wisp_tile: np.ndarray,
    t_sec: float,
    duration: float,
    beat: float,
    cols: int,
    rows: int,
    atlas: np.ndarray,
    n_levels: int,
    trail_buf: np.ndarray | None,
    trail_decay: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite crisp 1:1 Graduation foreground riding through real scrolling Graduation cloud wisps."""
    src_h, src_w, _ = src_arr.shape
    tile_h, tile_w, _ = wisp_tile.shape
    energy, drop_flash, color_reveal, master_fade = _graduation_envelope(t_sec, duration, beat)

    # Frame 100% of the 1:1 cover intact inside the top canvas below the HUD (zero cropping)
    box_w_frac = 0.92 + 0.012 * beat
    box_h_frac = box_w_frac * (1080.0 / 1152.0) * (src_h / float(src_w))
    hover_u = 0.50 + 0.005 * math.sin(t_sec * 1.4)
    hover_v = 0.545 + 0.007 * math.cos(t_sec * 1.7)

    un = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    vn = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]

    u_cov = (un - hover_u) / box_w_frac + 0.5
    v_cov = (vn - hover_v) / box_h_frac + 0.5

    in_cover = (u_cov >= 0.0) & (u_cov <= 1.0) & (v_cov >= 0.0) & (v_cov <= 1.0)
    gx = np.clip(u_cov * (src_w - 1), 0.0, src_w - 1.001)
    gy = np.clip(v_cov * (src_h - 1), 0.0, src_h - 1.001)

    fg_rgb = np.stack([_bilinear_warp(src_arr[:, :, c], gx, gy) for c in range(3)], axis=2)
    fg_alpha = _bilinear_warp(fg_mask_src, gx, gy)

    # Keep the album's exact sky gradient stationary & scroll its real painted cloud wisps diagonally down-right
    base_sky = np.stack([_bilinear_warp(sky_grad[:, :, c], gx, gy) for c in range(3)], axis=2)
    sky_u = (u_cov - t_sec * 0.10) % 1.0
    sky_v = (v_cov - t_sec * 0.14) % 1.0
    sx = np.clip(sky_u * (tile_w - 1), 0.0, tile_w - 1.001)
    sy = np.clip(sky_v * (tile_h - 1), 0.0, tile_h - 1.001)
    wisp_rgb = np.stack([_bilinear_warp(wisp_tile[:, :, c], sx, sy) for c in range(3)], axis=2)
    sky_rgb = np.clip(base_sky + wisp_rgb * (1.85 + 0.45 * energy), 0.0, 255.0)

    # Composite crisp foreground over moving sky inside the 1:1 square
    edge_u = np.clip(np.minimum(u_cov, 1.0 - u_cov) / 0.015, 0.0, 1.0)
    edge_v = np.clip(np.minimum(v_cov, 1.0 - v_cov) / 0.015, 0.0, 1.0)
    cov_mask = np.where(in_cover, edge_u * edge_v, 0.0).astype(np.float32)

    scene_rgb = fg_rgb * fg_alpha[:, :, None] + sky_rgb * (1.0 - fg_alpha[:, :, None])
    # Hook monochrome contour (0-3.6s) -> full vibrant Graduation palette on the 4.0s drop
    if color_reveal < 0.999:
        lum = (0.299 * scene_rgb[:, :, 0] + 0.587 * scene_rgb[:, :, 1] + 0.114 * scene_rgb[:, :, 2])[:, :, None]
        mono_tint = np.concatenate([lum * 0.92, lum * 0.72, lum * 1.12], axis=2)
        scene_rgb = mono_tint * (1.0 - color_reveal) + scene_rgb * color_reveal
    # Subtle mid-video golden re-hook lift (12.0s -> 15.5s) without overdoing it
    re_hook = 0.12 * math.sin(_smoothstep((t_sec - 12.0) / 3.5) * math.pi) * beat if 12.0 <= t_sec <= 15.5 else 0.0
    # Bright, crisp ascii.in.motion-style punch without crushing the purple/sunset sky
    scene_rgb = np.clip(scene_rgb * (1.18 + 0.18 * energy + 0.18 * drop_flash + re_hook), 0.0, 255.0)
    scene_rgb *= cov_mask[:, :, None]

    fx_rgb = _sky_and_launch_fx(un, vn, rows, cols, t_sec, duration, energy, drop_flash)
    comp_rgb = np.clip((scene_rgb + fx_rgb * (1.0 - fg_alpha[:, :, None] * 0.7)) * master_fade, 0.0, 255.0).astype(np.float32)

    grid_lum = (0.299 * comp_rgb[:, :, 0] + 0.587 * comp_rgb[:, :, 1] + 0.114 * comp_rgb[:, :, 2]).astype(np.float32)
    if trail_buf is not None:
        grid_lum = np.maximum(grid_lum, trail_buf * trail_decay * master_fade)
    next_trail = grid_lum.copy()

    indices = np.where(
        grid_lum <= 10.0,
        0,
        np.clip((grid_lum / 255.0 * (n_levels - 1)).astype(np.int32), 1, n_levels - 1),
    )
    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels, edge_threshold=24.0)

    cell_rgb = np.clip(comp_rgb, 0, 255).astype(np.uint8)
    glyph_masks = atlas[indices].astype(np.float32) / 255.0
    tiles = (cell_rgb[:, :, None, None, :] * glyph_masks[:, :, :, :, None]).astype(np.uint8)
    cell_h, cell_w = atlas.shape[1], atlas.shape[2]
    frame = tiles.transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)

    canvas = np.zeros((1152, 1080, 3), dtype=np.uint8)
    hh, ww = min(1152, frame.shape[0]), min(1080, frame.shape[1])
    canvas[:hh, :ww] = frame[:hh, :ww]
    canvas = _apply_bloom(canvas, strength=(0.20 + 0.12 * energy + 0.14 * drop_flash) * master_fade)
    return canvas, next_trail


def _draw_hud_overlay(
    top_rgb: np.ndarray,
    t_sec: float,
    master_fade: float,
    font_bold: Path | None,
    font_reg: Path | None,
) -> np.ndarray:
    """Draw safe-zone HUD (>=84px sides, >=86px top) that fades out at the end."""
    if master_fade <= 0.02:
        return top_rgb
    img = Image.fromarray(top_rgb)
    draw = ImageDraw.Draw(img)
    f_small = ImageFont.truetype(str(font_reg), 22) if font_reg else ImageFont.load_default()
    f_brand = ImageFont.truetype(str(font_bold), 24) if font_bold else ImageFont.load_default()

    hud_left = "PURE PYTHON // WAIT FOR IT" if t_sec < 4.0 else "KANYE WEST // GRADUATION"
    c_title = tuple(int(c * master_fade) for c in (245, 185, 255))
    c_brand = tuple(int(c * master_fade) for c in (255, 210, 105))
    draw.text((84, 86), hud_left, font=f_small, fill=c_title)
    bw = draw.textlength("@sungurcasina", font=f_brand)
    draw.text((1080 - 84 - bw, 86), "@sungurcasina", font=f_brand, fill=c_brand)
    return np.asarray(img, dtype=np.uint8)


def _scene_code_target(t_sec: float, total_lines: int) -> float:
    """Jump bottom code panel to each scene's function."""
    if t_sec < 4.0:
        line = 148.0 + t_sec * 3.0
    elif t_sec < 8.5:
        line = 170.0 + (t_sec - 4.0) * 4.0
    elif t_sec < 12.5:
        line = 225.0 + (t_sec - 8.5) * 4.0
    else:
        line = 270.0 + (t_sec - 12.5) * 3.5
    return min(float(total_lines - 1), line)


def render_graduation_video(cfg: GraduationConfig, out_path: Path, preview_only: bool = False) -> Path:
    """Render standalone 1080x1152 60 FPS Kanye West Graduation ASCII animation."""
    font_bold = find_monospace_font(ROOT, bold=True)
    font_reg = find_monospace_font(ROOT, bold=False)
    with Image.open(GRAD_REF) as im:
        src_arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    fg_mask_src, sky_grad, wisp_tile = _build_graduation_layers(src_arr)

    all_chars = DETAILED_CHARS + "".join(EDGE_CHARS)
    cell_w = max(3, cfg.width // cfg.cols)
    cell_h = 8
    top_h = 1152
    rows = top_h // cell_h
    atlas = _build_glyph_mask_atlas(all_chars, font_bold, cell_w, cell_h)

    if preview_only:
        top_rgb, _ = _build_frame_top(
            src_arr, fg_mask_src, sky_grad, wisp_tile, 6.0, cfg.duration, 0.85, cfg.cols, rows, atlas, len(DETAILED_CHARS), None, cfg.trail
        )
        top_rgb = _draw_hud_overlay(top_rgb, 6.0, 1.0, font_bold, font_reg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(top_rgb).save(out_path)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{cfg.width}x{top_h}", "-pix_fmt", "rgb24", "-r", str(cfg.fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
        "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    n_frames = int(round(cfg.duration * cfg.fps))
    trail_buf: np.ndarray | None = None
    for f_idx in range(n_frames):
        t_sec = f_idx / cfg.fps
        beat = 0.55 + 0.45 * math.sin(t_sec * 4.2) if t_sec >= 4.0 else 0.15
        _, _, _, master_fade = _graduation_envelope(t_sec, cfg.duration, beat)
        top_rgb, trail_buf = _build_frame_top(
            src_arr, fg_mask_src, sky_grad, wisp_tile, t_sec, cfg.duration, beat, cfg.cols, rows, atlas, len(DETAILED_CHARS), trail_buf, cfg.trail
        )
        top_rgb = _draw_hud_overlay(top_rgb, t_sec, master_fade, font_bold, font_reg)
        proc.stdin.write(top_rgb.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render standalone 1080x1152 60 FPS Kanye West Graduation ASCII animation.")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "kanye_graduation.mp4")
    parser.add_argument("--duration", type=float, default=25.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    cfg = GraduationConfig(duration=args.duration, fps=args.fps)
    out = render_graduation_video(cfg, args.out, preview_only=args.preview)
    print(f"Created: {out}")


if __name__ == "__main__":
    main()
