"""Standalone 1080x1152 60 FPS detailed-mode 3D ASCII renderer for The Witcher IV Lynx Medallion."""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ascii_3d_raster import rot_x, rot_y, rot_z
from ascii_animator import (
    DETAILED_CHARS,
    EDGE_CHARS,
    _apply_bloom,
    _apply_edge_chars,
    _build_glyph_mask_atlas,
    find_monospace_font,
)
from glb_loader import load_glb_point_clouds

ROOT = Path(__file__).resolve().parent

BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


@dataclass(frozen=True)
class MedallionConfig:
    """Configuration for standalone 1080x1152 Witcher 4 Lynx Medallion ASCII animation."""

    width: int = 1080
    height: int = 1152
    fps: int = 60
    duration: float = 15.0
    cols: int = 280
    dither: float = 0.05
    trail: float = 0.26
    bloom: float = 0.62
    edge_threshold: float = 28.0
    crf: int = 18
    preset: str = "medium"


@dataclass
class LynxMedallionAssets:
    """Loaded upright 3D point cloud for the School of the Lynx Medallion."""

    points: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    eye_mask: np.ndarray


def load_lynx_medallion(glb_path: Path) -> LynxMedallionAssets:
    """Load and orient the sculpted front face of the Witcher 4 Lynx Medallion."""
    med_meshes = load_glb_point_clouds(
        glb_path,
        samples_per_mesh={"Plane_Old Metal_0": 75000, "Plane.002_Material.002_0": 0},
        default_samples=0,
        seed=99,
    )
    med_raw = [m for m in med_meshes if "Old Metal" in m.name and len(m.points) > 0]
    m_pts = np.concatenate([m.points for m in med_raw], axis=0)
    m_nrms = np.concatenate([m.normals for m in med_raw], axis=0)
    m_cols = np.concatenate([m.colors for m in med_raw], axis=0)

    # Stand upright facing +Z: (x, y, z) -> (x, z, y), then flip 180 deg around Z
    m_pts = m_pts - m_pts.mean(axis=0, keepdims=True)
    m_pts = np.stack([m_pts[:, 0], m_pts[:, 2], m_pts[:, 1]], axis=1)
    m_nrms = np.stack([m_nrms[:, 0], m_nrms[:, 2], m_nrms[:, 1]], axis=1)
    m_nrms /= np.maximum(1e-8, np.linalg.norm(m_nrms, axis=1, keepdims=True))
    m_pts *= 0.88 / max(1e-4, float(m_pts[:, 1].max() - m_pts[:, 1].min()))
    m_pts = rot_z(m_pts, math.pi)
    m_nrms = rot_z(m_nrms, math.pi)

    # Bold slanted crimson-red Lynx eye slits snapped onto the front surface
    n_eye = 1800
    rng_e = np.random.default_rng(123)
    side = np.where(np.arange(n_eye) % 2 == 0, -1.0, 1.0)
    u_e = rng_e.uniform(0.0, 1.0, size=n_eye)
    ex = side * (0.045 + 0.112 * u_e)
    slit_half_h = 0.026 * np.sin(u_e * math.pi) + 0.005
    ey = 0.076 + 0.48 * np.abs(ex) + rng_e.uniform(-1.0, 1.0, size=n_eye) * slit_half_h
    med_tree = cKDTree(m_pts[:, :2])
    _, near_idx = med_tree.query(np.stack([ex, ey], axis=1), k=8)
    ez = np.max(m_pts[near_idx, 2], axis=1) + 0.020
    eye_pts = np.stack([ex, ey, ez], axis=1)
    eye_nrms = np.tile([0.0, 0.0, 1.0], (n_eye, 1))
    eye_cols = np.tile([255.0, 32.0, 32.0], (n_eye, 1)).astype(np.float32)

    m_pts = np.concatenate([m_pts, eye_pts], axis=0)
    m_nrms = np.concatenate([m_nrms, eye_nrms], axis=0)
    m_cols = np.concatenate([m_cols, eye_cols], axis=0)
    eye_mask = np.concatenate([np.zeros(len(m_pts) - n_eye, dtype=bool), np.ones(n_eye, dtype=bool)])

    return LynxMedallionAssets(points=m_pts, normals=m_nrms, colors=m_cols, eye_mask=eye_mask)


def _project_frame(
    assets: LynxMedallionAssets,
    t: float,
    cfg: MedallionConfig,
    atlas: np.ndarray,
    bayer_tile: np.ndarray,
    trail_buf: np.ndarray | None,
    cell_w: int,
    cell_h: int,
    cols_n: int,
    rows_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one 1080x1152 detailed-mode 3D ASCII frame."""
    u = t / max(1e-4, cfg.duration)
    yaw = 2.0 * math.pi * u
    pitch = 0.06 * math.sin(2.0 * math.pi * u)
    m_pts = rot_y(rot_x(assets.points, pitch), yaw)
    m_nrms = rot_y(rot_x(assets.normals, pitch), yaw)

    eye_pulse = 0.85 + 0.15 * math.sin(t * 4.5)
    m_cols = assets.colors * 1.35
    m_emit = np.zeros_like(m_cols)
    front_vis = max(0.0, math.cos(yaw))
    m_emit[assets.eye_mask] = np.array([255.0, 28.0, 28.0], dtype=np.float32) * (2.6 * eye_pulse * (0.25 + 0.75 * front_vis))

    # Drifting Witcher embers
    n_part = 850
    idx = np.arange(n_part, dtype=np.float64)
    fx_pts = np.stack(
        [
            (((idx * 0.6180339887) + t * 0.08) % 1.0) * 2.8 - 1.4,
            1.3 - (((idx * 0.381966 + t * (0.10 + (idx % 7) * 0.012)) % 1.0) * 2.6),
            ((idx * 0.754877) % 1.0) * 2.0 - 0.8,
        ],
        axis=1,
    )
    fx_cols = np.tile(np.array([210.0, 165.0, 120.0], dtype=np.float32), (n_part, 1))
    fx_lum = (0.22 + 0.32 * np.abs(np.sin(idx * 1.7 + t * 2.4))).astype(np.float32)

    z_dist = 1.46 - 0.08 * math.sin(u * math.pi)
    eye = np.array([0.0, 0.04, z_dist], dtype=np.float64)
    target = np.array([0.0, 0.04, 0.0], dtype=np.float64)
    fov = 2.32

    sw, sh = cols_n * 2, rows_n * 2
    fwd = target - eye
    fwd /= np.maximum(1e-8, np.linalg.norm(fwd))
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= np.maximum(1e-8, np.linalg.norm(right))
    up = np.cross(right, fwd)

    sweep = math.sin(t * 0.9 - 0.6) * 0.75
    light_dir = np.array([sweep, 0.62, 0.68], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    rim_dir = np.array([-sweep * 0.6, 0.40, -0.75], dtype=np.float64)
    rim_dir /= np.linalg.norm(rim_dir)

    diff = np.clip(m_nrms @ light_dir, 0.0, 1.0)
    view_dir = eye[None, :] - m_pts
    view_dir /= np.maximum(1e-8, np.linalg.norm(view_dir, axis=1, keepdims=True))
    front_fill = np.clip(np.sum(m_nrms * view_dir, axis=1), 0.0, 1.0)
    rim = np.power(np.clip(1.0 - front_fill, 0.0, 1.0), 2.2) * np.clip(m_nrms @ rim_dir + 0.55, 0.20, 1.0)

    shade = np.clip(0.10 + 1.22 * np.power(diff, 1.2) + 0.75 * rim, 0.0, 1.50)
    solid_rgb = (m_cols * np.array([1.08, 1.00, 0.90], dtype=np.float32)[None, :]) * shade[:, None] + m_emit
    solid_rgb += np.array([255.0, 120.0, 50.0], dtype=np.float32)[None, :] * (rim[:, None] * 0.45)
    solid_rgb = np.clip(solid_rgb, 0.0, 255.0)
    solid_lum = np.clip(0.2126 * solid_rgb[:, 0] + 0.7152 * solid_rgb[:, 1] + 0.0722 * solid_rgb[:, 2], 0.0, 255.0)

    all_pts = np.concatenate([m_pts, fx_pts], axis=0)
    all_rgb = np.concatenate([solid_rgb, fx_cols * fx_lum[:, None]], axis=0)
    all_lum = np.concatenate([solid_lum, fx_lum * 255.0], axis=0)
    is_solid = np.concatenate([np.ones(len(m_pts), dtype=bool), np.zeros(len(fx_pts), dtype=bool)])

    rel = all_pts - eye[None, :]
    z, x, y = rel @ fwd, rel @ right, rel @ up
    zz = np.maximum(0.08, z)
    aspect = (cols_n / max(1, rows_n)) * 0.54
    ix = ((0.5 + (x / zz) * fov * 0.5) * sw).astype(np.int32)
    iy = ((0.5 - (y / zz) * fov * 0.5 * aspect) * sh).astype(np.int32)
    ok = (z > 0.12) & (ix >= 0) & (ix < sw) & (iy >= 0) & (iy < sh)
    ix, iy, z = ix[ok], iy[ok], z[ok]
    all_rgb, all_lum, is_solid = all_rgb[ok], all_lum[ok], is_solid[ok]

    order = np.argsort(-z)
    ix, iy = ix[order], iy[order]
    all_rgb, all_lum, is_solid = all_rgb[order], all_lum[order], is_solid[order]

    hi_rgb = np.zeros((sh, sw, 3), dtype=np.float32)
    hi_lum = np.zeros((sh, sw), dtype=np.float32)
    for mask in (~is_solid, is_solid):
        if np.any(mask):
            hi_rgb[iy[mask], ix[mask]] = all_rgb[mask]
            hi_lum[iy[mask], ix[mask]] = all_lum[mask]

    grid_rgb = hi_rgb.reshape(rows_n, 2, cols_n, 2, 3).mean(axis=(1, 3))
    if trail_buf is None:
        trail_buf = np.zeros_like(grid_rgb)
    trail_buf = np.maximum(grid_rgb, trail_buf * cfg.trail)
    grid_rgb = trail_buf
    grid_lum = np.clip(0.2126 * grid_rgb[:, :, 0] + 0.7152 * grid_rgb[:, :, 1] + 0.0722 * grid_rgb[:, :, 2], 0.0, 255.0)

    dithered = np.clip(grid_lum + bayer_tile * (cfg.dither * 255.0), 0.0, 255.0)
    n_det = len(DETAILED_CHARS)
    indices = np.clip((dithered / 255.0 * (n_det - 1)).astype(np.int32), 0, n_det - 1)
    indices = np.where(grid_lum < 6.0, 0, indices)
    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_det, edge_threshold=cfg.edge_threshold)

    masks = atlas[indices].astype(np.float32) / 255.0
    tinted = masks[:, :, :, :, None] * grid_rgb[:, :, None, None, :]
    ascii_canvas = tinted.transpose(0, 2, 1, 3, 4).reshape(rows_n * cell_h, cols_n * cell_w, 3)
    ascii_u8 = _apply_bloom(np.clip(ascii_canvas, 0.0, 255.0).astype(np.uint8), cfg.bloom)

    out_img = Image.new("RGB", (cfg.width, cfg.height), (0, 0, 0))
    ch = min(cfg.height, ascii_u8.shape[0])
    cw = min(cfg.width, ascii_u8.shape[1])
    out_img.paste(Image.fromarray(ascii_u8[:ch, :cw]), ((cfg.width - cw) // 2, (cfg.height - ch) // 2))
    return np.asarray(out_img, dtype=np.uint8), trail_buf


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Witcher 4 Lynx Medallion 3D ASCII renderer.")
    parser.add_argument("--glb", type=Path, default=ROOT / "assets" / "lynx_witcher_medallion.glb")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "lynx_medallion_ascii.mp4")
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()

    cfg = MedallionConfig(duration=args.duration, fps=args.fps)
    assets = load_lynx_medallion(args.glb)

    cell_w = max(4, cfg.width // cfg.cols)
    cell_h = max(6, int(round(cell_w * 1.85)))
    cols_n = cfg.width // cell_w
    rows_n = cfg.height // cell_h
    font_path = find_monospace_font(ROOT, bold=True)
    atlas = _build_glyph_mask_atlas(DETAILED_CHARS + "".join(EDGE_CHARS), font_path, cell_w, cell_h)
    bayer_tile = np.tile(BAYER_4X4, (rows_n // 4 + 1, cols_n // 4 + 1))[:rows_n, :cols_n]

    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        frame, _ = _project_frame(assets, 0.0, cfg, atlas, bayer_tile, None, cell_w, cell_h, cols_n, rows_n)
        Image.fromarray(frame).save(args.preview)
        print(f"[preview] saved {args.preview}")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(cfg.duration * cfg.fps))
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{cfg.width}x{cfg.height}", "-pix_fmt", "rgb24",
        "-r", str(cfg.fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", str(cfg.crf), "-preset", cfg.preset, str(args.out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    trail_buf = None
    try:
        for fi in range(total_frames):
            frame, trail_buf = _project_frame(
                assets, fi / cfg.fps, cfg, atlas, bayer_tile, trail_buf, cell_w, cell_h, cols_n, rows_n,
            )
            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
