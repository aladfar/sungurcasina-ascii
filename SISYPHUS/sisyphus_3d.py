"""9:16 3D procedural ASCII Sisyphus using Blender-baked Mixamo motion-capture point clouds."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from ascii_3d_raster import (
    AT,
    Ascii3DConfig,
    RasterFrame,
    make_camera,
    raster_3d,
    render_3d_ascii_video,
    rot_x,
    rot_y,
    rot_z,
)

# Palette tags: massive rock, bronze/warm flesh highlights, mountain slope, stone dust
(
    ROCK_DARK,
    ROCK_MID,
    ROCK_LIT,
    SKIN_SHADOW,
    SKIN_MID,
    SKIN_LIT,
    SLOPE_DARK,
    SLOPE_LIT,
    DUST_COL,
) = range(9)

SISYPHUS_3D_COLORS: list[tuple[int, int, int]] = [
    (48, 40, 32),     # ROCK_DARK (deep 3D shadow)
    (132, 114, 90),   # ROCK_MID
    (242, 222, 186),  # ROCK_LIT (bright LED-like highlight)
    (96, 62, 38),     # SKIN_SHADOW (deep bronze shadow)
    (222, 170, 112),  # SKIN_MID
    (255, 246, 214),  # SKIN_LIT (bright muscle highlight)
    (52, 60, 52),     # SLOPE_DARK
    (102, 114, 96),   # SLOPE_LIT
    (255, 234, 172),  # DUST_COL (bright glowing embers)
]

SLOPE_ANGLE = math.radians(22.0)
BOULDER_R = 0.86
LIGHT_DIR = np.array([-0.55, 0.62, 0.56], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

_RNG = np.random.default_rng(42)


def _make_boulder_cloud(n_pts: int = 16000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a massive craggy 3D boulder point cloud."""
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx

    nx = np.sin(phi) * np.cos(theta)
    ny = np.cos(phi)
    nz = np.sin(phi) * np.sin(theta)

    crag = (
        0.065 * np.sin(3.0 * theta + 2.0 * phi)
        + 0.04 * np.cos(5.0 * phi - 4.0 * theta)
        + 0.022 * np.sin(10.0 * nx + 8.0 * ny + 9.0 * nz)
    )
    r = BOULDER_R * (1.0 + crag)
    pts = np.stack([r * nx, r * ny, r * nz], axis=1)
    nrm = np.stack([nx, ny, nz], axis=1)
    tex = 0.5 + 0.5 * np.sin(8.0 * theta + 6.0 * phi + crag * 22.0)
    return pts, nrm, tex


def _load_baked_human(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load Blender-baked Mixamo point clouds and convert Z-up (-Y forward) to Y-up (+X push)."""
    data = np.load(npz_path)
    raw_p = data["points"].astype(np.float32)   # (F, N, 3) Blender Z-up, pushing -Y
    raw_n = data["normals"].astype(np.float32)  # (F, N, 3)
    part_ids = data["part_ids"].astype(np.int32) if "part_ids" in data else np.ones(raw_p.shape[1], dtype=np.int32)
    src_fps = int(data["fps"])

    # Axis remap: world_x = -blender_y, world_y = blender_z, world_z = -blender_x
    pts = np.stack([-raw_p[:, :, 1], raw_p[:, :, 2], -raw_p[:, :, 0]], axis=2)
    nrm = np.stack([-raw_n[:, :, 1], raw_n[:, :, 2], -raw_n[:, :, 0]], axis=2)

    # Auto-normalize character height to ~1.42 world units and align feet to y=0, hands near x=0
    p0 = pts[0]
    height = float(p0[:, 1].max() - p0[:, 1].min())
    scale = 1.42 / max(1e-4, height)
    pts *= scale
    pts[:, :, 1] -= float(pts[0, :, 1].min())
    pts[:, :, 0] -= float(np.percentile(pts[0, :, 0], 99.5))
    return pts, nrm, part_ids, src_fps


ROOT = Path(__file__).resolve().parent
BAKED_NPZ = ROOT / "assets" / "sisyphus_push_frames.npz"
HUMAN_P, HUMAN_N, HUMAN_PARTS, HUMAN_FPS = _load_baked_human(BAKED_NPZ)
BOULDER_P, BOULDER_N, BOULDER_TEX = _make_boulder_cloud()

_SX, _SZ = np.meshgrid(np.linspace(-3.6, 3.6, 170), np.linspace(-1.0, 1.0, 40))
SLOPE_X = _SX.ravel()
SLOPE_Z = _SZ.ravel()
_WX, _WY = np.meshgrid(np.linspace(-3.6, 3.6, 145), np.linspace(-1.4, -0.04, 46))
WALL_X = _WX.ravel()
WALL_Y = _WY.ravel()

N_DUST = 240
DUST_PHASE = _RNG.uniform(0.0, 1.0, size=N_DUST)
DUST_Z = _RNG.uniform(-0.45, 0.45, size=N_DUST)
DUST_SPEED = _RNG.uniform(0.5, 1.2, size=N_DUST)
DUST_ARC = _RNG.uniform(0.04, 0.24, size=N_DUST)


def _sample_human_frame(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate smoothly across the baked 3D motion-capture sequence."""
    n_f = len(HUMAN_P)
    # Seamless ping-pong or cyclic wrap; Mixamo 'In Place' loops cleanly end-to-start
    f_pos = (t * HUMAN_FPS) % (n_f - 1)
    i0 = int(math.floor(f_pos))
    i1 = (i0 + 1) % n_f
    frac = f_pos - i0
    pts = HUMAN_P[i0] * (1.0 - frac) + HUMAN_P[i1] * frac
    nrm = HUMAN_N[i0] * (1.0 - frac) + HUMAN_N[i1] * frac
    return pts, nrm


def build_frame(
    t: float,
    cols: int,
    rows: int,
    aspect: float,
    duration: float = 6.0,
) -> tuple[RasterFrame, tuple[str, str]]:
    """Build one 3D Sisyphus frame using real 3D human motion-capture + 3D boulder & slope."""
    t_norm = (t % duration) / max(1e-6, duration)

    # 1) Real 3D human pushing (+X) with deep chiaroscuro shading & rim light
    fig_p, fig_n = _sample_human_frame(t)
    fig_lit = np.clip(fig_n @ LIGHT_DIR, 0.0, 1.0)
    fig_rim = (1.0 - np.abs(fig_n[:, 2])) ** 2
    fig_sh = np.clip(0.14 + 0.88 * (fig_lit ** 1.1) + 0.30 * fig_rim, 0.14, 1.28)
    fig_tg = np.where(fig_sh > 0.68, SKIN_LIT, np.where(fig_sh > 0.38, SKIN_MID, SKIN_SHADOW)).astype(np.int32)

    # Track hands' forward extent so the boulder stays locked to the palms
    hand_reach = float(np.percentile(fig_p[:, 0], 99.5))

    # 2) Massive 3D boulder rolling clockwise (-Z) with strong spherical falloff + rim highlight
    spin_angle = -2.0 * math.pi * (duration / 4.5) * t_norm
    b_center = np.array([hand_reach + BOULDER_R - 0.06, BOULDER_R - 0.02, 0.0])
    b_p = rot_z(BOULDER_P, spin_angle) + b_center
    b_n = rot_z(BOULDER_N, spin_angle)
    b_lit = np.clip(b_n @ LIGHT_DIR, 0.0, 1.0)
    b_rim = (1.0 - np.abs(b_n[:, 2])) ** 2.2
    b_shade = np.clip(0.10 + 0.86 * (b_lit ** 1.25) + 0.16 * BOULDER_TEX + 0.24 * b_rim, 0.10, 1.28)
    b_tags = np.where(b_shade > 0.62, ROCK_LIT, np.where(b_shade > 0.30, ROCK_MID, ROCK_DARK)).astype(np.int32)

    # 3) Rocky mountain slope moving downhill (-X) beneath Sisyphus & boulder
    scroll_u = SLOPE_X + (t_norm * 3.6) % 3.6
    bump = 0.05 * np.sin(scroll_u * 4.2 + SLOPE_Z * 2.8) + 0.025 * np.cos(scroll_u * 9.5 - SLOPE_Z * 5.0)
    slope_p = np.stack([SLOPE_X, bump - 0.03, SLOPE_Z], axis=1)
    slope_sh = np.clip(0.28 + 0.40 * np.sin(scroll_u * 5.5 + SLOPE_Z * 3.5), 0.14, 0.82)
    slope_tg = np.where(slope_sh > 0.46, SLOPE_LIT, SLOPE_DARK).astype(np.int32)

    wall_u = WALL_X + (t_norm * 3.6) % 3.6
    wall_z = 0.42 + 0.08 * np.sin(wall_u * 3.0 + WALL_Y * 4.0)
    wall_p = np.stack([WALL_X, WALL_Y, wall_z], axis=1)
    wall_sh = np.clip(0.20 + 0.32 * np.sin(wall_u * 4.0 - WALL_Y * 5.0), 0.10, 0.62)
    wall_tg = np.where(wall_sh > 0.36, SLOPE_LIT, SLOPE_DARK).astype(np.int32)

    # 4) Crushed stone dust rolling downhill (-X)
    age = (DUST_PHASE + t_norm * DUST_SPEED * 1.8) % 1.0
    dx = 0.10 - age * 2.4
    dy = 0.05 + np.sin(age * math.pi) * DUST_ARC
    dust_p = np.stack([dx, dy, DUST_Z], axis=1)
    dust_sh = np.sin(age * math.pi) * 1.15

    P = np.concatenate([b_p, fig_p, slope_p, wall_p, dust_p], axis=0)
    P = rot_z(P, SLOPE_ANGLE)
    P = rot_y(P, -0.28)
    P = rot_x(P, 0.05)

    SH = np.concatenate([b_shade, fig_sh, slope_sh, wall_sh, dust_sh], axis=0)
    TG = np.concatenate(
        [
            b_tags,
            fig_tg,
            slope_tg,
            wall_tg,
            np.full(N_DUST, DUST_COL, dtype=np.int32),
        ],
        axis=0,
    )
    ID = np.concatenate(
        [
            np.full(len(b_p), 0, dtype=np.int32),
            HUMAN_PARTS,
            np.full(len(slope_p), 10, dtype=np.int32),
            np.full(len(wall_p), 11, dtype=np.int32),
            np.full(N_DUST, -1, dtype=np.int32),
        ],
        axis=0,
    )

    cam = make_camera(eye=(-0.05, 0.88, 5.10), target=(-0.05, 0.76, 0.0))

    def _particle_glyph(_ft: np.ndarray, fs: np.ndarray, _fi: np.ndarray, _fj: np.ndarray) -> np.ndarray:
        return np.where(fs > 0.62, AT["*"], np.where(fs > 0.34, AT["+"], AT["."]))

    rf = raster_3d(
        t=t,
        cols=cols,
        rows=rows,
        aspect=aspect,
        points=P,
        shade=SH,
        tags=TG,
        part_ids=ID,
        look=cam,
        fov=2.38,
        depth_gap=0.03,
        glint_tags=(DUST_COL,),
        edge_min=0.84,
        particle_fn=_particle_glyph,
    )
    return rf, ("sisyphus.exe   exit_code: None", f"progress 0.00%   t {t:05.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 9:16 3D Sisyphus ASCII video.")
    parser.add_argument("--output", type=Path, default=Path("output/shorts/sisyphus_3d_demo.mp4"))
    parser.add_argument("--detail", choices=("pools", "detailed", "classic", "braille", "dots"), default="pools")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--cols", type=int, default=154)
    parser.add_argument("--audio", type=Path, default=None, help="Optional audio/music file path")
    parser.add_argument("--audio-start", type=float, default=0.0, help="Start offset in seconds inside audio")
    parser.add_argument("--split-screen", action="store_true", help="Enable 9:16 split-screen code panel")
    args = parser.parse_args()

    src_path = Path(__file__).resolve()
    lines = src_path.read_text(encoding="utf-8").splitlines()
    markers = ("def _load_baked_human(", "def _sample_human_frame(", "def build_frame(", "def main(")
    sec_lines = [
        next((i for i, ln in enumerate(lines) if m in ln), 0)
        for m in markers
    ]

    cfg = Ascii3DConfig(
        fps=args.fps,
        duration=args.duration,
        cols=args.cols,
        detail=args.detail,
        palette="sistine",
        trail=0.30,
        bloom=0.98,
        split_screen=args.split_screen,
        hud_brand="@sungurcasina",
        code_title="sisyphus_3d.py",
        tag_colors=SISYPHUS_3D_COLORS,
    )
    out = render_3d_ascii_video(
        frame_fn=lambda t, c, r, asp: build_frame(t, c, r, asp, duration=args.duration),
        output_video=args.output,
        config=cfg,
        source_code_path=src_path,
        code_section_lines=sec_lines,
        audio_path=args.audio,
        audio_start=args.audio_start,
    )
    print(f"Rendered: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

