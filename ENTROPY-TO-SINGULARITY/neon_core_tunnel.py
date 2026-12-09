"""9:16 split-screen LED/CRT dots renderer: From Entropy to Singularity (Gürültüden Öze)."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ascii_animator import (
    DENSE_CHARS,
    DETAILED_CHARS,
    EDGE_CHARS,
    JIN2_POOLS,
    _apply_bloom,
    _apply_edge_chars,
    _apply_pool_shimmer,
    _build_dot_mask,
    _build_glyph_mask_atlas,
    _draw_syntax_line,
    find_monospace_font,
)


@dataclass(frozen=True)
class NeonTunnelConfig:
    """Configuration for 9:16 LED/CRT dots Entropy-to-Singularity video."""

    width: int = 1080
    height: int = 1920
    fps: int = 60
    duration: float = 14.0
    cols: int = 0
    detail: str = "dots"
    core: str = "eye"
    eye_image: Path | None = None
    top_ratio: float = 0.60
    bloom: float = 0.72
    trail: float = 0.60
    hud_brand: str = "sungurcasina"
    code_title: str = "neon_core_tunnel.py"
    audio_path: Path | None = None
    audio_start: float = 0.0
    crf: int = 18
    preset: str = "medium"


def _extract_audio_envelopes(
    audio_path: Path,
    audio_start: float,
    duration: float,
    total_frames: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Decode audio clip and return per-frame (energy, beat_pulse) in [0..1] plus drop t_norm."""
    sr = 22050
    cmd = [
        "ffmpeg",
        "-ss",
        f"{audio_start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-",
        "-loglevel",
        "error",
    ]
    raw = subprocess.check_output(cmd)
    y = np.frombuffer(raw, dtype=np.float32)
    expected = int(duration * sr)
    if len(y) < expected:
        y = np.pad(y, (0, expected - len(y)))
    else:
        y = y[:expected]

    # Simple 1-pole low-pass (~160 Hz) to isolate kick/sub-bass punches
    alpha = 0.045
    bass = np.empty_like(y)
    acc = 0.0
    for i in range(len(y)):
        acc += alpha * (float(y[i]) - acc)
        bass[i] = acc

    samples_per_frame = len(y) / max(1, total_frames)
    energy = np.zeros(total_frames, dtype=np.float32)
    bass_rms = np.zeros(total_frames, dtype=np.float32)
    for f_i in range(total_frames):
        s0 = int(f_i * samples_per_frame)
        s1 = max(s0 + 1, int((f_i + 1) * samples_per_frame))
        seg = y[s0:s1]
        bseg = bass[s0:s1]
        energy[f_i] = float(np.sqrt(np.mean(seg * seg)))
        bass_rms[f_i] = float(np.sqrt(np.mean(bseg * bseg)))

    p95 = max(1e-5, float(np.percentile(energy, 95)))
    energy_norm = np.clip(energy / p95, 0.0, 1.2)

    # Beat transient with fast attack and smooth exponential decay
    bp95 = max(1e-5, float(np.percentile(bass_rms, 95)))
    bass_norm = np.clip(bass_rms / bp95, 0.0, 1.3)
    pulse = np.zeros(total_frames, dtype=np.float32)
    cur = 0.0
    for f_i in range(total_frames):
        prev_b = bass_norm[max(0, f_i - 3)]
        onset = max(0.0, float(bass_norm[f_i] - prev_b) * 2.2)
        cur = max(cur * 0.86, min(1.0, onset + 0.35 * float(bass_norm[f_i])))
        pulse[f_i] = cur

    # Locate strongest drop jump between 40% and 85% of clip
    i0 = int(total_frames * 0.40)
    i1 = int(total_frames * 0.85)
    best_i = int(total_frames * 0.50)
    best_jump = -1.0
    for i in range(i0, i1):
        pre = float(np.mean(energy_norm[max(0, i - 25) : i]))
        post = float(np.mean(energy_norm[i : min(total_frames, i + 25)]))
        jump = (post - pre) * post
        if jump > best_jump:
            best_jump = jump
            best_i = i
    drop_t_norm = best_i / max(1, total_frames - 1)
    return energy_norm, pulse, drop_t_norm


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _lerp_rgb(c0: tuple[float, float, float], c1: tuple[float, float, float], t: float) -> np.ndarray:
    t_c = max(0.0, min(1.0, t))
    return np.array(
        [
            c0[0] + (c1[0] - c0[0]) * t_c,
            c0[1] + (c1[1] - c0[1]) * t_c,
            c0[2] + (c1[2] - c0[2]) * t_c,
        ],
        dtype=np.float32,
    )


def _draw_glow_segment(
    ss_rgb: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    col: np.ndarray,
    intensity: float,
) -> None:
    """Rasterize a luminous anti-aliased segment onto 2x supersampled RGB canvas."""
    h, w, _ = ss_rgb.shape
    dist = math.hypot(x1 - x0, y1 - y0)
    steps = max(2, int(dist * 1.5))
    u = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    px = x0 + (x1 - x0) * u
    py = y0 + (y1 - y0) * u

    for ox, oy, weight in ((0, 0, 1.0), (-1, 0, 0.32), (1, 0, 0.32), (0, -1, 0.32), (0, 1, 0.32)):
        ix = np.rint(px).astype(np.int32) + ox
        iy = np.rint(py).astype(np.int32) + oy
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        if np.any(valid):
            add_rgb = col * (intensity * weight)
            np.maximum.at(ss_rgb[..., 0], (iy[valid], ix[valid]), add_rgb[0])
            np.maximum.at(ss_rgb[..., 1], (iy[valid], ix[valid]), add_rgb[1])
            np.maximum.at(ss_rgb[..., 2], (iy[valid], ix[valid]), add_rgb[2])


def _render_procedural_realistic_eye(
    dx_ss: np.ndarray,
    dy_ss: np.ndarray,
    primary_col: np.ndarray,
    focus: float,
    chaos: float,
    pulse: float,
    t_sec: float,
    t_norm: float,
    eye_open_val: float,
    eye_appear: float,
    burst2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Procedurally render a living, dynamic anatomical eye (saccades, blink, iris ripples, beat burst).

    Returns (eye_rgb, eye_alpha) of shapes (ss_h, ss_w, 3) and (ss_h, ss_w) in [0..1].
    """
    h, w = dx_ss.shape
    if eye_appear <= 0.005:
        return np.zeros((h, w, 3), dtype=np.float32), np.zeros((h, w), dtype=np.float32)

    eye_rgb = np.zeros((h, w, 3), dtype=np.float32)

    # Dynamic saccadic gaze: scans left/right while opening, snaps dead-center before drop, micro-darts on 0:19
    scan_env = max(0.0, 1.0 - _smoothstep((t_norm - 0.36) / 0.10))
    gx = 0.085 * math.sin(t_sec * 2.4) * scan_env + 0.015 * math.sin(t_sec * 18.0) * burst2
    gy = 0.032 * math.cos(t_sec * 1.9) * scan_env + 0.010 * math.cos(t_sec * 14.0) * burst2
    ex = dx_ss - gx
    ey = dy_ss - gy

    # Natural quick blink around t = 15.8s (t_norm ~ 0.69) + subtle beat eyelid tension
    blink_dist = abs(t_sec - 15.8)
    blink_factor = 1.0 - 0.88 * math.exp(-(blink_dist ** 2) / 0.012)
    beat_squint = 1.0 - 0.06 * pulse

    # Asymmetric almond eyelid curves (x in [-0.46, 0.46])
    eye_w = 0.46
    u = np.clip(dx_ss / eye_w, -1.0, 1.0)
    eye_open = max(0.08, min(1.0, eye_open_val * blink_factor * beat_squint))
    upper_y = -(0.008 + 0.202 * eye_open) * (np.maximum(0.0, 1.0 - u ** 2) ** 0.72) * (1.0 - 0.08 * u)
    lower_y = (0.006 + 0.144 * eye_open) * (np.maximum(0.0, 1.0 - u ** 2) ** 0.85) * (1.0 + 0.05 * u)

    inside_x = np.abs(dx_ss) <= eye_w
    inside_eye = inside_x & (dy_ss >= upper_y) & (dy_ss <= lower_y)

    # Smooth anti-aliased eyelid mask
    dist_top = dy_ss - upper_y
    dist_bot = lower_y - dy_ss
    lid_aa = np.clip(np.minimum(dist_top, dist_bot) * 45.0, 0.0, 1.0) * inside_x.astype(np.float32)

    # 1) 3D Eyeball Sclera shading (curved off-white, darker in corners & under upper lid)
    rad_eye = np.sqrt(ex ** 2 + ey ** 2)
    sclera_curve = np.clip(1.0 - (dx_ss / 0.55) ** 2, 0.25, 1.0)
    lid_shadow = np.clip((dy_ss - upper_y) / 0.065, 0.32, 1.0)
    sclera_lum = sclera_curve * lid_shadow * (0.78 + 0.15 * focus)
    sclera_col = np.array([210.0, 224.0, 238.0], dtype=np.float32)[None, None, :] * sclera_lum[:, :, None]

    # 2) Detailed Sapphire-Blue Iris + Rotating Striations + Energy Ripples
    r_iris = 0.175
    r_pupil = 0.048 + 0.028 * pulse + 0.018 * burst2
    ang_i = np.arctan2(ey, ex) + t_sec * 0.35

    limbal = np.exp(-((rad_eye - r_iris) ** 2) / 0.00025)
    # Multi-frequency rotating radial iris fibers + outward beat ripple
    ripple = 0.25 * np.sin(rad_eye * 55.0 - t_sec * 9.0) * (0.35 + 0.65 * pulse + burst2)
    fibers = (
        0.55
        + 0.28 * np.sin(ang_i * 34.0 + np.sin(rad_eye * 40.0 - t_sec * 2.5) * 1.4)
        + 0.17 * np.cos(ang_i * 62.0 - rad_eye * 25.0)
        + ripple
    )
    # Sapphire outer -> electric cyan mid -> warm amber collar near pupil
    t_rad = np.clip((rad_eye - r_pupil) / max(1e-4, r_iris - r_pupil), 0.0, 1.0)
    c_collar = np.array([185.0, 155.0, 80.0], dtype=np.float32)
    c_mid = np.array([38.0, 165.0, 248.0], dtype=np.float32)
    c_outer = np.array([18.0, 72.0, 155.0], dtype=np.float32)

    iris_base = np.where(
        (t_rad < 0.25)[:, :, None],
        c_collar[None, None, :] * (1.0 - t_rad / 0.25)[:, :, None] + c_mid[None, None, :] * (t_rad / 0.25)[:, :, None],
        c_mid[None, None, :] * (1.0 - (t_rad - 0.25) / 0.75)[:, :, None]
        + c_outer[None, None, :] * ((t_rad - 0.25) / 0.75)[:, :, None],
    )
    iris_col = iris_base * (0.65 + 0.65 * fibers[:, :, None]) * lid_shadow[:, :, None]
    # Darken outer limbal ring
    iris_col *= (1.0 - 0.68 * limbal[:, :, None])

    # Blend sclera -> iris
    iris_aa = np.clip((r_iris - rad_eye) * 55.0, 0.0, 1.0)
    eye_surface = sclera_col * (1.0 - iris_aa[:, :, None]) + iris_col * iris_aa[:, :, None]

    # 3) Deep Black Pupil + Piercing Sky/Window Catchlight Reflection
    pupil_aa = np.clip((r_pupil - rad_eye) * 70.0, 0.0, 1.0)
    eye_surface *= (1.0 - pupil_aa[:, :, None])

    # Crisp specular catchlights (main upper-left glint + tiny secondary glint)
    glint1 = np.exp(-(((ex + 0.036) ** 2 + (ey + 0.036) ** 2) / 0.00055))
    glint2 = np.exp(-(((ex - 0.042) ** 2 + (ey - 0.025) ** 2) / 0.00022)) * 0.65
    glint_col = np.array([245.0, 252.0, 255.0], dtype=np.float32)[None, None, :]
    eye_surface = np.clip(eye_surface + glint_col * (glint1 + glint2)[:, :, None], 0.0, 255.0)

    eye_rgb = eye_surface * lid_aa[:, :, None]

    # 4) Upper Eyelid Crease + Curved Eyelashes (extending outside the eye opening)
    crease_y = upper_y - 0.055 * (np.maximum(0.0, 1.0 - u ** 2) ** 0.65)
    crease_line = np.exp(-((dy_ss - crease_y) ** 2) / 0.00018) * inside_x.astype(np.float32) * 0.55

    # Upper & lower lid rims
    upper_rim = np.exp(-((dy_ss - upper_y) ** 2) / 0.00014) * inside_x.astype(np.float32)
    lower_rim = np.exp(-((dy_ss - lower_y) ** 2) / 0.00010) * inside_x.astype(np.float32) * 0.75

    # Radiating curved eyelashes along upper and lower lids
    lash_mask = np.zeros((h, w), dtype=np.float32)
    n_upper_lashes = 26
    for li in range(n_upper_lashes):
        lu = -0.88 + (li / (n_upper_lashes - 1)) * 1.78
        lx0 = lu * eye_w
        ly0 = -(0.008 + 0.202 * eye_open) * (max(0.0, 1.0 - lu ** 2) ** 0.72) * (1.0 - 0.08 * lu)
        lash_len = 0.045 + 0.055 * max(0.0, (lu + 0.4) / 1.4)
        lash_ang = -math.pi * 0.5 + lu * 0.58
        # Distance to short lash segment
        lx1 = lx0 + math.cos(lash_ang) * lash_len
        ly1 = ly0 + math.sin(lash_ang) * lash_len
        vx_l, vy_l = lx1 - lx0, ly1 - ly0
        seg_l2 = max(1e-6, vx_l * vx_l + vy_l * vy_l)
        t_proj = np.clip(((dx_ss - lx0) * vx_l + (dy_ss - ly0) * vy_l) / seg_l2, 0.0, 1.0)
        d2 = (dx_ss - (lx0 + t_proj * vx_l)) ** 2 + (dy_ss - (ly0 + t_proj * vy_l)) ** 2
        lash_mask = np.maximum(lash_mask, np.exp(-d2 / 0.00009) * (1.0 - 0.45 * t_proj))

    n_lower_lashes = 18
    for li in range(n_lower_lashes):
        lu = -0.78 + (li / (n_lower_lashes - 1)) * 1.56
        lx0 = lu * eye_w
        ly0 = (0.006 + 0.144 * eye_open) * (max(0.0, 1.0 - lu ** 2) ** 0.85) * (1.0 + 0.05 * lu)
        lash_len = 0.025 + 0.028 * max(0.0, (lu + 0.5) / 1.5)
        lash_ang = math.pi * 0.5 - lu * 0.45
        lx1 = lx0 + math.cos(lash_ang) * lash_len
        ly1 = ly0 + math.sin(lash_ang) * lash_len
        vx_l, vy_l = lx1 - lx0, ly1 - ly0
        seg_l2 = max(1e-6, vx_l * vx_l + vy_l * vy_l)
        t_proj = np.clip(((dx_ss - lx0) * vx_l + (dy_ss - ly0) * vy_l) / seg_l2, 0.0, 1.0)
        d2 = (dx_ss - (lx0 + t_proj * vx_l)) ** 2 + (dy_ss - (ly0 + t_proj * vy_l)) ** 2
        lash_mask = np.maximum(lash_mask, np.exp(-d2 / 0.00007) * (1.0 - 0.5 * t_proj) * 0.72)

    lid_detail = np.clip(upper_rim + lower_rim + crease_line + lash_mask, 0.0, 1.0)
    lid_detail_col = _lerp_rgb(primary_col, (225.0, 238.0, 250.0), 0.55 + 0.35 * focus)
    eye_rgb = np.maximum(eye_rgb, lid_detail_col[None, None, :] * lid_detail[:, :, None])

    # Blend from Entropy tint -> full natural sapphire-blue & crisp sclera in Clarity
    nat_w = 0.15 + 0.85 * focus
    eye_gray = (0.299 * eye_rgb[..., 0] + 0.587 * eye_rgb[..., 1] + 0.114 * eye_rgb[..., 2])[:, :, None] / 255.0
    tinted = eye_gray * primary_col[None, None, :]
    final_eye = tinted * (1.0 - nat_w) + eye_rgb * nat_w

    eye_alpha = np.clip(np.maximum(lid_aa, lid_detail), 0.0, 1.0) * eye_appear
    return final_eye * eye_appear, eye_alpha


def _load_photo_eye_canvas(
    image_path: Path,
    ss_w: int,
    ss_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and center-fit realistic eye photo onto (ss_h, ss_w, 3) with smooth elliptical vignette."""
    img = Image.open(image_path).convert("RGB")
    iw, ih = img.size
    # Cover-fit horizontally/vertically around the eye center
    scale = max(ss_w / max(1, iw), (ss_h * 0.72) / max(1, ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = np.asarray(img.resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.float32)

    canvas = np.zeros((ss_h, ss_w, 3), dtype=np.float32)
    x0_src = max(0, (nw - ss_w) // 2)
    y0_src = max(0, (nh - ss_h) // 2)
    x0_dst = max(0, (ss_w - nw) // 2)
    y0_dst = max(0, (ss_h - nh) // 2)
    cw = min(ss_w - x0_dst, nw - x0_src)
    ch = min(ss_h - y0_dst, nh - y0_src)
    canvas[y0_dst : y0_dst + ch, x0_dst : x0_dst + cw] = resized[y0_src : y0_src + ch, x0_src : x0_src + cw]

    # Contrast boost for crisp ASCII eyelashes & sapphire iris
    lum = 0.299 * canvas[..., 0] + 0.587 * canvas[..., 1] + 0.114 * canvas[..., 2]
    canvas = np.clip((canvas - 18.0) * 1.18, 0.0, 255.0)

    yy, xx = np.mgrid[0:ss_h, 0:ss_w]
    nx = (xx - (ss_w - 1) * 0.5) / max(1.0, ss_w * 0.44)
    ny = (yy - (ss_h - 1) * 0.5) / max(1.0, ss_h * 0.30)
    vignette = np.exp(-((nx ** 2 + ny ** 2) ** 1.65)).astype(np.float32)
    return canvas, vignette


def _sample_eye_core(
    rx: float,
    ry: float,
    rz: float,
    pulse: float,
    chaos: float,
    eye_open: float,
    gaze_x: float,
    gaze_y: float,
    noise_dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D almond-eye torus frame + radial iris + inner pupil sphere.

    Returns (pts_3d, nrms_3d, part_tags) where tag: 0=3D almond eye frame, 1=iris, 2=pupil sphere.
    """
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    tag_list: list[np.ndarray] = []

    # 1) 3D Almond-Eye Torus (vesica piscis curve extruded into a 3D tube)
    nu, nv = 84, 18
    u = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False, dtype=np.float32)

    eye_w = 0.41
    eye_h = 0.048 + 0.135 * eye_open + 0.015 * pulse
    sin_u = np.sin(u)
    cos_u = np.cos(u)
    # Sharp predatory almond pinch at corners + fierce flattened upper brow
    pinch = np.abs(sin_u) ** 0.66
    cx_curve = eye_w * cos_u
    upper_mask = sin_u < 0
    brow_flatten = np.where(upper_mask, 0.86 + 0.14 * np.abs(cos_u), 1.0)
    cy_curve = eye_h * np.sign(sin_u) * pinch * brow_flatten

    # Tangent & outward normal in XY plane for 3D tube cross-section
    dx_du = np.gradient(cx_curve)
    dy_du = np.gradient(cy_curve)
    t_len = np.maximum(1e-5, np.sqrt(dx_du ** 2 + dy_du ** 2))
    out_x = dy_du / t_len
    out_y = -dx_du / t_len

    ug, vg = np.meshgrid(np.arange(nu), v, indexing="ij")
    r_tube = 0.032 + 0.008 * pulse
    cos_v = np.cos(vg)
    sin_v = np.sin(vg)

    tx = cx_curve[ug] + r_tube * cos_v * out_x[ug]
    ty = cy_curve[ug] + r_tube * cos_v * out_y[ug]
    tz = r_tube * sin_v

    nx = cos_v * out_x[ug]
    ny = cos_v * out_y[ug]
    nz = sin_v

    t_pts = np.stack([tx.ravel(), ty.ravel(), tz.ravel()], axis=1)
    t_nrms = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], axis=1)

    # Subtle 3D tilt that locks dead-ahead onto the viewer as focus rises
    lock_amp = 0.08 + 0.28 * chaos
    tilt_x = lock_amp * math.sin(rx * 0.85)
    tilt_y = lock_amp * math.cos(ry * 0.70)
    tilt_z = 0.05 * math.sin(rz * 0.60) * chaos
    cx_r, sx_r = math.cos(tilt_x), math.sin(tilt_x)
    cy_r, sy_r = math.cos(tilt_y), math.sin(tilt_y)
    cz_r, sz_r = math.cos(tilt_z), math.sin(tilt_z)
    mx = np.array([[1, 0, 0], [0, cx_r, -sx_r], [0, sx_r, cx_r]], dtype=np.float32)
    my = np.array([[cy_r, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy_r]], dtype=np.float32)
    mz = np.array([[cz_r, -sz_r, 0], [sz_r, cz_r, 0], [0, 0, 1]], dtype=np.float32)
    rot_eye = mz @ my @ mx
    pts_list.append(t_pts @ rot_eye.T)
    nrm_list.append(t_nrms @ rot_eye.T)
    tag_list.append(np.zeros(len(t_pts), dtype=np.int32))

    # 2) Circular Iris Ring + Radial Fibers inside the almond eye
    n_iris_ring = 96
    ia = np.linspace(0.0, 2.0 * math.pi, n_iris_ring, endpoint=False, dtype=np.float32)
    r_iris = 0.145 + 0.012 * pulse
    ir_ring_pts = np.stack(
        [gaze_x + r_iris * np.cos(ia), gaze_y + r_iris * np.sin(ia), np.full(n_iris_ring, 0.02, dtype=np.float32)],
        axis=1,
    )
    n_fibers = 28
    n_rad = 6
    f_ang = np.linspace(0.0, 2.0 * math.pi, n_fibers, endpoint=False, dtype=np.float32)
    f_r = np.linspace(0.088, r_iris - 0.008, n_rad, dtype=np.float32)
    fg_a, fg_r = np.meshgrid(f_ang, f_r, indexing="ij")
    fx = gaze_x + fg_r * np.cos(fg_a + rz * 0.35)
    fy = gaze_y + fg_r * np.sin(fg_a + rz * 0.35)
    ir_fib_pts = np.stack([fx.ravel(), fy.ravel(), np.full(fx.size, 0.02, dtype=np.float32)], axis=1)

    ir_all = np.concatenate([ir_ring_pts, ir_fib_pts], axis=0)
    # Clip iris cleanly inside almond opening
    arch_clip = eye_h * (np.maximum(0.0, 1.0 - (np.clip(np.abs(ir_all[:, 0]) / eye_w, 0.0, 1.0) ** 2)) ** 0.72)
    keep_ir = np.abs(ir_all[:, 1]) <= arch_clip * 0.92
    if np.any(keep_ir):
        ir_kept = ir_all[keep_ir] @ rot_eye.T
        ir_nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(ir_kept), 1))
        pts_list.append(ir_kept)
        nrm_list.append(ir_nrms)
        tag_list.append(np.ones(len(ir_kept), dtype=np.int32))

    # 3) Inner Sphere = Sharp, Menacing Pupil (tight predatory core + piercing rim)
    su, sv = 28, 16
    su_g, sv_g = np.meshgrid(
        np.linspace(0.0, 2.0 * math.pi, su, endpoint=False, dtype=np.float32),
        np.linspace(0.05, math.pi - 0.05, sv, dtype=np.float32),
        indexing="ij",
    )
    sr_x = 0.058 + 0.014 * pulse
    sr_y = 0.088 + 0.018 * pulse
    sr_z = 0.072 + 0.015 * pulse
    sx = gaze_x + sr_x * np.sin(sv_g) * np.cos(su_g)
    sy = gaze_y + sr_y * np.sin(sv_g) * np.sin(su_g)
    sz = sr_z * np.cos(sv_g)
    s_pts_local = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    s_nrms_local = np.stack(
        [(s_pts_local[:, 0] - gaze_x) / max(1e-5, sr_x), (s_pts_local[:, 1] - gaze_y) / max(1e-5, sr_y), s_pts_local[:, 2] / max(1e-5, sr_z)],
        axis=1,
    )
    s_pts = s_pts_local @ rot_eye.T
    s_nrms = s_nrms_local @ rot_eye.T
    pts_list.append(s_pts)
    nrm_list.append(s_nrms)
    tag_list.append(np.full(len(s_pts), 2, dtype=np.int32))

    all_pts = np.concatenate(pts_list, axis=0)
    all_nrms = np.concatenate(nrm_list, axis=0)
    all_tags = np.concatenate(tag_list, axis=0)

    if chaos > 0.005:
        n_use = min(len(all_pts), len(noise_dirs))
        all_pts[:n_use] = all_pts[:n_use] + noise_dirs[:n_use] * (0.24 * chaos)

    return all_pts, all_nrms, all_tags


def _sample_toroid_core(
    rx: float,
    ry: float,
    rz: float,
    pulse: float,
    chaos: float,
    noise_dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3D rotated torus + inner sphere, perturbed by chaos [0..1]."""
    nu, nv = 54, 24
    u = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False, dtype=np.float32)
    ug, vg = np.meshgrid(u, v, indexing="ij")

    R = 0.245 + 0.03 * pulse
    r = 0.055 + 0.012 * pulse
    tx = (R + r * np.cos(vg)) * np.cos(ug)
    ty = (R + r * np.cos(vg)) * np.sin(ug)
    tz = r * np.sin(vg)

    nx = np.cos(vg) * np.cos(ug)
    ny = np.cos(vg) * np.sin(ug)
    nz = np.sin(vg)

    pts = np.stack([tx.ravel(), ty.ravel(), tz.ravel()], axis=1)
    nrms = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], axis=1)

    su, sv = 28, 16
    su_g, sv_g = np.meshgrid(
        np.linspace(0.0, 2.0 * math.pi, su, endpoint=False, dtype=np.float32),
        np.linspace(0.05, math.pi - 0.05, sv, dtype=np.float32),
        indexing="ij",
    )
    sr = 0.122 + 0.028 * pulse
    sx = sr * np.sin(sv_g) * np.cos(su_g)
    sy = sr * np.sin(sv_g) * np.sin(su_g)
    sz = sr * np.cos(sv_g)
    s_pts = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    s_nrms = s_pts / max(1e-5, sr)

    all_pts = np.concatenate([pts, s_pts], axis=0)
    all_nrms = np.concatenate([nrms, s_nrms], axis=0)

    # Scatter vertices outward when chaos > 0; snap cleanly into geometry as chaos -> 0
    if chaos > 0.005:
        all_pts = all_pts + noise_dirs[: len(all_pts)] * (0.28 * chaos)

    cx, sx_r = math.cos(rx), math.sin(rx)
    cy, sy_r = math.cos(ry), math.sin(ry)
    cz, sz_r = math.cos(rz), math.sin(rz)

    mx = np.array([[1, 0, 0], [0, cx, -sx_r], [0, sx_r, cx]], dtype=np.float32)
    my = np.array([[cy, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz_r, 0], [sz_r, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot = mz @ my @ mx

    return all_pts @ rot.T, all_nrms @ rot.T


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
        lineno = f"{idx + 1:3d}"
        draw.text((76, y), lineno, font=font, fill=(78, 88, 98))
        clean = raw_line.split("# type: ignore")[0].rstrip()
        trimmed = clean if len(clean) <= 74 else clean[:71] + "..."
        _draw_syntax_line(draw, 134, y, trimmed, font, accent)
    return strip


def _find_section_lines(code_lines: list[str]) -> list[int]:
    """Locate 4 narrative code section line indices for scene-synchronized scrolling."""
    markers = [
        "# [SCENE 1] ENTROPY",
        "# [SCENE 2] ALIGNMENT",
        "# [SCENE 3] CLARITY",
        "# [SCENE 4] SINGULARITY",
    ]
    found: list[int] = []
    for m in markers:
        idx = next((i for i, ln in enumerate(code_lines) if ln.lstrip().startswith(m)), 0)
        found.append(max(0, idx - 1))
    return found


def render_neon_tunnel_video(output_video: Path, config: NeonTunnelConfig) -> Path:
    """Render 9:16 split-screen LED/CRT dots Entropy-to-Singularity video to MP4."""
    project_root = Path(__file__).resolve().parents[2]
    output_video.parent.mkdir(parents=True, exist_ok=True)

    top_h = int(config.height * config.top_ratio)
    bot_h = config.height - top_h

    is_dots = config.detail == "dots"
    cols = config.cols if config.cols > 0 else (108 if is_dots else 104)
    cell_w = max(3, config.width // cols)
    cell_h = cell_w if is_dots else max(5, int(round(cell_w * 1.75)))
    rows = top_h // cell_h
    grid_w = cols * cell_w
    grid_h = rows * cell_h
    pad_x = (config.width - grid_w) // 2
    pad_y = (top_h - grid_h) // 2

    ss_h = rows * 2
    ss_w = cols * 2
    dot_mask = _build_dot_mask(cell_w, cell_h, radius_ratio=0.45) if is_dots else None

    code_font_path = find_monospace_font(project_root, bold=False)
    hud_font_path = find_monospace_font(project_root, bold=True)
    code_font = ImageFont.truetype(str(code_font_path), 19) if code_font_path else ImageFont.load_default()
    hud_font = ImageFont.truetype(str(hud_font_path), 24) if hud_font_path else ImageFont.load_default()

    pool_bounds: list[tuple[int, int]] | None = None
    if is_dots:
        mask_atlas = np.empty((0, cell_h, cell_w), dtype=np.uint8)
        n_levels = 256
    else:
        if config.detail == "pools":
            ramp_chars = "".join(JIN2_POOLS)
            pool_bounds = []
            offset = 0
            for p_str in JIN2_POOLS:
                pool_bounds.append((offset, offset + len(p_str)))
                offset += len(p_str)
        elif config.detail == "detailed":
            ramp_chars = DETAILED_CHARS
        else:
            ramp_chars = DENSE_CHARS
        n_levels = len(ramp_chars)
        all_chars = ramp_chars + ("".join(EDGE_CHARS) if config.detail == "detailed" else "")
        glyph_font_path = hud_font_path or code_font_path
        mask_atlas = _build_glyph_mask_atlas(all_chars, glyph_font_path, cell_w, cell_h)

    yy_cell, xx_cell = np.mgrid[0:rows, 0:cols]
    bayer_4x2 = np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0
    bayer_cell = np.tile(bayer_4x2, ((rows + 3) // 4, (cols + 1) // 2))[:rows, :cols]

    source_path = Path(__file__).resolve()
    code_lines = source_path.read_text(encoding="utf-8").splitlines()
    sec_lines = _find_section_lines(code_lines)
    code_line_h = 25
    accent_col = (240, 210, 120)
    hud_col = (220, 238, 250)
    hl_bg = (22, 38, 48)
    code_strip_img = _render_safe_code_strip(code_lines, config.width, code_line_h, code_font, accent_col)
    code_strip_arr = np.asarray(code_strip_img, dtype=np.uint8)

    header_h = 54
    visible_code_h = bot_h - header_h
    max_scroll = max(0, code_strip_arr.shape[0] - visible_code_h)

    yy_ss, xx_ss = np.mgrid[0:ss_h, 0:ss_w]
    cx_ss = (ss_w - 1) * 0.5
    cy_ss = (ss_h - 1) * 0.5
    dx_ss = (xx_ss - cx_ss) / max(1.0, ss_w * 0.5)
    dy_ss = (yy_ss - cy_ss) / max(1.0, ss_w * 0.5)
    rad_ss = np.sqrt(dx_ss ** 2 + dy_ss ** 2).astype(np.float32)

    # Fixed random directions for chaos perturbation of the 3D core & noise motes
    rng = np.random.default_rng(404)
    n_core_pts = 54 * 24 + 28 * 16 + 1024
    core_noise_dirs = rng.normal(0.0, 1.0, (n_core_pts, 3)).astype(np.float32)

    # Fixed per-pixel scatter offsets so the eye coalesces from scattered particles
    eye_scatter_dx = rng.normal(0.0, ss_w * 0.28, (ss_h, ss_w)).astype(np.float32)
    eye_scatter_dy = rng.normal(0.0, ss_h * 0.24, (ss_h, ss_w)).astype(np.float32)

    # 3D swirling & twinkling swarm particles (most in center, some on sides) for Entropy->Eye merge
    n_swarm = 1600
    n_center = int(n_swarm * 0.72)
    swarm_center = rng.normal(0.0, 0.20, (n_center, 3)).astype(np.float32)
    swarm_sides = rng.normal(0.0, 0.44, (n_swarm - n_center, 3)).astype(np.float32)
    swarm_pts = np.concatenate([swarm_center, swarm_sides], axis=0)
    swarm_phase = rng.uniform(0.0, 25.0, n_swarm).astype(np.float32)

    photo_eye_rgb: np.ndarray | None = None
    photo_eye_mask: np.ndarray | None = None
    if config.core == "photo_eye":
        eye_path = config.eye_image or (project_root / "assets" / "avatars" / "realistic_eye_ref.jpg")
        photo_eye_rgb, photo_eye_mask = _load_photo_eye_canvas(eye_path, ss_w, ss_h)

    n_noise = 520
    noise_x = rng.uniform(0.05, 0.95, n_noise).astype(np.float32)
    noise_y = rng.uniform(0.05, 0.95, n_noise).astype(np.float32)
    noise_vx = rng.uniform(-0.35, 0.35, n_noise).astype(np.float32)
    noise_vy = rng.uniform(-0.35, 0.35, n_noise).astype(np.float32)

    # Gate-level jitter seeds so gates start misaligned and lock onto one axis
    n_gates = 14
    gate_off_x = rng.uniform(-0.22, 0.22, n_gates).astype(np.float32)
    gate_off_y = rng.uniform(-0.22, 0.22, n_gates).astype(np.float32)
    gate_rot_bias = rng.uniform(-1.4, 1.4, n_gates).astype(np.float32)

    total_frames = max(1, int(round(config.duration * config.fps)))
    if config.audio_path is not None:
        audio_energy, audio_pulse, drop_t_norm = _extract_audio_envelopes(
            config.audio_path,
            config.audio_start,
            config.duration,
            total_frames,
        )
    else:
        audio_energy = None
        audio_pulse = None
        drop_t_norm = 0.78

    trail_buf: np.ndarray | None = None
    frame_rgb = np.zeros((config.height, config.width, 3), dtype=np.uint8)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{config.width}x{config.height}",
        "-r",
        str(config.fps),
        "-i",
        "-",
    ]
    if config.audio_path is not None:
        fade_out_st = max(0.5, config.duration - 0.8)
        ffmpeg_cmd.extend(
            [
                "-ss",
                f"{config.audio_start:.3f}",
                "-t",
                f"{config.duration:.3f}",
                "-i",
                str(config.audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-af",
                f"afade=t=in:st=0:d=0.35,afade=t=out:st={fade_out_st:.2f}:d=0.80",
                "-shortest",
            ]
        )
    ffmpeg_cmd.extend(
        [
            "-loglevel",
            "error",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(config.crf),
            "-preset",
            config.preset,
            "-movflags",
            "+faststart",
            str(output_video),
        ]
    )
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Meaningful 3-tone progression: Ember Red/Rust -> Ice Blue -> Pure White/Gold
    c_entropy = (225.0, 72.0, 52.0)
    c_align = (62.0, 185.0, 255.0)
    c_clarity = (218.0, 242.0, 255.0)
    c_gold = (255.0, 214.0, 108.0)

    try:
        dt = 1.0 / max(1, config.fps)
        for frame_idx in range(total_frames):
            t_sec = frame_idx * dt
            t_norm = frame_idx / max(1, total_frames - 1)

            # Narrative state variables:
            # chaos: 1.0 in Entropy -> 0.0 by Clarity
            # focus: 0.0 -> 1.0 as system locks in
            # singularity_t: 0.0 -> 1.0 in final act (golden shockwave)
            t_e1 = 0.36 * drop_t_norm
            t_e2 = 0.72 * drop_t_norm
            chaos = 1.0 - _smoothstep((t_norm - t_e1 * 0.7) / max(0.05, t_e2 - t_e1 * 0.7))
            focus = _smoothstep((t_norm - t_e1) / max(0.05, drop_t_norm - t_e1))
            singularity_t = _smoothstep((t_norm - drop_t_norm) / 0.14)

            if t_norm < t_e1:
                stage_label = "01 // ENTROPY"
                sec_idx = 0
                primary_col = _lerp_rgb(c_entropy, c_align, _smoothstep((t_norm - t_e1 * 0.6) / max(0.04, t_e1 * 0.5)))
            elif t_norm < t_e2:
                stage_label = "02 // ALIGNMENT"
                sec_idx = 1
                primary_col = _lerp_rgb(c_align, c_clarity, _smoothstep((t_norm - t_e2 * 0.7) / max(0.04, t_e2 * 0.35)))
            elif t_norm < drop_t_norm:
                stage_label = "03 // CLARITY"
                sec_idx = 2
                primary_col = _lerp_rgb(c_clarity, c_gold, _smoothstep((t_norm - (drop_t_norm - 0.06)) / 0.08))
            else:
                stage_label = "04 // SINGULARITY"
                sec_idx = 3
                primary_col = _lerp_rgb(c_gold, (255.0, 248.0, 225.0), _smoothstep((t_norm - (drop_t_norm + 0.06)) / 0.15))

            if audio_pulse is not None and audio_energy is not None:
                pulse = float(audio_pulse[frame_idx]) * 0.85 + float(audio_energy[frame_idx]) * 0.25
            else:
                pulse = 0.5 * math.exp(-((t_sec % 0.65) / 0.65) * 4.5) * (0.4 + 0.6 * focus)
            if t_norm >= drop_t_norm:
                pulse = max(pulse, math.exp(-((t_norm - drop_t_norm) / 0.22) * 3.0))

            # Soft radial core aura (kept subtle behind core so ring & sphere silhouette stay sharp)
            core_moat = np.clip((rad_ss - 0.14) / 0.26, 0.25, 1.0)
            halo_int = np.exp(-rad_ss * (4.6 - 1.4 * focus)) * (0.08 + 0.24 * focus + 0.25 * singularity_t) * core_moat
            ss_rgb = primary_col[None, None, :] * halo_int[:, :, None]

            # [SCENE 1] ENTROPY — scattered noise particles & jittering unaligned gates
            if chaos > 0.01:
                noise_x = np.mod(noise_x + noise_vx * dt * (0.4 + 0.8 * chaos), 1.0)
                noise_y = np.mod(noise_y + noise_vy * dt * (0.4 + 0.8 * chaos), 1.0)
                # Pull remaining motes toward center during alignment
                pull = (1.0 - chaos) * 0.04
                nx_s = (noise_x * (1.0 - pull) + 0.5 * pull) * ss_w
                ny_s = (noise_y * (1.0 - pull) + 0.5 * pull) * ss_h
                ix_n = np.rint(nx_s).astype(np.int32)
                iy_n = np.rint(ny_s).astype(np.int32)
                vn = (ix_n >= 0) & (ix_n < ss_w) & (iy_n >= 0) & (iy_n < ss_h)
                if np.any(vn):
                    ncol = primary_col * (0.85 * chaos)
                    np.maximum.at(ss_rgb[..., 0], (iy_n[vn], ix_n[vn]), ncol[0])
                    np.maximum.at(ss_rgb[..., 1], (iy_n[vn], ix_n[vn]), ncol[1])
                    np.maximum.at(ss_rgb[..., 2], (iy_n[vn], ix_n[vn]), ncol[2])

            # [SCENE 2] ALIGNMENT — hexagonal tunnel gates locking onto a single central axis
            n_sides = 6
            tunnel_speed = 0.48 + 0.22 * focus
            for g_idx in range(n_gates):
                z_raw = ((g_idx / n_gates) - (t_sec * tunnel_speed)) % 1.0
                z = 0.09 + z_raw * 0.91
                scale = 0.25 / z
                # Misalignment disappears as chaos -> 0
                jx = float(gate_off_x[g_idx]) * chaos * math.sin(t_sec * 6.0 + g_idx)
                jy = float(gate_off_y[g_idx]) * chaos * math.cos(t_sec * 5.0 + g_idx)
                rot_g = t_sec * 0.35 + z * (1.2 * focus) + float(gate_rot_bias[g_idx]) * chaos

                gate_fade = min(1.0, (1.0 - z) * 3.5) * min(1.0, z * 4.0)
                gate_lum = (0.45 + 0.55 * focus + 0.35 * pulse) * gate_fade
                col_g = _lerp_rgb(primary_col * 0.65, primary_col, 1.0 - z * 0.6)

                verts_x: list[float] = []
                verts_y: list[float] = []
                for s_i in range(n_sides):
                    a = rot_g + (s_i / n_sides) * 2.0 * math.pi
                    vx = (cx_ss + jx * ss_w) + math.cos(a) * scale * ss_w * 0.5
                    vy = (cy_ss + jy * ss_h) + math.sin(a) * scale * ss_w * 0.5
                    verts_x.append(vx)
                    verts_y.append(vy)
                for s_i in range(n_sides):
                    nxt = (s_i + 1) % n_sides
                    _draw_glow_segment(ss_rgb, verts_x[s_i], verts_y[s_i], verts_x[nxt], verts_y[nxt], col_g, gate_lum)

            # Secondary beat burst at 0:19 (t_sec ~ 19.0s)
            burst2 = math.exp(-(((t_sec - 19.0) / 0.45) ** 2)) if t_sec >= 18.85 else 0.0
            if burst2 > 0.01:
                pulse = max(pulse, burst2)

            # [SCENE 3] CLARITY — stripping excess, Procedural Realistic Eye coalescing from swirling 3D swarm
            if config.core == "eye":
                eye_appear = _smoothstep((t_norm - 0.14) / 0.18)
                converge = _smoothstep((t_norm - 0.08) / 0.30)
                eye_open_val = 0.08 + 0.92 * _smoothstep((t_norm - 0.20) / max(0.08, drop_t_norm - 0.22))

                # Swirling, twinkling 3D swarm of flies (intense red in Entropy) collapsing into the eye
                if converge < 0.995:
                    rx_s, ry_s, rz_s = t_sec * 1.15, t_sec * 1.45, t_sec * 0.70
                    cx_s, sx_s = math.cos(rx_s), math.sin(rx_s)
                    cy_s, sy_s = math.cos(ry_s), math.sin(ry_s)
                    cz_s, sz_s = math.cos(rz_s), math.sin(rz_s)
                    mx_s = np.array([[1, 0, 0], [0, cx_s, -sx_s], [0, sx_s, cx_s]], dtype=np.float32)
                    my_s = np.array([[cy_s, 0, sy_s], [0, 1, 0], [-sy_s, 0, cy_s]], dtype=np.float32)
                    mz_s = np.array([[cz_s, -sz_s, 0], [sz_s, cz_s, 0], [0, 0, 1]], dtype=np.float32)
                    rot_sw = mz_s @ my_s @ mx_s
                    sw_rot = swarm_pts @ rot_sw.T
                    sw_scale = (1.0 - converge) ** 1.15
                    z_sw = 1.65 - sw_rot[:, 2] * sw_scale
                    p_sw = 1.25 / np.maximum(0.4, z_sw)
                    sw_px = cx_ss + (sw_rot[:, 0] * sw_scale) * p_sw * ss_w * 0.5
                    sw_py = cy_ss + (sw_rot[:, 1] * sw_scale) * p_sw * ss_w * 0.5
                    twinkle_sw = 0.35 + 0.65 * np.maximum(0.0, np.sin(t_sec * 15.0 + swarm_phase))
                    sw_lum = twinkle_sw * (1.25 * (1.0 - converge * 0.5))
                    sw_col = primary_col[None, :] * sw_lum[:, None]
                    six_sw = np.rint(sw_px).astype(np.int32)
                    siy_sw = np.rint(sw_py).astype(np.int32)
                    v_sw = (six_sw >= 0) & (six_sw < ss_w) & (siy_sw >= 0) & (siy_sw < ss_h)
                    if np.any(v_sw):
                        np.maximum.at(ss_rgb[..., 0], (siy_sw[v_sw], six_sw[v_sw]), sw_col[v_sw, 0])
                        np.maximum.at(ss_rgb[..., 1], (siy_sw[v_sw], six_sw[v_sw]), sw_col[v_sw, 1])
                        np.maximum.at(ss_rgb[..., 2], (siy_sw[v_sw], six_sw[v_sw]), sw_col[v_sw, 2])

                eye_rgb, eye_alpha = _render_procedural_realistic_eye(
                    dx_ss,
                    dy_ss,
                    primary_col,
                    focus,
                    chaos,
                    pulse,
                    t_sec,
                    t_norm,
                    eye_open_val,
                    eye_appear,
                    burst2,
                )
                eye_gain = 0.65 + 0.45 * focus + 0.35 * pulse + 0.45 * burst2
                # Composite procedural eye over dimmed tunnel center so pupil stays dark & crisp
                ss_rgb = ss_rgb * (1.0 - eye_alpha[:, :, None] * 0.88) + eye_rgb * eye_gain
            elif config.core == "photo_eye" and photo_eye_rgb is not None and photo_eye_mask is not None:
                # Subtle scanline glitch in Entropy -> crystal-clear photo eye pulsing with beat
                eye_frame = photo_eye_rgb.copy()
                if chaos > 0.02:
                    n_bands = 18
                    band_h = max(2, ss_h // n_bands)
                    for b_i in range(n_bands):
                        if math.sin(t_sec * 17.0 + b_i * 3.7) > (0.35 - 0.55 * chaos):
                            shift_px = int(round(math.sin(t_sec * 29.0 + b_i) * 18.0 * chaos))
                            y_a = b_i * band_h
                            y_b = min(ss_h, y_a + band_h)
                            eye_frame[y_a:y_b] = np.roll(eye_frame[y_a:y_b], shift_px, axis=1)
                # Blend from entropy/alignment tint toward full natural sapphire-blue eye color
                nat_w = 0.25 + 0.75 * focus
                eye_gray = (0.299 * eye_frame[..., 0] + 0.587 * eye_frame[..., 1] + 0.114 * eye_frame[..., 2])[:, :, None] / 255.0
                tinted_eye = eye_gray * primary_col[None, None, :]
                blended_eye = tinted_eye * (1.0 - nat_w) + eye_frame * nat_w
                # Beat-synced brightness & golden-white singularity surge
                eye_gain = (0.55 + 0.55 * focus + 0.35 * pulse) * photo_eye_mask[:, :, None]
                ss_rgb = np.maximum(ss_rgb * (0.65 + 0.35 * chaos), blended_eye * eye_gain)
            elif config.core == "toroid":
                pts_3d, nrms_3d = _sample_toroid_core(
                    t_sec * (0.7 + 0.5 * chaos),
                    t_sec * 1.15,
                    t_sec * 0.45,
                    pulse,
                    chaos,
                    core_noise_dirs,
                )
                part_tags = None

            if config.core == "toroid":
                z_cam = 1.68 - pts_3d[:, 2]
                proj_scale = 1.24 / np.maximum(0.4, z_cam)
                px_core = cx_ss + pts_3d[:, 0] * proj_scale * ss_w * 0.5
                py_core = cy_ss + pts_3d[:, 1] * proj_scale * ss_w * 0.5

                fresnel = np.maximum(0.0, 1.0 - np.abs(nrms_3d[:, 2])) ** 1.4
                core_lum = np.clip(0.50 + 0.75 * fresnel + 0.45 * focus + 0.35 * pulse, 0.25, 1.5)
                core_col = primary_col[None, :] * core_lum[:, None]
                if part_tags is not None:
                    # 0=outer spinning ring (vivid primary), 1=eyelids/iris (bright ice-white), 2=pupil (dark center + glowing rim + glint)
                    lid_mask = part_tags == 1
                    pupil_mask = part_tags == 2
                    lid_tint = _lerp_rgb(primary_col, (255.0, 255.0, 255.0), 0.65)
                    core_col[lid_mask] = lid_tint[None, :] * np.clip(0.65 + 0.55 * focus, 0.3, 1.35)
                    pupil_rim = np.maximum(0.0, 1.0 - np.abs(nrms_3d[pupil_mask, 2])) ** 1.8
                    pupil_lum = np.clip(0.18 + 1.15 * pupil_rim + 0.45 * pulse, 0.15, 1.45)
                    pupil_tint = _lerp_rgb(primary_col, (255.0, 255.0, 255.0), 0.80)
                    core_col[pupil_mask] = pupil_tint[None, :] * pupil_lum[:, None]
                else:
                    n_torus_pts = 54 * 24
                    inner_tint = _lerp_rgb(primary_col, (255.0, 255.0, 255.0), 0.55)
                    core_col[n_torus_pts:] = inner_tint[None, :] * core_lum[n_torus_pts:, None]

                ix_c = np.rint(px_core).astype(np.int32)
                iy_c = np.rint(py_core).astype(np.int32)
                vc = (ix_c >= 0) & (ix_c < ss_w) & (iy_c >= 0) & (iy_c < ss_h)
                if np.any(vc):
                    np.maximum.at(ss_rgb[..., 0], (iy_c[vc], ix_c[vc]), core_col[vc, 0])
                    np.maximum.at(ss_rgb[..., 1], (iy_c[vc], ix_c[vc]), core_col[vc, 1])
                    np.maximum.at(ss_rgb[..., 2], (iy_c[vc], ix_c[vc]), core_col[vc, 2])

            # [SCENE 4] SINGULARITY — single unified golden-white shockwave & 0:19 secondary beat wave
            if t_norm >= drop_t_norm:
                wave_prog = min(1.0, (t_norm - drop_t_norm) / 0.18)
                ring_r = 0.06 + wave_prog * 1.35
                ring_band = np.exp(-((rad_ss - ring_r) ** 2) / 0.0018)
                ring_fade = (1.0 - wave_prog) ** 1.1
                wave_col = np.array([255.0, 232.0, 155.0], dtype=np.float32)
                ss_rgb += wave_col[None, None, :] * (ring_band * ring_fade * 1.35)[:, :, None]

            if t_sec >= 19.0:
                w2_prog = min(1.0, (t_sec - 19.0) / 1.15)
                if w2_prog < 1.0:
                    r2 = 0.06 + w2_prog * 1.25
                    band2 = np.exp(-((rad_ss - r2) ** 2) / 0.0016)
                    fade2 = (1.0 - w2_prog) ** 1.2
                    col2 = np.array([85.0, 235.0, 255.0], dtype=np.float32)
                    ss_rgb += col2[None, None, :] * (band2 * fade2 * 1.25)[:, :, None]

            cell_rgb = ss_rgb.reshape(rows, 2, cols, 2, 3).mean(axis=(1, 3))
            if is_dots and dot_mask is not None:
                cell_rgb_f = np.clip(cell_rgb * 1.15, 0.0, 255.0)[:, :, None, None, :]
                tiles = np.clip(cell_rgb_f * dot_mask[None, None, :, :, None], 0.0, 255.0).astype(np.uint8)
            else:
                grid_lum = 0.299 * cell_rgb[..., 0] + 0.587 * cell_rgb[..., 1] + 0.114 * cell_rgb[..., 2]
                dither_lum = np.clip(grid_lum + (bayer_cell - 0.5) * 14.0, 0.0, 255.0)
                norm = np.clip((dither_lum - 8.0) / 247.0, 0.0, 1.0)
                indices = np.where(
                    dither_lum <= 8.0,
                    0,
                    np.clip(1 + (norm * (n_levels - 1.001)).astype(np.int32), 1, n_levels - 1),
                )
                if pool_bounds is not None:
                    indices = _apply_pool_shimmer(indices, grid_lum, yy_cell, xx_cell, frame_idx, n_levels, pool_bounds)
                if config.detail == "detailed":
                    indices = _apply_edge_chars(indices, grid_lum, edge_base_idx=n_levels)
                cell_rgb_u16 = np.clip(cell_rgb * 1.75, 0.0, 255.0).astype(np.uint16)
                glyph_masks = mask_atlas[indices][:, :, :, :, None].astype(np.uint16)
                # Subtle phosphor aura behind each glyph while preserving dark gaps around the 3D core
                phosphor_bg = (cell_rgb_u16[:, :, None, None, :] * 16) >> 8
                glyph_fg = (glyph_masks * cell_rgb_u16[:, :, None, None, :]) >> 8
                tiles = np.clip(np.maximum(phosphor_bg, glyph_fg), 0, 255).astype(np.uint8)
            rendered_top = tiles.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

            if config.trail > 0.0:
                cur_f = rendered_top.astype(np.float32)
                if trail_buf is None:
                    trail_buf = cur_f
                else:
                    np.maximum(trail_buf * config.trail, cur_f, out=trail_buf)
                rendered_top = np.clip(trail_buf, 0.0, 255.0).astype(np.uint8)
            if config.bloom > 0.0:
                rendered_top = _apply_bloom(rendered_top, config.bloom)

            frame_rgb[:top_h, :, :] = 0
            frame_rgb[pad_y : pad_y + grid_h, pad_x : pad_x + grid_w] = rendered_top

            top_img = Image.fromarray(frame_rgb[:top_h])
            tdraw = ImageDraw.Draw(top_img)
            tdraw.text((84, 86), stage_label, font=hud_font, fill=hud_col)
            brand_w = tdraw.textlength(config.hud_brand, font=hud_font)
            tdraw.text((config.width - brand_w - 84, 86), config.hud_brand, font=hud_font, fill=hud_col)
            tdraw.text((84, top_h - 46), f"entropy {chaos:4.2f}   focus {focus:4.2f}   {config.detail}", font=hud_font, fill=hud_col)
            frame_rgb[:top_h] = np.asarray(top_img, dtype=np.uint8)
            frame_rgb[top_h - 2 : top_h, :] = (36, 48, 58)

            bot_canvas = np.full((bot_h, config.width, 3), (6, 8, 10), dtype=np.uint8)
            sec_len = max(0.01, config.duration / 4.0)
            sec_elapsed = max(0.0, t_sec - sec_idx * sec_len)
            scroll_y = max(0, min(max_scroll, sec_lines[sec_idx] * code_line_h + int(round(sec_elapsed * 2.2 * code_line_h))))
            slice_h = min(visible_code_h, code_strip_arr.shape[0] - scroll_y)
            if slice_h > 0:
                bot_canvas[header_h : header_h + slice_h] = code_strip_arr[scroll_y : scroll_y + slice_h]

            active_row = int((t_norm * 5.0) % max(1, (visible_code_h // code_line_h) - 2)) + 1
            hl_y0 = header_h + active_row * code_line_h
            hl_y1 = min(bot_h, hl_y0 + code_line_h)
            if hl_y0 < bot_h:
                region = bot_canvas[hl_y0:hl_y1].astype(np.int16)
                region = np.clip(region + np.array(hl_bg, dtype=np.int16), 0, 255).astype(np.uint8)
                bot_canvas[hl_y0:hl_y1] = region

            bot_img = Image.fromarray(bot_canvas)
            bdraw = ImageDraw.Draw(bot_img)
            bdraw.text((76, 16), config.code_title, font=code_font, fill=(140, 152, 165))
            if hl_y0 < bot_h:
                bdraw.text((54, hl_y0 + 2), ">", font=code_font, fill=accent_col)
            frame_rgb[top_h:] = np.asarray(bot_img, dtype=np.uint8)

            proc.stdin.write(frame_rgb.tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg error (code {ret}): {stderr_out}")
    except Exception:
        proc.kill()
        raise

    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 9:16 LED/CRT dots Entropy-to-Singularity video.")
    parser.add_argument("--output", type=Path, default=Path("output/shorts/entropy_to_singularity_dots.mp4"))
    parser.add_argument("--cols", type=int, default=0)
    parser.add_argument("--detail", choices=["classic", "detailed", "pools", "dots"], default="dots")
    parser.add_argument("--core", choices=["eye", "toroid", "photo_eye"], default="eye")
    parser.add_argument("--eye-image", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=14.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--audio-start", type=float, default=0.0)
    args = parser.parse_args()

    cfg = NeonTunnelConfig(
        cols=args.cols,
        detail=args.detail,
        core=args.core,
        eye_image=args.eye_image,
        duration=args.duration,
        fps=args.fps,
        audio_path=args.audio,
        audio_start=args.audio_start,
    )
    out = render_neon_tunnel_video(args.output, cfg)
    print(f"Entropy-to-Singularity LED-dots video created: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
