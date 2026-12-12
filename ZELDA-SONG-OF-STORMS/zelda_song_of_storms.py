"""9:16 60 FPS 3D ASCII Song of Storms: Young Link + Ocarina + Kakariko Village & Storm."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from ascii_3d_raster import (
    AT,
    Ascii3DConfig,
    RasterFrame,
    _map_detail_indices,
    apply_bloom_dual,
    apply_starbursts,
    make_camera,
    raster_3d,
    render_3d_ascii_video,
    rot_x,
    rot_y,
    rot_z,
    smoothstep,
)
from ascii_animator import JIN2_POOLS, _build_glyph_mask_atlas, find_monospace_font
from glb_loader import _node_matrix, _read_accessor, load_glb_point_clouds
from song_of_storms_audio import generate_song_of_storms_audio

ROOT = Path(__file__).resolve().parent
LINK_GLB = ROOT / "assets" / "TLOZ - Ocarina Of Time - REMAKE - Young Link (3D Model) 2.glb"
OCARINA_GLB = ROOT / "assets" / "zelda_ocarina_of_time_-_ocarina_of_time.glb"
WINDMILL_GLB = ROOT / "assets" / "zelda_-_ocarina_of_time_-_kakariko_windmill.glb"
_NEW_MP3_CANDIDATES = sorted((ROOT / "assets" / "music").glob("Song of Storms ocarina notes*.mp3"))
SONG_OF_STORMS_MP3 = (
    _NEW_MP3_CANDIDATES[0]
    if _NEW_MP3_CANDIDATES
    else ROOT / "assets" / "music" / "Playing The Full Song of Storms in Ocarina of Time Remake #zelda #ocarina oftime ina.mp3"
)

# Palette tag indices
(
    T_SHADOW,
    T_GRASS_DARK,
    T_TUNIC_LIT,
    T_SKIN_HAIR,
    T_GOLD,
    T_OCARINA_BLUE,
    T_MILL_STONE,
    T_MILL_WOOD,
    T_NAVI_CYAN,
    T_STORM_RAIN,
    T_LIGHTNING,
    T_CLOUD_NIGHT,
) = range(12)

ZELDA_COLORS: list[tuple[int, int, int]] = [
    (26, 34, 48),     # T_SHADOW (night ambient)
    (22, 82, 42),     # T_GRASS_DARK (Kakariko grass & tunic shadow)
    (74, 224, 92),    # T_TUNIC_LIT (Kokiri green lit)
    (246, 206, 132),  # T_SKIN_HAIR (skin & blonde hair)
    (255, 214, 64),   # T_GOLD (Triforce / lantern / notes)
    (42, 138, 255),   # T_OCARINA_BLUE (Ocarina of Time)
    (118, 128, 152),  # T_MILL_STONE (Kakariko stone & path)
    (148, 104, 68),   # T_MILL_WOOD (windmill blades, fence, wood)
    (140, 244, 255),  # T_NAVI_CYAN (Navi & magic glow)
    (132, 186, 238),  # T_STORM_RAIN (rain streaks)
    (242, 250, 255),  # T_LIGHTNING (lightning / moon)
    (88, 112, 154),    # T_CLOUD_NIGHT (moonlit clouds)
]

LIGHT_DIR = np.array([0.42, 0.74, 0.52], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def _rot_axis_angle(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax /= max(1e-9, float(np.linalg.norm(ax)))
    x, y, z = ax
    c, s = math.cos(angle), math.sin(angle)
    k = 1.0 - c
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = [
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ]
    return m


def _classify_link_tags(colors: np.ndarray) -> np.ndarray:
    """Map sampled RGB texture colors of Young Link to Zelda palette tags."""
    r, g, b = colors[:, 0], colors[:, 1], colors[:, 2]
    tags = np.full(len(colors), T_GRASS_DARK, dtype=np.int32)
    is_green = (g > r * 1.08) & (g > b * 1.12) & (g > 38)
    is_skin_hair = (r > 130) & (g > 85) & (r >= b * 1.15) & (~is_green)
    is_wood_leather = (r > 60) & (r < 145) & (g < 105) & (b < 80) & (~is_green)
    is_dark = (r + g + b) < 95
    tags[is_wood_leather] = T_MILL_WOOD
    tags[is_skin_hair] = T_SKIN_HAIR
    tags[is_green] = T_TUNIC_LIT
    tags[is_dark] = T_SHADOW
    return tags


class SkinnedYoungLink:
    """Pure-NumPy Linear Blend Skinning rig for Young Link GLB."""

    def __init__(self, glb_path: Path) -> None:
        data = glb_path.read_bytes()
        clen, _ = struct.unpack("<2I", data[12:20])
        gltf = json.loads(data[20 : 20 + clen].decode("utf-8"))
        blen, _ = struct.unpack("<2I", data[20 + clen : 28 + clen])
        bin_buf = data[28 + clen : 28 + clen + blen]

        nodes = gltf["nodes"]
        n_nodes = len(nodes)
        self.parent_of = [-1] * n_nodes
        for ni, nd in enumerate(nodes):
            for ch in nd.get("children", []):
                self.parent_of[ch] = ni

        self.local_bind = [_node_matrix(nd) for nd in nodes]
        self.world_bind = [np.eye(4, dtype=np.float64) for _ in range(n_nodes)]
        computed = [False] * n_nodes

        def _get_wb(idx: int) -> np.ndarray:
            if not computed[idx]:
                p = self.parent_of[idx]
                self.world_bind[idx] = (_get_wb(p) @ self.local_bind[idx]) if p != -1 else self.local_bind[idx].copy()
                computed[idx] = True
            return self.world_bind[idx]

        for i in range(n_nodes):
            _get_wb(i)

        skin = gltf["skins"][0]
        ibm = _read_accessor(gltf, bin_buf, skin["inverseBindMatrices"]).reshape(-1, 4, 4)
        self.ibm = np.transpose(ibm, (0, 2, 1)).astype(np.float64)
        self.joint_nodes: list[int] = skin["joints"]
        self.name_to_node: dict[str, int] = {nodes[ni].get("name", ""): ni for ni in self.joint_nodes}
        self.n_nodes = n_nodes

        mesh_to_node: dict[int, int] = {}
        for ni, nd in enumerate(nodes):
            if "mesh" in nd:
                mesh_to_node[nd["mesh"]] = ni

        meshes = load_glb_point_clouds(glb_path, default_samples=2600, seed=7)
        pts_list, nrm_list, col_list, j_list, w_list = [], [], [], [], []
        for mi, m in enumerate(meshes):
            ni = mesh_to_node.get(mi, -1)
            if ni >= 0:
                inv_wb = np.linalg.inv(self.world_bind[ni])
                p_h = np.concatenate([m.points, np.ones((len(m.points), 1), dtype=np.float64)], axis=1)
                p_loc = (inv_wb @ p_h.T).T[:, :3]
                n_loc = (inv_wb[:3, :3] @ m.normals.T).T
                n_loc /= np.maximum(1e-8, np.linalg.norm(n_loc, axis=1, keepdims=True))
            else:
                p_loc, n_loc = m.points, m.normals
            pts_list.append(p_loc)
            nrm_list.append(n_loc)
            col_list.append(m.colors)
            j_list.append(m.joints)
            w_list.append(m.weights)

        self.pts = np.vstack(pts_list).astype(np.float64)
        self.nrm = np.vstack(nrm_list).astype(np.float64)
        cols = np.vstack(col_list).astype(np.float32)
        self.tags = _classify_link_tags(cols)
        self.joints = np.vstack(j_list).astype(np.int32)
        self.weights = np.vstack(w_list).astype(np.float64)
        wsum = np.maximum(1e-8, self.weights.sum(axis=1, keepdims=True))
        self.weights /= wsum

    def _world_pivot_rot(self, node_name: str, axis: tuple[float, float, float], angle: float) -> np.ndarray:
        ni = self.name_to_node[node_name]
        wb = self.world_bind[ni]
        piv = wb[:3, 3]
        t_to = np.eye(4, dtype=np.float64)
        t_to[:3, 3] = piv
        t_back = np.eye(4, dtype=np.float64)
        t_back[:3, 3] = -piv
        r_w = t_to @ _rot_axis_angle(axis, angle) @ t_back
        return np.linalg.inv(wb) @ r_w @ wb

    def pose(self, t_sec: float, storm_lvl: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return posed points, normals, mouth_pos, and right_wrist_pos (height ~1.48)."""
        # Natural 2-stage staggered arm motion (no robotic sync):
        # Stage 1: elbows bend first; Stage 2: shoulders lift; arrives at mouth right at t=1.5s
        r_elb_u = float(smoothstep((t_sec - 0.10) / 0.78))
        r_arm_u = float(smoothstep((t_sec - 0.35) / 1.08))
        l_elb_u = float(smoothstep((t_sec - 0.20) / 0.80))
        l_arm_u = float(smoothstep((t_sec - 0.44) / 1.04))
        head_u = float(smoothstep((t_sec - 0.55) / 0.92))
        play_on = float(smoothstep((t_sec - 1.50) / 0.40))
        beat = math.sin((t_sec - 1.50) * 4.2) * play_on
        sway = math.sin(t_sec * 1.9) * (0.03 + 0.04 * storm_lvl)

        overrides: dict[int, np.ndarray] = {}

        def _add_rot(name: str, axis: tuple[float, float, float], ang: float) -> None:
            ni = self.name_to_node.get(name, -1)
            if ni < 0 or abs(ang) < 1e-6:
                return
            d = self._world_pivot_rot(name, axis, ang)
            overrides[ni] = overrides[ni] @ d if ni in overrides else d

        # Gentle torso & head rhythm while playing Ocarina
        _add_rot("Spine", (1, 0, 0), 0.05 * head_u + 0.03 * beat)
        _add_rot("Spine", (0, 0, 1), sway)
        _add_rot("Head", (1, 0, 0), 0.11 * head_u + 0.05 * beat)
        _add_rot("Head", (0, 1, 0), 0.06 * math.sin(t_sec * 1.3) * play_on)

        # Left arm (follows slightly behind Right hand)
        _add_rot("Left arm", (0, 0, 1), -0.68 * (1.0 - l_arm_u))
        _add_rot("Left arm", (0, 1, 0), -0.40 * l_arm_u)
        _add_rot("Left arm", (1, 0, 0), -0.18 * (1.0 - l_arm_u) - 1.15 * l_arm_u)
        _add_rot("Left elbow", (0, 1, 0), -1.05 * l_elb_u)
        _add_rot("Left elbow", (1, 0, 0), -0.22 * (1.0 - l_elb_u) - 1.05 * l_elb_u + 0.04 * beat)

        # Right arm (leads with the Ocarina)
        _add_rot("Right arm", (0, 0, 1), 0.68 * (1.0 - r_arm_u))
        _add_rot("Right arm", (0, 1, 0), 0.40 * r_arm_u)
        _add_rot("Right arm", (1, 0, 0), -0.26 * (1.0 - r_arm_u) - 1.15 * r_arm_u)
        _add_rot("Right elbow", (0, 1, 0), 1.05 * r_elb_u)
        _add_rot("Right elbow", (1, 0, 0), -0.35 * (1.0 - r_elb_u) - 1.05 * r_elb_u - 0.04 * beat)

        world_pose = [np.eye(4, dtype=np.float64) for _ in range(self.n_nodes)]
        done = [False] * self.n_nodes

        def _eval_wp(idx: int) -> np.ndarray:
            if not done[idx]:
                loc = self.local_bind[idx]
                if idx in overrides:
                    loc = loc @ overrides[idx]
                p = self.parent_of[idx]
                world_pose[idx] = (_eval_wp(p) @ loc) if p != -1 else loc
                done[idx] = True
            return world_pose[idx]

        skin_mats = np.empty((len(self.joint_nodes), 4, 4), dtype=np.float64)
        for ji, ni in enumerate(self.joint_nodes):
            skin_mats[ji] = _eval_wp(ni) @ self.ibm[ji]

        m0 = skin_mats[self.joints[:, 0]] * self.weights[:, 0, None, None]
        m1 = skin_mats[self.joints[:, 1]] * self.weights[:, 1, None, None]
        m2 = skin_mats[self.joints[:, 2]] * self.weights[:, 2, None, None]
        m3 = skin_mats[self.joints[:, 3]] * self.weights[:, 3, None, None]
        m_blend = m0 + m1 + m2 + m3

        pts_h = np.concatenate([self.pts, np.ones((len(self.pts), 1), dtype=np.float64)], axis=1)
        p_out = np.einsum("nij,nj->ni", m_blend[:, :3, :], pts_h)
        n_out = np.einsum("nij,nj->ni", m_blend[:, :3, :3], self.nrm)
        n_out /= np.maximum(1e-8, np.linalg.norm(n_out, axis=1, keepdims=True))

        scale = 1.48 / 16.0
        p_out *= scale

        head_ni = self.name_to_node["Head"]
        rw_ni = self.name_to_node["Right wrist"]
        lw_ni = self.name_to_node["Left wrist"]
        head_wp = _eval_wp(head_ni)
        mouth_local = head_wp @ np.array([0.0, -0.35, 1.55, 1.0], dtype=np.float64)
        mouth_pos = mouth_local[:3] * scale
        wrist_mid = 0.5 * (_eval_wp(rw_ni)[:3, 3] + _eval_wp(lw_ni)[:3, 3]) * scale
        right_hand = _eval_wp(rw_ni)[:3, 3] * scale
        oca_anchor = (1.0 - r_arm_u) * right_hand + r_arm_u * (0.65 * mouth_pos + 0.35 * wrist_mid)
        return p_out, n_out, oca_anchor, mouth_pos


def _load_ocarina() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Ocarina centered at its mouthpiece/grip and oriented horizontally."""
    meshes = load_glb_point_clouds(OCARINA_GLB, default_samples=1000, seed=19)
    pts_list, nrm_list, tag_list = [], [], []
    for m in meshes:
        pts_list.append(m.points)
        nrm_list.append(m.normals)
        nm = m.name.lower()
        if "triforce" in nm:
            tag_list.append(np.full(len(m.points), T_GOLD, dtype=np.int32))
        elif "badge" in nm:
            tag_list.append(np.full(len(m.points), T_NAVI_CYAN, dtype=np.int32))
        elif "innter" in nm or "inner" in nm:
            tag_list.append(np.full(len(m.points), T_SHADOW, dtype=np.int32))
        else:
            tag_list.append(np.full(len(m.points), T_OCARINA_BLUE, dtype=np.int32))
    pts = np.vstack(pts_list).astype(np.float64)
    nrm = np.vstack(nrm_list).astype(np.float64)
    pts -= pts.mean(axis=0)
    pts *= 0.00068
    # Orient flat/horizontal like a transverse ocarina held across the mouth
    pts = rot_x(pts, math.radians(-18.0))
    nrm = rot_x(nrm, math.radians(-18.0))
    pts = rot_z(pts, math.radians(-12.0))
    nrm = rot_z(nrm, math.radians(-12.0))
    tags = np.concatenate(tag_list)
    return pts, nrm, tags


def _load_windmill() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Kakariko Windmill body and separate spinning wing blades."""
    meshes = load_glb_point_clouds(WINDMILL_GLB, default_samples=900, seed=31)
    b_pts, b_nrm, b_tag = [], [], []
    w_pts, w_nrm, w_tag = [], [], []
    for m in meshes:
        nm = m.name.lower()
        is_wing = "wingcross" in nm
        if "wood" in nm or "door" in nm or "support" in nm or "edges" in nm:
            tg = T_MILL_WOOD
        elif "fabric" in nm:
            tg = T_TUNIC_LIT
        elif "glas" in nm:
            tg = T_GOLD
        else:
            tg = T_MILL_STONE
        arr_t = np.full(len(m.points), tg, dtype=np.int32)
        if is_wing:
            w_pts.append(m.points)
            w_nrm.append(m.normals)
            w_tag.append(arr_t)
        else:
            b_pts.append(m.points)
            b_nrm.append(m.normals)
            b_tag.append(arr_t)

    scale = 0.085
    bp = np.vstack(b_pts).astype(np.float64) * scale
    bn = np.vstack(b_nrm).astype(np.float64)
    bt = np.concatenate(b_tag)

    wp = np.vstack(w_pts).astype(np.float64) * scale
    wn = np.vstack(w_nrm).astype(np.float64)
    wt = np.concatenate(w_tag)
    hub = wp.mean(axis=0)
    return bp, bn, bt, wp, wn, wt, hub


def _make_kakariko_terrain(n_pts: int = 18000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Kakariko Village: canyon cliffs, Death Mountain, village houses, pine tree, tower, and path."""
    rng = np.random.default_rng(77)
    x = rng.uniform(-3.6, 3.6, n_pts)
    z = rng.uniform(-3.8, 1.8, n_pts)
    hill = 0.14 * np.exp(-((x + 1.1) ** 2 + (z + 1.8) ** 2) / 3.2) + 0.03 * np.sin(x * 1.4) * np.cos(z * 1.2)
    y = hill - 0.02
    pts = np.stack([x, y, z], axis=1)

    nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float64), (n_pts, 1))
    nrm[:, 0] = -0.15 * np.sin(x * 1.4)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

    path_center = -0.35 * (0.4 - z) + 0.20 * np.sin(z * 1.1)
    on_path = np.abs(x - path_center) < 0.46
    tags = np.where(on_path, T_MILL_STONE, T_GRASS_DARK).astype(np.int32)

    parts_p, parts_n, parts_t = [pts], [nrm], [tags]

    def _add_box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, n: int, tag: int, nvec=(0.0, 0.3, 0.95)) -> None:
        bp = np.column_stack([
            rng.uniform(cx - sx * 0.5, cx + sx * 0.5, n),
            rng.uniform(cy - sy * 0.5, cy + sy * 0.5, n),
            rng.uniform(cz - sz * 0.5, cz + sz * 0.5, n),
        ])
        parts_p.append(bp)
        nv = np.asarray(nvec, dtype=np.float64)
        nv /= np.linalg.norm(nv)
        parts_n.append(np.tile(nv, (n, 1)))
        parts_t.append(np.full(n, tag, dtype=np.int32))

    # 1) Left & Right framing canyon rock cliffs (as in Kakariko Village reference)
    for side in (-1.0, 1.0):
        n_c = 1400
        cz = rng.uniform(-1.5, 1.3, n_c)
        cy = rng.uniform(0.0, 1.55, n_c)
        cx = side * (1.85 - 0.25 * (1.55 - cy) + 0.14 * np.sin(cy * 4.5 + cz * 3.0)) + rng.normal(0.0, 0.08, n_c)
        parts_p.append(np.stack([cx, cy, cz], axis=1))
        parts_n.append(np.tile([-side * 0.85, 0.25, 0.45], (n_c, 1)))
        parts_t.append(np.full(n_c, T_MILL_STONE, dtype=np.int32))

    # 2) Distant Death Mountain peak behind left-center village
    n_m = 2200
    mx = rng.uniform(-2.8, 0.8, n_m)
    mz = rng.uniform(-4.4, -3.1, n_m)
    peak = 1.65 * np.exp(-((mx + 1.35) ** 2) / 1.45) + 0.25 * np.sin(mx * 5.0) * np.cos(mz * 3.0)
    my = rng.uniform(0.0, 1.0, n_m) * np.maximum(0.2, peak)
    parts_p.append(np.stack([mx, my, mz], axis=1))
    parts_n.append(np.tile([0.2, 0.4, 0.9], (n_m, 1)))
    parts_t.append(np.full(n_m, T_MILL_STONE, dtype=np.int32))

    # 3) Kakariko Village wooden house + roof + warm glowing windows (left-midground)
    _add_box(-0.72, 0.34, -1.95, 0.95, 0.58, 0.65, 650, T_MILL_WOOD)
    _add_box(-0.72, 0.68, -1.95, 1.12, 0.16, 0.78, 320, T_MILL_STONE)
    # Glowing house windows
    _add_box(-0.88, 0.38, -1.61, 0.14, 0.14, 0.04, 65, T_GOLD)
    _add_box(-0.56, 0.38, -1.61, 0.14, 0.14, 0.04, 65, T_GOLD)

    # 4) Kakariko Lookout Tower scaffold (left of windmill)
    for tx in (-1.22, -1.02):
        _add_box(tx, 0.72, -2.35, 0.05, 1.35, 0.05, 110, T_MILL_WOOD)
    _add_box(-1.12, 1.28, -2.35, 0.30, 0.10, 0.26, 90, T_MILL_WOOD)
    _add_box(-1.12, 1.38, -2.35, 0.08, 0.08, 0.08, 45, T_GOLD)  # tower beacon

    # 5) Central Kakariko Pine Tree (between house and windmill)
    _add_box(-0.18, 0.45, -1.75, 0.08, 0.95, 0.08, 130, T_MILL_WOOD)
    for layer_y, rad in [(0.52, 0.32), (0.76, 0.26), (0.98, 0.20), (1.16, 0.13)]:
        n_pine = 180
        ang = rng.uniform(0.0, 2.0 * math.pi, n_pine)
        rr = rng.uniform(0.0, rad, n_pine)
        parts_p.append(np.column_stack([-0.18 + rr * np.cos(ang), rng.uniform(layer_y - 0.08, layer_y + 0.12, n_pine), -1.75 + rr * np.sin(ang)]))
        parts_n.append(np.tile([0.0, 0.5, 0.86], (n_pine, 1)))
        parts_t.append(np.full(n_pine, T_TUNIC_LIT, dtype=np.int32))

    # 6) Wooden lantern post & warm hanging lantern near path
    _add_box(0.08, 0.36, -1.05, 0.06, 0.72, 0.06, 80, T_MILL_WOOD)
    _add_box(0.02, 0.68, -1.05, 0.20, 0.05, 0.05, 40, T_MILL_WOOD)
    _add_box(-0.05, 0.58, -1.05, 0.09, 0.11, 0.09, 95, T_GOLD)

    all_p = np.vstack(parts_p)
    all_n = np.vstack(parts_n)
    all_t = np.concatenate(parts_t)
    return all_p, all_n, all_t


def _draw_sky_and_clouds(rf: RasterFrame, t_sec: float, storm_lvl: float, flash: float) -> None:
    """Draw bright crescent moon and moonlit clouds (visible even without lightning)."""
    vis = max(0.55, 1.0 - storm_lvl * 0.35) + 0.35 * flash
    mc_r, mc_c = int(rf.rows * 0.14), int(rf.cols * 0.78)
    for dr in range(-5, 6):
        for dc in range(-9, 10):
            rr, cc = mc_r + dr, mc_c + dc
            if 0 <= rr < rf.rows and 0 <= cc < rf.cols:
                d1 = (dr / 4.5) ** 2 + (dc / 8.0) ** 2
                d2 = ((dr + 0.8) / 4.0) ** 2 + ((dc - 2.6) / 7.0) ** 2
                if d1 <= 1.0 and d2 > 0.82 and rf.lum[rr, cc] < 0.25:
                    rf.char[rr, cc] = AT["0" if d1 < 0.7 else "("]
                    rf.lum[rr, cc] = min(1.25, 0.96 * vis)
                    rf.tag[rr, cc] = T_LIGHTNING

    # Rolling cloud bank always clearly lit by moonlight, boosted further by lightning
    cloud_density = 0.52 + 0.48 * float(smoothstep((t_sec - 3.6) / 7.2))
    max_r = int(rf.rows * 0.38)
    for r in range(0, max_r):
        falloff = 1.0 - (r / max_r) ** 1.35
        for c in range(0, rf.cols):
            if rf.lum[r, c] > 0.30:
                continue
            w = (
                0.5
                + 0.3 * math.sin(c * 0.085 - t_sec * (0.45 + 0.9 * storm_lvl) + r * 0.35)
                + 0.2 * math.cos(c * 0.17 + t_sec * 0.3 - r * 0.5)
            )
            if w * falloff * cloud_density > 0.26:
                dist_moon = math.hypot((r - mc_r) / 14.0, (c - mc_c) / 26.0)
                moon_halo = max(0.0, 1.0 - dist_moon) * 0.32
                base_c = (0.30 + 0.22 * w + moon_halo) * falloff
                lit_c = base_c + (0.62 * flash * (0.4 + 0.6 * w)) * falloff
                rf.char[r, c] = AT["~" if (w < 0.66 and flash < 0.25) else ("#" if flash > 0.25 else ":")]
                rf.lum[r, c] = min(1.18, lit_c)
                rf.tag[r, c] = T_LIGHTNING if (flash > 0.22 and w > 0.56) else T_CLOUD_NIGHT


def _draw_lightning_bolt(rf: RasterFrame, rng: np.random.Generator, col0: int, intensity: float) -> None:
    """Draw a jagged branching lightning bolt in the stormy sky."""
    if intensity <= 0.08:
        return
    c = float(col0)
    max_row = int(rf.rows * 0.54)
    for r in range(0, max_row):
        c += float(rng.uniform(-2.1, 2.1))
        ci = int(round(c))
        if 1 <= ci < rf.cols - 1:
            rf.char[r, ci] = AT["/" if rng.random() < 0.5 else "\\"]
            rf.lum[r, ci] = min(1.3, intensity * 1.25)
            rf.tag[r, ci] = T_LIGHTNING
            if rng.random() < 0.22 and r > 4:
                bc = ci
                for br in range(r, min(max_row, r + 9)):
                    bc += 1 if (r % 2 == 0) else -1
                    if 0 <= bc < rf.cols:
                        rf.char[br, bc] = AT["*"] if br == r else AT["|"]
                        rf.lum[br, bc] = intensity * 0.85
                        rf.tag[br, bc] = T_LIGHTNING


def _draw_notes_and_rain(
    rf: RasterFrame,
    t_sec: float,
    storm_lvl: float,
    flash: float,
    rng: np.random.Generator,
) -> None:
    """Overlay floating Ocarina notes, Navi fairy glow, and progressive rain."""
    # 1) Navi fairy orbiting Link
    nx = int(rf.cols * (0.64 + 0.13 * math.sin(t_sec * 1.7)))
    ny = int(rf.rows * (0.28 + 0.07 * math.sin(t_sec * 3.0)))
    if 1 <= ny < rf.rows - 1 and 1 <= nx < rf.cols - 1:
        rf.char[ny, nx] = AT["*"]
        rf.lum[ny, nx] = 1.25
        rf.tag[ny, nx] = T_NAVI_CYAN
        rf.sparkle[ny, nx] = True

    # 2) Rising glowing musical symbols from Ocarina (synced to 1.5s audio start)
    if t_sec >= 1.50:
        n_notes = 12
        for k in range(n_notes):
            phase = ((t_sec - 1.50) * 0.62 + k / n_notes) % 1.0
            row = int(rf.rows * (0.44 - 0.34 * phase))
            col = int(rf.cols * (0.54 + 0.12 * math.sin(phase * 7.0 + k * 1.3)))
            if 1 <= row < rf.rows - 1 and 2 <= col < rf.cols - 2:
                lum = math.sin(phase * math.pi) * 1.15
                if lum > rf.lum[row, col]:
                    rf.char[row, col] = AT["~" if k % 2 == 0 else "^"]
                    rf.lum[row, col] = lum
                    rf.tag[row, col] = T_GOLD if k % 3 != 0 else T_NAVI_CYAN
                    if phase < 0.4:
                        rf.sparkle[row, col] = True

    # 3) Very gradual rain build-up: light drizzle at 5.8s -> heavy storm by 12.0s
    rain_lvl = float(smoothstep((t_sec - 5.8) / 6.2))
    if rain_lvl > 0.02:
        n_drops = int(360 * (rain_lvl ** 1.35))
        for _ in range(n_drops):
            rr = int(rng.integers(0, rf.rows))
            cc = int(rng.integers(0, rf.cols))
            if rf.lum[rr, cc] < 0.36:
                rf.char[rr, cc] = AT["/"]
                rf.lum[rr, cc] = (0.28 + 0.48 * rng.random()) * (0.35 + 0.65 * rain_lvl) + 0.25 * flash
                rf.tag[rr, cc] = T_LIGHTNING if flash > 0.35 else T_STORM_RAIN


def _scene_setup() -> dict[str, object]:
    link = SkinnedYoungLink(LINK_GLB)
    oca_p, oca_n, oca_t = _load_ocarina()
    wm_bp, wm_bn, wm_bt, wm_wp, wm_wn, wm_wt, wm_hub = _load_windmill()
    ter_p, ter_n, ter_t = _make_kakariko_terrain()
    return {
        "link": link,
        "oca": (oca_p, oca_n, oca_t),
        "wm_body": (wm_bp, wm_bn, wm_bt),
        "wm_wing": (wm_wp, wm_wn, wm_wt, wm_hub),
        "terrain": (ter_p, ter_n, ter_t),
    }


def make_frame_fn(scene: dict[str, object], t_storm: float = 9.2):
    """Build the 60 FPS frame callback for Song of Storms."""
    link: SkinnedYoungLink = scene["link"]  # type: ignore[assignment]
    oca_p, oca_n, oca_t = scene["oca"]  # type: ignore[tuple-unpack]
    wm_bp, wm_bn, wm_bt = scene["wm_body"]  # type: ignore[tuple-unpack]
    wm_wp, wm_wn, wm_wt, wm_hub = scene["wm_wing"]  # type: ignore[tuple-unpack]
    ter_p, ter_n, ter_t = scene["terrain"]  # type: ignore[tuple-unpack]
    rng = np.random.default_rng(2026)

    def _frame(t_sec: float, cols: int, rows: int, aspect: float) -> tuple[RasterFrame, tuple[str, str]]:
        # Gradual 6.2-second weather shift from calm moonlit night -> storm
        storm_lvl = float(smoothstep((t_sec - 5.5) / 6.2))
        flash = 0.0
        bolt_col = int(cols * 0.28)
        for t_hit, b_c, strength in [(9.20, 0.24, 0.45), (12.00, 0.72, 0.80), (14.30, 0.36, 1.0)]:
            if t_sec >= t_hit:
                dt = t_sec - t_hit
                val = strength * math.exp(-dt * 4.2) * (0.75 + 0.25 * math.sin(dt * 42.0))
                if val > flash:
                    flash = val
                    bolt_col = int(cols * b_c)

        # 1) Pose Link + compute hand-locked Ocarina anchor
        lp, ln, oca_anchor, _ = link.pose(t_sec, storm_lvl)
        link_yaw = -0.26 + 0.04 * math.sin(t_sec * 0.45)
        link_off = np.array([0.42, 0.0, 0.35], dtype=np.float64)

        lp = rot_y(lp, link_yaw) + link_off
        ln = rot_y(ln, link_yaw)

        # 2) Transform Ocarina with exact Link yaw & anchor (never misaligned!)
        raise_u = float(smoothstep((t_sec - 0.35) / 1.55))
        op = rot_y(oca_p, (1.0 - raise_u) * 0.6)
        on = rot_y(oca_n, (1.0 - raise_u) * 0.6)
        anchor_world = rot_y(oca_anchor[None, :], link_yaw)[0] + link_off
        op = rot_y(op, link_yaw) + anchor_world
        on = rot_y(on, link_yaw)

        # 3) Windmill (background left) with spinning blades
        spin_ang = t_sec * (0.65 + 1.85 * storm_lvl)
        w_rel = wm_wp - wm_hub
        c, s = math.cos(spin_ang), math.sin(spin_ang)
        w_rot = np.stack([c * w_rel[:, 0] - s * w_rel[:, 1], s * w_rel[:, 0] + c * w_rel[:, 1], w_rel[:, 2]], axis=1)
        w_rot += wm_hub
        wn_rot = np.stack([c * wm_wn[:, 0] - s * wm_wn[:, 1], s * wm_wn[:, 0] + c * wm_wn[:, 1], wm_wn[:, 2]], axis=1)

        mill_p = np.vstack([wm_bp, w_rot])
        mill_n = np.vstack([wm_bn, wn_rot])
        mill_t = np.concatenate([wm_bt, wm_wt])
        mill_p = rot_y(mill_p, 0.38)
        mill_n = rot_y(mill_n, 0.38)
        mill_p[:, 0] -= 1.15
        mill_p[:, 1] -= 0.02
        mill_p[:, 2] -= 1.85

        all_p = np.vstack([ter_p, mill_p, lp, op])
        all_n = np.vstack([ter_n, mill_n, ln, on])
        all_t = np.concatenate([ter_t, mill_t, link.tags, oca_t])
        all_parts = np.concatenate([
            np.zeros(len(ter_p), dtype=np.int32),
            np.ones(len(mill_p), dtype=np.int32),
            np.full(len(lp), 2, dtype=np.int32),
            np.full(len(op), 3, dtype=np.int32),
        ])

        # Smooth camera push-in during melody + subtle thunder shake
        cam_zoom = float(smoothstep(t_sec / 6.5))
        cam_z = 3.45 - 0.38 * cam_zoom
        shake_x = 0.025 * flash * math.sin(t_sec * 55.0)
        shake_y = 0.025 * flash * math.cos(t_sec * 47.0)
        cam = make_camera((0.02 + shake_x, 0.96 + shake_y, cam_z), (-0.06, 0.82, -0.15))
        _, _, _, vdir = cam(all_p)

        ndotl = np.clip(all_n @ LIGHT_DIR, 0.0, 1.0)
        rim = np.power(np.clip(1.0 - np.abs(np.sum(all_n * vdir, axis=1)), 0.0, 1.0), 2.2)
        lum = 0.24 + 0.78 * ndotl + 0.42 * rim + 0.52 * flash

        rf = raster_3d(
            t_sec,
            cols,
            rows,
            aspect,
            all_p,
            lum,
            all_t,
            all_parts,
            cam,
            fov=2.10,
            glint_tags=(T_GOLD, T_OCARINA_BLUE),
        )
        _draw_sky_and_clouds(rf, t_sec, storm_lvl, flash)
        _draw_lightning_bolt(rf, rng, bolt_col, flash)
        _draw_notes_and_rain(rf, t_sec, storm_lvl, flash, rng)
        apply_starbursts(rf, t_sec, T_NAVI_CYAN, count=5, base=3, swing=4)

        phase_name = "STORM_ACTIVE" if t_sec >= t_storm else ("SONG_OF_STORMS" if t_sec >= 1.50 else "KAKARIKO_NIGHT")
        top_hud = f"Zelda: OoT  //  {phase_name}"
        bot_hud = f"letters {rf.count:05,d}   t {t_sec:05.2f}s"
        return rf, (top_hud, bot_hud)

    return _frame


def render_preview_png(out_png: Path, t_sec: float = 7.0, detail: str = "pools") -> Path:
    """Render a single quick 1080x1152 top-panel preview PNG for rapid inspection."""
    scene = _scene_setup()
    frame_fn = make_frame_fn(scene)
    cols, rows = 160, 96
    aspect = (1080 / cols) / (1152 / rows)
    rf, _ = frame_fn(t_sec, cols, rows, aspect)
    bayer = np.tile(np.array([[0, 4], [6, 2], [1, 5], [7, 3]], dtype=np.float32) / 8.0, (24, 80))
    idx = _map_detail_indices(rf, detail, bayer)
    font = find_monospace_font(ROOT, 12)
    mask_atlas = _build_glyph_mask_atlas(" .,:~+*^01|/\\-_#()x" + "".join(JIN2_POOLS), font, 6, 12)
    pal = np.array(ZELDA_COLORS, dtype=np.float32)
    cell_rgb = pal[np.clip(rf.tag, 0, len(pal) - 1)] * np.clip(rf.lum, 0.0, 1.3)[..., None]
    tiles = ((mask_atlas[idx][..., None].astype(np.uint16) * np.clip(cell_rgb, 0, 255).astype(np.uint16)[:, :, None, None, :]) >> 8).astype(np.uint8)
    img = tiles.transpose(0, 2, 1, 3, 4).reshape(rows * 12, cols * 6, 3)
    img = apply_bloom_dual(img, strength=0.58)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out_png)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 9:16 60 FPS ASCII Song of Storms video.")
    parser.add_argument("--detail", default="pools", choices=("pools", "detailed", "classic", "braille", "dots"))
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--preview-t", type=float, default=None, help="Render single PNG preview at time t.")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "shorts" / "zelda_song_of_storms.mp4")
    args = parser.parse_args()

    if args.preview_t is not None:
        p = render_preview_png(ROOT / "output" / "shorts" / "zelda_preview.png", t_sec=args.preview_t, detail=args.detail)
        print(f"Preview saved: {p}")
        return

    delayed_wav = ROOT / "output" / "shorts" / "song_of_storms_delayed.wav"
    audio_src = delayed_wav if delayed_wav.exists() else SONG_OF_STORMS_MP3
    if not audio_src.exists():
        audio_src = ROOT / "output" / "shorts" / "song_of_storms_audio.wav"
        generate_song_of_storms_audio(audio_src, duration=args.duration, t_storm=9.2)

    scene = _scene_setup()
    cfg = Ascii3DConfig(
        height=1152,
        top_ratio=1.0,
        split_screen=False,
        duration=args.duration,
        fps=args.fps,
        detail=args.detail,
        trail=0.28,
        bloom=0.58,
        code_title="zelda_song_of_storms.py",
        tag_colors=ZELDA_COLORS,
    )
    out = render_3d_ascii_video(
        frame_fn=make_frame_fn(scene),
        output_video=args.output,
        config=cfg,
        project_root=ROOT,
        audio_path=audio_src,
    )
    print(f"Video saved: {out}")


if __name__ == "__main__":
    main()
