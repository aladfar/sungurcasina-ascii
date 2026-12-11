"""Bake a Mixamo .dae/.fbx/.glb animation into a temporally coherent 3D point-cloud (.npz) using Blender."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np


def _parse_args() -> tuple[Path, Path, int]:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Usage: blender --background --python bake_mixamo_npz.py -- <input> <output.npz> [n_points]")
    args = argv[argv.index("--") + 1 :]
    in_path = Path(args[0]).resolve()
    out_path = Path(args[1]).resolve()
    n_pts = int(args[2]) if len(args) > 2 else 14000
    return in_path, out_path, n_pts


def _group_to_part_id(name: str) -> int:
    """Map Mixamo bone/vertex-group name to semantic limb ID (1..6) for 3D outline separation."""
    n = name.lower()
    if "head" in n or "neck" in n:
        return 1
    if "leftarm" in n or "leftforearm" in n or "lefthand" in n or "leftshoulder" in n:
        return 3
    if "rightarm" in n or "rightforearm" in n or "righthand" in n or "rightshoulder" in n:
        return 4
    if "leftupleg" in n or "leftleg" in n or "leftfoot" in n or "lefttoe" in n:
        return 5
    if "rightupleg" in n or "rightleg" in n or "rightfoot" in n or "righttoe" in n:
        return 6
    return 2  # torso / hips / spine


def main() -> int:
    in_path, out_path, n_pts = _parse_args()

    # Clear default scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    ext = in_path.suffix.lower()
    if ext == ".dae":
        bpy.ops.wm.collada_import(filepath=str(in_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(in_path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(in_path))
    else:
        raise ValueError(f"Unsupported 3D format: {ext}")

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh objects found in imported file.")

    scene = bpy.context.scene
    # Determine animation frame range from actions
    f_start, f_end = scene.frame_start, scene.frame_end
    if bpy.data.actions:
        starts = [int(round(a.frame_range[0])) for a in bpy.data.actions]
        ends = [int(round(a.frame_range[1])) for a in bpy.data.actions]
        f_start = min(starts)
        f_end = max(ends)
    if f_end <= f_start:
        f_end = f_start + 1

    # Evaluate frame 0 to build area-weighted barycentric surface samples (temporally coherent)
    scene.frame_set(f_start)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    rng = np.random.default_rng(7)
    mesh_samples: list[dict[str, object]] = []
    all_areas = []
    temp_data = []

    for obj in meshes:
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        n_tris = len(me.loop_triangles)
        if n_tris == 0:
            ev.to_mesh_clear()
            continue

        verts = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", verts)
        verts = verts.reshape(-1, 3)

        # World-space transform at rest/start
        mat = np.asarray(ev.matrix_world, dtype=np.float64)
        verts_w = (verts @ mat[:3, :3].T) + mat[:3, 3]

        tri_idx = np.empty(n_tris * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tri_idx)
        tri_idx = tri_idx.reshape(-1, 3)

        v0 = verts_w[tri_idx[:, 0]]
        v1 = verts_w[tri_idx[:, 1]]
        v2 = verts_w[tri_idx[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        total_area = float(areas.sum())
        if total_area > 1e-9:
            # Determine dominant limb part_id per vertex from vertex groups
            vg_to_part = {vg.index: _group_to_part_id(vg.name) for vg in obj.vertex_groups}
            v_parts = np.full(len(obj.data.vertices), 2, dtype=np.int32)
            for v in obj.data.vertices:
                if v.groups:
                    best_g = max(v.groups, key=lambda g: g.weight)
                    v_parts[v.index] = vg_to_part.get(best_g.group, 2)
            all_areas.append(total_area)
            temp_data.append((obj.name, tri_idx, areas, v_parts))
        ev.to_mesh_clear()

    sum_area = sum(all_areas)
    for (name, tri_idx, areas, v_parts), area in zip(temp_data, all_areas):
        count = max(50, int(round(n_pts * (area / sum_area))))
        probs = areas / areas.sum()
        chosen = rng.choice(len(tri_idx), size=count, p=probs)
        r1 = np.sqrt(rng.random(count))
        r2 = rng.random(count)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2
        w_mat = np.stack([w0, w1, w2], axis=1).astype(np.float32)
        dom_corner = np.argmax(w_mat, axis=1)
        chosen_tris = tri_idx[chosen]
        sample_parts = v_parts[chosen_tris[np.arange(count), dom_corner]]
        mesh_samples.append(
            {
                "name": name,
                "v_idx": chosen_tris,  # (count, 3)
                "w": w_mat,
                "part_id": sample_parts.astype(np.int32),
            }
        )

    total_sampled = sum(len(s["w"]) for s in mesh_samples)  # type: ignore[arg-type]
    n_frames = f_end - f_start + 1
    out_pts = np.zeros((n_frames, total_sampled, 3), dtype=np.float32)
    out_nrm = np.zeros((n_frames, total_sampled, 3), dtype=np.float32)
    out_parts = np.concatenate([s["part_id"] for s in mesh_samples]).astype(np.int32)  # type: ignore[arg-type]

    for fi, frame in enumerate(range(f_start, f_end + 1)):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        cursor = 0
        for s in mesh_samples:
            obj = bpy.data.objects[s["name"]]  # type: ignore[index]
            ev = obj.evaluated_get(depsgraph)
            me = ev.to_mesh()
            n_v = len(me.vertices)
            co = np.empty(n_v * 3, dtype=np.float32)
            no = np.empty(n_v * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            me.vertices.foreach_get("normal", no)
            co = co.reshape(-1, 3)
            no = no.reshape(-1, 3)

            mat = np.asarray(ev.matrix_world, dtype=np.float32)
            rot = mat[:3, :3]
            co_w = (co @ rot.T) + mat[:3, 3]
            no_w = no @ rot.T

            v_idx = s["v_idx"]  # type: ignore[index]
            w = s["w"][..., None]  # type: ignore[index]
            pts = (co_w[v_idx] * w).sum(axis=1)
            nrm = (no_w[v_idx] * w).sum(axis=1)
            nrm /= np.maximum(1e-6, np.linalg.norm(nrm, axis=1, keepdims=True))

            cnt = len(pts)
            out_pts[fi, cursor : cursor + cnt] = pts
            out_nrm[fi, cursor : cursor + cnt] = nrm
            cursor += cnt
            ev.to_mesh_clear()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        points=out_pts,
        normals=out_nrm,
        part_ids=out_parts,
        fps=np.array(scene.render.fps, dtype=np.int32),
    )
    print(f"BAKED {out_path} shape={out_pts.shape} fps={scene.render.fps} frames={f_start}..{f_end}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
