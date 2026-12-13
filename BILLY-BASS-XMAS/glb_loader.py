"""Pure-NumPy/PIL GLB (glTF 2.0) triangle surface point-cloud sampler with textures."""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class SampledMesh:
    """Sampled 3D surface points, normals, RGB colors, and optional skin weights."""

    name: str
    points: np.ndarray    # (N, 3) float64
    normals: np.ndarray   # (N, 3) float64
    colors: np.ndarray    # (N, 3) float32 in [0..255]
    joints: np.ndarray | None   # (N, 4) int32 or None
    weights: np.ndarray | None  # (N, 4) float32 or None


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    mat = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s = node["scale"]
        mat = mat @ np.diag([s[0], s[1], s[2], 1.0])
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        mat = rot @ mat
    if "translation" in node:
        tr = np.eye(4, dtype=np.float64)
        tr[:3, 3] = node["translation"]
        mat = tr @ mat
    return mat


def _read_accessor(gltf: dict, bin_buf: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    cnt = acc["count"]
    tmap = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    cmap = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    dt = cmap[acc["componentType"]]
    ncomp = tmap[acc["type"]]
    item_sz = ncomp * np.dtype(dt).itemsize
    stride = bv.get("byteStride", 0)
    if stride and stride != item_sz:
        raw = np.frombuffer(bin_buf[off : off + cnt * stride], dtype=np.uint8).reshape(cnt, stride)
        arr = np.frombuffer(raw[:, :item_sz].tobytes(), dtype=dt)
    else:
        arr = np.frombuffer(bin_buf, dtype=dt, count=cnt * ncomp, offset=off)
    return arr.reshape(cnt, ncomp).copy() if ncomp > 1 else arr.copy()


def _load_glb_textures(gltf: dict, bin_buf: bytes) -> list[np.ndarray]:
    images: list[np.ndarray] = []
    for img_def in gltf.get("images", []):
        if "bufferView" in img_def:
            bv = gltf["bufferViews"][img_def["bufferView"]]
            off = bv.get("byteOffset", 0)
            raw = bin_buf[off : off + bv["byteLength"]]
            with Image.open(io.BytesIO(raw)) as im:
                images.append(np.asarray(im.convert("RGB"), dtype=np.float32))
    return images


def load_glb_point_clouds(
    glb_path: Path,
    samples_per_mesh: dict[str, int] | None = None,
    default_samples: int = 4000,
    seed: int = 42,
) -> list[SampledMesh]:
    """Load a GLB file and sample dense colored 3D points on every mesh surface."""
    data = glb_path.read_bytes()
    clen, _ = struct.unpack("<2I", data[12:20])
    gltf = json.loads(data[20 : 20 + clen].decode("utf-8"))
    blen, _ = struct.unpack("<2I", data[20 + clen : 28 + clen])
    bin_buf = data[28 + clen : 28 + clen + blen]

    images = _load_glb_textures(gltf, bin_buf)
    textures = gltf.get("textures", [])
    materials = gltf.get("materials", [])
    nodes = gltf.get("nodes", [])

    world = [np.eye(4, dtype=np.float64) for _ in nodes]

    def dfs(ni: int, parent_mat: np.ndarray) -> None:
        world[ni] = parent_mat @ _node_matrix(nodes[ni])
        for ch in nodes[ni].get("children", []):
            dfs(ch, world[ni])

    for root_idx in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        dfs(root_idx, np.eye(4, dtype=np.float64))

    rng = np.random.default_rng(seed)
    results: list[SampledMesh] = []

    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        m_name = mesh.get("name", f"mesh_{ni}")
        wmat = world[ni]
        nmat = np.linalg.inv(wmat[:3, :3]).T

        for prim in mesh.get("primitives", []):
            attrs = prim["attributes"]
            pos = _read_accessor(gltf, bin_buf, attrs["POSITION"]).astype(np.float64)
            pos_w = (wmat[:3, :3] @ pos.T).T + wmat[:3, 3]

            if "NORMAL" in attrs:
                nrm = _read_accessor(gltf, bin_buf, attrs["NORMAL"]).astype(np.float64)
                nrm_w = (nmat @ nrm.T).T
                nrm_w /= np.maximum(1e-8, np.linalg.norm(nrm_w, axis=1, keepdims=True))
            else:
                nrm_w = np.tile([0.0, 0.0, 1.0], (len(pos_w), 1))

            uv = (
                _read_accessor(gltf, bin_buf, attrs["TEXCOORD_0"]).astype(np.float64)
                if "TEXCOORD_0" in attrs
                else None
            )
            joints = (
                _read_accessor(gltf, bin_buf, attrs["JOINTS_0"]).astype(np.int32)
                if "JOINTS_0" in attrs
                else None
            )
            weights = (
                _read_accessor(gltf, bin_buf, attrs["WEIGHTS_0"]).astype(np.float32)
                if "WEIGHTS_0" in attrs
                else None
            )

            if "indices" in prim:
                idx = _read_accessor(gltf, bin_buf, prim["indices"]).astype(np.int64).reshape(-1, 3)
            else:
                idx = np.arange(len(pos_w), dtype=np.int64).reshape(-1, 3)

            # Triangle area-weighted random surface sampling
            v0, v1, v2 = pos_w[idx[:, 0]], pos_w[idx[:, 1]], pos_w[idx[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            probs = areas / max(1e-12, float(areas.sum()))
            n_samp = (samples_per_mesh or {}).get(m_name, default_samples)
            tri_choice = rng.choice(len(idx), size=n_samp, p=probs)

            r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_samp))[:, None]
            r2 = rng.uniform(0.0, 1.0, size=n_samp)[:, None]
            w0 = 1.0 - r1
            w1 = r1 * (1.0 - r2)
            w2 = r1 * r2

            t_idx = idx[tri_choice]
            pts_s = w0 * pos_w[t_idx[:, 0]] + w1 * pos_w[t_idx[:, 1]] + w2 * pos_w[t_idx[:, 2]]
            nrm_s = w0 * nrm_w[t_idx[:, 0]] + w1 * nrm_w[t_idx[:, 1]] + w2 * nrm_w[t_idx[:, 2]]
            nrm_s /= np.maximum(1e-8, np.linalg.norm(nrm_s, axis=1, keepdims=True))

            # Sample baseColorTexture or baseColorFactor
            base_col = np.array([200.0, 200.0, 200.0], dtype=np.float32)
            tex_img: np.ndarray | None = None
            mat_idx = prim.get("material")
            if mat_idx is not None and mat_idx < len(materials):
                pbr = materials[mat_idx].get("pbrMetallicRoughness", {})
                if "baseColorFactor" in pbr:
                    f = pbr["baseColorFactor"]
                    base_col = np.array([f[0] * 255.0, f[1] * 255.0, f[2] * 255.0], dtype=np.float32)
                if "baseColorTexture" in pbr:
                    ti = pbr["baseColorTexture"]["index"]
                    if ti < len(textures):
                        src = textures[ti].get("source")
                        if src is not None and src < len(images):
                            tex_img = images[src]

            if tex_img is not None and uv is not None:
                uv_s = w0 * uv[t_idx[:, 0]] + w1 * uv[t_idx[:, 1]] + w2 * uv[t_idx[:, 2]]
                th, tw, _ = tex_img.shape
                ux = np.clip(np.rint((uv_s[:, 0] % 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
                vy = np.clip(np.rint((uv_s[:, 1] % 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
                cols_s = tex_img[vy, ux]
            else:
                cols_s = np.tile(base_col, (n_samp, 1))

            # Pick dominant vertex joint/weight for sampled point
            if joints is not None and weights is not None:
                dom = np.argmax(np.hstack([w0, w1, w2]), axis=1)
                dom_v = t_idx[np.arange(n_samp), dom]
                j_s = joints[dom_v]
                w_s = weights[dom_v]
            else:
                j_s, w_s = None, None

            results.append(
                SampledMesh(
                    name=m_name,
                    points=pts_s,
                    normals=nrm_s,
                    colors=cols_s,
                    joints=j_s,
                    weights=w_s,
                )
            )

    return results
