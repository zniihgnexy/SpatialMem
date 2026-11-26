#!/usr/bin/env python3
"""Preflight for the open-vocab sweep: verify that the raw->aligned metric transform
can be recovered exactly from the point correspondence between sparse/points.ply
(raw VGGT/COLMAP frame) and <scene>_images_aligned.ply (metric, floor z=0).

Why recover instead of replaying transformation_parameters.txt:
  - the recorded params omit `scale:` on scenes built before the scale-append patch,
  - point_cloud_align.py applies an optional 180-deg x-flip (ceiling/floor swap)
    that is NOT recorded in the params file.
Both plys are written from the same in-memory point array (trimesh raw -> open3d
rotate/translate/scale, all order-preserving), so index i corresponds in both.
A similarity (Umeyama) fit therefore recovers the exact transform; we check RMS.

Usage: check_transform.py <scene_dir> [<scene_dir> ...]
"""
import os
import sys

import numpy as np
import open3d as o3d


def umeyama_similarity(src, dst):
    """Least-squares similarity transform: dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    src_c, dst_c = src - mu_s, dst - mu_d
    cov = dst_c.T @ src_c / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_src = (src_c ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_src)
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def load_params(path):
    params = {}
    if not os.path.isfile(path):
        return params
    text = open(path).read()
    for key in ("floor_z", "best_angle", "scale"):
        for line in text.splitlines():
            if line.startswith(key + ":"):
                params[key] = float(line.split(":", 1)[1].strip())
    return params


def main():
    for scene_dir in sys.argv[1:]:
        scene = os.path.basename(scene_dir.rstrip("/"))
        raw_path = os.path.join(scene_dir, "sparse", "points.ply")
        ali_path = os.path.join(scene_dir, f"{scene}_images_aligned.ply")
        raw = np.asarray(o3d.io.read_point_cloud(raw_path).points)
        ali = np.asarray(o3d.io.read_point_cloud(ali_path).points)
        print(f"{scene}: raw={raw.shape} aligned={ali.shape}")
        if len(raw) != len(ali):
            print(f"  FAIL count mismatch -> correspondence assumption broken")
            continue
        rng = np.random.RandomState(0)
        idx = rng.choice(len(raw), min(30000, len(raw)), replace=False)
        s, R, t = umeyama_similarity(raw[idx], ali[idx])
        res = np.linalg.norm((s * raw[idx] @ R.T + t) - ali[idx], axis=1)
        rec = load_params(os.path.join(scene_dir, "transformation_parameters.txt"))
        print(f"  fit: scale={s:.6f} rms={res.mean():.3e} m  p99={np.percentile(res, 99):.3e} m")
        print(f"  recorded params: {rec}  (note: may lack scale / x-flip)")
        det = np.linalg.det(R)
        flip = "x-flip present" if abs(np.trace(R)) < 2.99 else ""
        print(f"  det(R)={det:.4f} {flip}")
        z = (s * raw @ R.T + t)[:, 2]
        print(f"  aligned-z range via fit: [{z.min():.2f}, {z.max():.2f}]  "
              f"(direct: [{ali[:, 2].min():.2f}, {ali[:, 2].max():.2f}])")
        ok = np.percentile(res, 99) < 0.02
        print(f"  -> {'OK' if ok else 'FAIL (p99 residual >= 2cm)'}")


if __name__ == "__main__":
    main()
