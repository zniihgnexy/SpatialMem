#!/usr/bin/env python3
"""Fuse official ScanNet posed RGB-D into a metric cloud in the GT frame.

This is the geometry frontend of the SpatialMem-RGBD ablation: it consumes
exactly the privileged inputs the ConceptGraphs baseline gets (official posed
RGB-D, GT colour/depth intrinsics, GT axis-align matrix) instead of the
RGB-only VGGT reconstruction, so the resulting memory is natively expressed in
the ScanNet axis-aligned GT frame and needs no scoring-time registration.

Verified chain (scene0207_02, scene0645_00):
    depth_png (uint16 mm) / 1000                     -> metres
    p_cam = K_depth^-1 @ [u*d, v*d, d]               -> camera frame
    p_world = axis_align @ cam2world @ p_cam         -> ScanNet GT frame
Sanity: floor sits at z = -0.04 m and 77/78 GT boxes of scene0207_02 contain
fused points, i.e. the cloud is already in the evaluation frame.

The colour and depth intrinsics describe the SAME camera at two resolutions
(1296x968 vs 640x480; fx_colour/fx_depth = 1296/640 = 2.025 exactly), so depth
pixels are coloured by projecting with K_colour.

Outputs into <out_dir>/:
    <scene>_images_aligned.ply        binary LE, double xyz + uchar rgb
    transformation_parameters.txt     identity stub (already GT-aligned) so the
                                      RGB-only code paths load unchanged
    fuse_report.json                  frame/point counts + floor diagnostics

Usage:
  python fuse_scene.py \
      --scene scene0207_02 --out_dir <work>/rgbd/scenes/scene0207_02
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

POSED_ROOT = paths.SCANNET_POSED

# ScanNet structure-sensor depth degrades badly past ~6 m; beyond that the
# points are mostly bleed-through and inflate the room footprint.
DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 6.0
# Long-tail crop: the far-field noise is well under 0.5 % of points on every
# suite scene (measured), while the true walls sit inside the 0.2/99.8 band.
CROP_LO_Q, CROP_HI_Q, CROP_MARGIN_M = 0.2, 99.8, 0.35
VOXEL_LADDER = (0.02, 0.025, 0.03, 0.04, 0.05)
MAX_POINTS = 500_000


def load_calibration(scene_dir):
    K_d = np.loadtxt(os.path.join(scene_dir, "depth_intrinsic.txt"))
    K_c = np.loadtxt(os.path.join(scene_dir, "intrinsic.txt"))
    axis_align = np.loadtxt(os.path.join(scene_dir, "axis_align_matrix.txt"))
    return K_d[:3, :3], K_c[:3, :3], axis_align


def frame_names(scene_dir, stride):
    names = sorted(f[:-4] for f in os.listdir(scene_dir) if f.endswith(".jpg"))
    return names[::stride], len(names)


def back_project(depth_m, K_d, pixel_stride):
    """Valid depth pixels -> (camera-frame xyz (N,3), their (u,v) in depth px)."""
    dep = depth_m[::pixel_stride, ::pixel_stride]
    h, w = dep.shape
    vv, uu = np.mgrid[0:h, 0:w]
    uu = uu.ravel() * pixel_stride
    vv = vv.ravel() * pixel_stride
    d = dep.ravel()
    keep = (d > DEPTH_MIN_M) & (d < DEPTH_MAX_M)
    if not keep.any():
        return None, None
    d, uu, vv = d[keep], uu[keep], vv[keep]
    x = (uu - K_d[0, 2]) / K_d[0, 0] * d
    y = (vv - K_d[1, 2]) / K_d[1, 1] * d
    return np.stack([x, y, d], axis=1), np.stack([uu, vv], axis=1)


def sample_colour(rgb, cam_xyz, K_c):
    """Colour each camera-frame point by projecting with the colour intrinsic."""
    H, W = rgb.shape[:2]
    z = np.maximum(cam_xyz[:, 2], 1e-6)
    u = np.rint(K_c[0, 0] * cam_xyz[:, 0] / z + K_c[0, 2]).astype(np.int64)
    v = np.rint(K_c[1, 1] * cam_xyz[:, 1] / z + K_c[1, 2]).astype(np.int64)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    col = np.zeros((len(cam_xyz), 3), np.uint8)
    col[ok] = rgb[v[ok], u[ok]]
    return col, ok


def fuse(scene, posed_root, frame_stride, pixel_stride):
    scene_dir = os.path.join(posed_root, scene)
    K_d, K_c, axis_align = load_calibration(scene_dir)
    names, n_total = frame_names(scene_dir, frame_stride)
    xyz_chunks, rgb_chunks = [], []
    n_bad_pose, n_used = 0, 0
    for name in names:
        pose_path = os.path.join(scene_dir, name + ".txt")
        if not os.path.isfile(pose_path):
            continue
        c2w = np.loadtxt(pose_path)
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
            n_bad_pose += 1
            continue
        depth = np.asarray(Image.open(os.path.join(scene_dir, name + ".png")))
        cam, _ = back_project(depth.astype(np.float32) / 1000.0, K_d,
                              pixel_stride)
        if cam is None:
            continue
        rgb = np.asarray(Image.open(os.path.join(scene_dir, name + ".jpg")))
        col, ok = sample_colour(rgb, cam, K_c)
        cam, col = cam[ok], col[ok]
        if len(cam) == 0:
            continue
        hom = np.concatenate([cam, np.ones((len(cam), 1))], axis=1)
        world = (axis_align @ c2w @ hom.T)[:3].T
        xyz_chunks.append(world.astype(np.float32))
        rgb_chunks.append(col)
        n_used += 1
    if not xyz_chunks:
        raise RuntimeError(f"{scene}: no usable posed depth frames")
    return (np.concatenate(xyz_chunks), np.concatenate(rgb_chunks),
            {"n_frames_available": n_total, "n_frames_used": n_used,
             "n_bad_pose": n_bad_pose, "frame_stride": frame_stride,
             "pixel_stride": pixel_stride})


def crop_long_tail(xyz, rgb):
    lo = np.percentile(xyz, CROP_LO_Q, axis=0) - CROP_MARGIN_M
    hi = np.percentile(xyz, CROP_HI_Q, axis=0) + CROP_MARGIN_M
    keep = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return xyz[keep], rgb[keep], int((~keep).sum())


def downsample(xyz, rgb, voxel_ladder, max_points):
    """Voxel-downsample at the finest ladder rung that stays under the cap."""
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    for voxel in voxel_ladder:
        down = pcd.voxel_down_sample(voxel)
        if len(down.points) <= max_points or voxel == voxel_ladder[-1]:
            clean, _ = down.remove_statistical_outlier(nb_neighbors=16,
                                                       std_ratio=2.5)
            return clean, voxel, len(down.points)
    raise AssertionError("unreachable")


def floor_stats(xyz):
    z = xyz[:, 2]
    thr = float(np.percentile(z, 5))
    low = z[z <= thr]
    return {"z_p1": round(float(np.percentile(z, 1)), 4),
            "z_p5": round(thr, 4),
            "median_z_lowest_5pct": round(float(np.median(low)), 4),
            "z_p95": round(float(np.percentile(z, 95)), 4),
            "z_max": round(float(z.max()), 4)}


IDENTITY_STUB = """floor_z: 0.0
best_angle: 0.0
R_floor: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
scale: 1.0
# SpatialMem-RGBD: the cloud is fused directly in the ScanNet axis-aligned GT
# frame (axis_align @ cam2world @ K_depth^-1 pixels), so no upright/metric
# rectification is applied and this transform is the identity.  The stub exists
# so the RGB-only loaders (spatial_memory.load_params, inverse_align_new) keep
# working unchanged.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--posed_root", default=POSED_ROOT)
    ap.add_argument("--frame_stride", type=int, default=3)
    ap.add_argument("--pixel_stride", type=int, default=2,
                    help="depth-pixel decimation; 2 keeps ~7 mm sampling at "
                         "2 m, far finer than the 2-5 cm fusion voxel")
    ap.add_argument("--voxel", type=float, default=None,
                    help="force one voxel size instead of the 2-5 cm ladder")
    ap.add_argument("--max_points", type=int, default=MAX_POINTS)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    xyz, rgb, info = fuse(args.scene, args.posed_root, args.frame_stride,
                          args.pixel_stride)
    info["n_points_raw"] = int(len(xyz))
    xyz, rgb, n_cropped = crop_long_tail(xyz, rgb)
    info["n_points_cropped_far_field"] = n_cropped
    ladder = (args.voxel,) if args.voxel else VOXEL_LADDER
    pcd, voxel, n_before_outlier = downsample(xyz, rgb, ladder,
                                              args.max_points)
    out_xyz = np.asarray(pcd.points)
    info.update(voxel_m=voxel, n_points_voxel=n_before_outlier,
                n_points=int(len(out_xyz)),
                n_outliers_removed=n_before_outlier - int(len(out_xyz)),
                depth_range_m=[DEPTH_MIN_M, DEPTH_MAX_M],
                crop_quantiles=[CROP_LO_Q, CROP_HI_Q],
                bounds_lo=[round(float(v), 3) for v in out_xyz.min(0)],
                bounds_hi=[round(float(v), 3) for v in out_xyz.max(0)],
                floor=floor_stats(out_xyz), runtime_s=round(time.time() - t0, 1))

    import open3d as o3d
    ply = os.path.join(args.out_dir, f"{args.scene}_images_aligned.ply")
    tmp = ply + ".tmp.ply"
    o3d.io.write_point_cloud(tmp, pcd, write_ascii=False)
    os.replace(tmp, ply)
    with open(os.path.join(args.out_dir, "transformation_parameters.txt"),
              "w") as f:
        f.write(IDENTITY_STUB)
    info["scene"] = args.scene
    with open(os.path.join(args.out_dir, "fuse_report.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("[fuse] %s %s" % (args.scene, json.dumps(info)), flush=True)


if __name__ == "__main__":
    main()
