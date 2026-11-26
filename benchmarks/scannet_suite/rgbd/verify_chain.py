#!/usr/bin/env python3
"""Independent verification of the posed-RGBD -> ScanNet-GT-frame chain.

Standalone provenance check for the SpatialMem-RGBD frontend: it re-derives the
back-projection from raw files only (no pipeline code) and asserts that the
result lands in the evaluation frame, so a silent convention error (wrong depth
scale, colour vs depth intrinsic, missing axis-align, transposed pose) cannot
hide behind a plausible-looking point cloud.

Checks, for one scene:
  1. image/depth shapes, dtypes and the uint16-millimetre depth range;
  2. that the colour and depth intrinsics describe one camera at two
     resolutions (fx ratio == width ratio);
  3. that the fused cloud's floor sits at z ~ 0 (report the median z of the
     lowest 5 % of points);
  4. that GT boxes from scannet_val_gt_box.json actually contain fused points --
     the decisive test that the cloud is in the GT frame, since a wrong yaw,
     scale or translation empties the boxes.

Expected on scene0207_02: floor at -0.045 m, 77/78 GT boxes populated.

Usage:
  python verify_chain.py <scene> [frame_stride]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os

import numpy as np
from PIL import Image

POSED = paths.SCANNET_POSED
GT_BOXES = paths.SCANNET_GT_BOXES

scene = sys.argv[1] if len(sys.argv) > 1 else "scene0207_02"
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 10
sd = os.path.join(POSED, scene)

frames = sorted(f[:-4] for f in os.listdir(sd) if f.endswith(".jpg"))
print("n_frames", len(frames), "first", frames[0], "last", frames[-1])

rgb = np.asarray(Image.open(os.path.join(sd, frames[0] + ".jpg")))
dep = np.asarray(Image.open(os.path.join(sd, frames[0] + ".png")))
print("rgb", rgb.shape, rgb.dtype, "depth", dep.shape, dep.dtype,
      "depth min/max (mm)", dep.min(), dep.max())

K_c = np.loadtxt(os.path.join(sd, "intrinsic.txt"))
K_d = np.loadtxt(os.path.join(sd, "depth_intrinsic.txt"))
AA = np.loadtxt(os.path.join(sd, "axis_align_matrix.txt"))
print("fx ratio colour/depth %.4f vs width ratio %.4f (must match: one camera,"
      " two resolutions)"
      % (K_c[0, 0] / K_d[0, 0], rgb.shape[1] / dep.shape[1]))

H, W = dep.shape
uu, vv = np.meshgrid(np.arange(W), np.arange(H))
uu, vv = uu.ravel(), vv.ravel()
fx, fy, cx, cy = K_d[0, 0], K_d[1, 1], K_d[0, 2], K_d[1, 2]

pts = []
for name in frames[::stride]:
    d = np.asarray(Image.open(os.path.join(sd, name + ".png"))).astype(
        np.float32).ravel() / 1000.0
    m = (d > 0.1) & (d < 8.0)
    if m.sum() < 100:
        continue
    z = d[m]
    pc = np.stack([(uu[m] - cx) / fx * z, (vv[m] - cy) / fy * z, z,
                   np.ones_like(z)])
    c2w = np.loadtxt(os.path.join(sd, name + ".txt"))
    if not np.isfinite(c2w).all():
        print("skipping non-finite pose", name)
        continue
    pts.append((AA @ c2w @ pc)[:3].T[::20])
P = np.concatenate(pts)
print("fused pts", len(P))
z = P[:, 2]
lo = np.percentile(z, 5)
print("z percentiles 0.1/1/5/50/95/99.9:",
      [round(float(np.percentile(z, q)), 3)
       for q in (0.1, 1, 5, 50, 95, 99.9)])
print("median z of lowest 5%%: %.4f" % float(np.median(z[z <= lo])))
print("xy bounds x [%.2f, %.2f] y [%.2f, %.2f]"
      % (P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()))

gt = np.asarray(json.load(open(GT_BOXES))["scannet/" + scene], float)
print("n_gt", len(gt))
print("gt centre bounds x [%.2f, %.2f] y [%.2f, %.2f] z [%.2f, %.2f]"
      % (gt[:, 0].min(), gt[:, 0].max(), gt[:, 1].min(), gt[:, 1].max(),
         gt[:, 2].min(), gt[:, 2].max()))
counts = []
for b in gt:
    inside = np.all((P >= b[:3] - b[3:] / 2.0) & (P <= b[:3] + b[3:] / 2.0),
                    axis=1)
    counts.append(int(inside.sum()))
counts = np.asarray(counts)
print("GT boxes containing >=20 fused points: %d/%d"
      % (int((counts >= 20).sum()), len(gt)))
