#!/usr/bin/env python3
"""Similarity registration of our reconstruction frame to the ScanNet GT frame.

Our memory lives in a self-estimated metric frame (VGGT geometry, floor-plane
alignment, ceiling-height scale prior); the evaluation boxes live in ScanNet's
axis-aligned frame. ConceptGraphs is handed GT poses and the axis-align matrix,
so its map is natively in the GT frame -- to score instance-level retrieval for
our RGB-only system at all, the two frames must be related first.

The transform is estimated at SCORING TIME ONLY, from label-matched object
centroids, and never enters the answering path. Both frames are gravity-aligned
with the floor at z~0, so the unknown is a 4-DoF similarity: scale, yaw,
xy-translation (z-translation is taken from the centroid residual).
"""
import math

import numpy as np


def _pairs(ours, gt):
    """[(our_xyz, gt_xyz)] for labels that occur exactly once on both sides."""
    from collections import Counter
    oc, gc = Counter(l for l, _ in ours), Counter(l for l, _ in gt)
    gt_map = dict(gt)
    out = []
    for lab, xyz in ours:
        if oc[lab] == 1 and gc.get(lab) == 1:
            out.append((np.asarray(xyz, float), np.asarray(gt_map[lab], float)))
    return out


def _solve(p):
    """4-DoF similarity (scale, yaw, translation) from >=2 correspondences."""
    P = np.stack([a for a, _ in p])
    Q = np.stack([b for _, b in p])
    pc, qc = P.mean(0), Q.mean(0)
    P0, Q0 = P - pc, Q - qc
    # yaw and scale from the xy components only (gravity is already aligned)
    num = float((P0[:, 0] * Q0[:, 1] - P0[:, 1] * Q0[:, 0]).sum())
    den = float((P0[:, 0] * Q0[:, 0] + P0[:, 1] * Q0[:, 1]).sum())
    if abs(num) < 1e-9 and abs(den) < 1e-9:
        return None
    yaw = math.atan2(num, den)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rot = P0 @ R.T
    denom = float((rot * rot).sum())
    if denom < 1e-9:
        return None
    scale = float((rot * Q0).sum() / denom)
    if not (0.3 < scale < 3.0):
        return None
    t = qc - scale * (R @ pc)
    return {"scale": scale, "yaw": yaw, "R": R, "t": t}


def apply(tf, xyz):
    v = np.asarray(xyz, float)
    return tf["scale"] * (tf["R"] @ v) + tf["t"]


def _extent(pts):
    """Axis-aligned xy extent and centre of a point set."""
    P = np.asarray(pts, float)[:, :2]
    lo, hi = P.min(0), P.max(0)
    return (hi - lo), (lo + hi) / 2.0


def _obb_candidates(ours, gt):
    """Transforms that map our room footprint onto the GT footprint.

    Both frames are gravity-aligned and roughly axis-aligned to the room, so
    the yaw ambiguity is the four right angles; scale comes from the extent
    ratio and translation from the centre offset.  Sparse label pairs then
    decide between the candidates.
    """
    if len(ours) < 3 or len(gt) < 3:
        return []
    eo, co = _extent([p for _, p in ours])
    eg, cg = _extent([p for _, p in gt])
    zo = np.mean([p[2] for _, p in ours])
    zg = np.mean([p[2] for _, p in gt])
    out = []
    for k in range(4):
        yaw = k * math.pi / 2.0
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        # extents swap under 90/270 degree rotations
        eo_r = eo[::-1] if k % 2 else eo
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(eo_r > 1e-6, eg / np.maximum(eo_r, 1e-6), 1.0)
        scale = float(np.clip(np.mean(ratios), 0.3, 3.0))
        centre3 = np.array([co[0], co[1], zo])
        t = np.array([cg[0], cg[1], zg]) - scale * (R @ centre3)
        out.append({"scale": scale, "yaw": yaw, "R": R, "t": t,
                    "source": "obb"})
    return out


def fit(ours, gt, inlier_m=0.6, iters=400, seed=42):
    """RANSAC similarity fit. ours/gt: [(label, (x,y,z)), ...]."""
    pr = _pairs(ours, gt)
    n = len(pr)
    rng = np.random.default_rng(seed)
    best, best_in, best_src = None, -1, None

    def consider(tf, src):
        nonlocal best, best_in, best_src
        if tf is None:
            return
        if pr:
            score = sum(1 for a, b in pr
                        if np.linalg.norm(apply(tf, a) - b) <= inlier_m)
        else:                      # no labelled pairs: prefer the footprint fit
            score = 0
        if score > best_in:
            best, best_in, best_src = tf, score, src

    # footprint-derived candidates first: they need no label correspondences
    for tf in _obb_candidates(ours, gt):
        consider(tf, "obb")
    # then RANSAC over label pairs, which can beat the footprint alignment
    for _ in range(iters if n > 2 else (1 if n == 2 else 0)):
        idx = rng.choice(n, size=2, replace=False) if n > 2 else np.arange(2)
        consider(_solve([pr[i] for i in idx]), "pairs")

    if best is None:
        return None, {"n_pairs": n, "reason": "no valid model"}
    # refit on inliers for stability
    inliers = [(a, b) for a, b in pr
               if np.linalg.norm(apply(best, a) - b) <= inlier_m]
    if len(inliers) >= 3:
        ref = _solve(inliers)
        if ref is not None:
            cand_in = sum(1 for a, b in pr
                          if np.linalg.norm(apply(ref, a) - b) <= inlier_m)
            if cand_in >= best_in:
                best, best_in, best_src = ref, cand_in, best_src + "+refit"
    res = sorted(float(np.linalg.norm(apply(best, a) - b)) for a, b in pr)
    info = {"n_pairs": n, "n_inliers": best_in, "source": best_src,
            "scale": round(best["scale"], 4),
            "yaw_deg": round(math.degrees(best["yaw"]), 1),
            "median_residual_m": round(res[len(res) // 2], 3) if res else None}
    return best, info
