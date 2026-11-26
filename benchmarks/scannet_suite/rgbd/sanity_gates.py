#!/usr/bin/env python3
"""Sanity gates for the SpatialMem-RGBD memories.

(a) FLOOR   the fused cloud's floor sits at the GT frame's floor level.  Report
            the median z of the lowest 5 % of points and require it to fall
            inside the ScanNet "floor" instance's own z-extent (+/- 5 cm).
            NOTE the axis-align matrix does NOT put the floor at exactly z = 0:
            across the suite the GT floor segment's bottom ranges from -0.047 m
            (scene0643_00) to -0.258 m (scene0580_01), so "z ~ 0" has to be
            measured against the GT floor annotation, not against literal zero.
            The signed offset from z = 0 is reported as well.
(b) FRAME   the memory really is in the GT frame WITHOUT any registration:
            >= 3 GT object centres within 0.3 m of a SpatialLM layout bbox
            centre.  A wrong frame (rotation/translation/scale) destroys this.
(c) LAYOUT  the SpatialLM layout is non-degenerate: >= 1 wall and >= 1 bbox.

Usage:
  python sanity_gates.py [--scenes ...] [--json out]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import os
import re
import sys

import numpy as np

from spatialmem import spatial_memory as sm  # noqa: E402

SCENES_ROOT = paths.RGBD_SCENES_ROOT
GT_BOXES = paths.SCANNET_GT_BOXES
SCANS = paths.SCANNET_SCANS
SUITE = ["scene0207_02", "scene0645_00", "scene0591_01", "scene0608_00",
         "scene0643_00", "scene0697_01", "scene0353_00", "scene0580_01",
         "scene0653_00", "scene0426_00", "scene0593_00", "scene0231_00"]

FLOOR_BAND_SLACK_M = 0.05
FRAME_RADIUS_M = 0.3
FRAME_MIN_HITS = 3


def gt_floor_band(scene, all_gt):
    """z-extent of the ScanNet 'floor' instance(s) in the GT frame."""
    raw = all_gt.get("scannet/" + scene, [])
    agg = os.path.join(SCANS, scene, scene + ".aggregation.json")
    if not raw or not os.path.isfile(agg):
        return None
    bands = []
    for g in json.load(open(agg)).get("segGroups", []):
        oid = g.get("objectId")
        if (str(g.get("label", "")).lower() in ("floor", "floors")
                and oid is not None and oid < len(raw)):
            b = raw[oid]
            bands.append((b[2] - b[5] / 2.0, b[2] + b[5] / 2.0))
    if not bands:
        return None
    return min(b[0] for b in bands), max(b[1] for b in bands)


def gate_scene(scene, all_gt):
    sd = os.path.join(SCENES_ROOT, scene)
    row = {"scene": scene}

    # (a) floor
    rep_path = os.path.join(sd, "fuse_report.json")
    if os.path.isfile(rep_path):
        rep = json.load(open(rep_path))
        row["n_points"] = rep.get("n_points")
        row["voxel_m"] = rep.get("voxel_m")
        row["n_frames_used"] = rep.get("n_frames_used")
        row["median_z_lowest_5pct"] = rep["floor"]["median_z_lowest_5pct"]
    else:
        pts = sm.load_ply_xyz(os.path.join(sd, f"{scene}_images_aligned.ply"))
        if pts is None:
            row["error"] = "no cloud"
            return row
        z = pts[:, 2]
        thr = float(np.percentile(z, 5))
        row["n_points"] = int(len(pts))
        row["median_z_lowest_5pct"] = round(float(np.median(z[z <= thr])), 4)
    band = gt_floor_band(scene, all_gt)
    row["gt_floor_band"] = [round(band[0], 4), round(band[1], 4)] if band else None
    if band:
        row["floor_offset_from_gt_floor_bottom_m"] = round(
            row["median_z_lowest_5pct"] - band[0], 4)
        row["gate_a_floor"] = bool(
            band[0] - FLOOR_BAND_SLACK_M <= row["median_z_lowest_5pct"]
            <= band[1] + FLOOR_BAND_SLACK_M)
    else:
        row["gate_a_floor"] = abs(row["median_z_lowest_5pct"]) <= 0.25

    # (c) layout non-degenerate
    lay = sm.parse_layout(os.path.join(sd, f"{scene}_images_layout.txt"))
    row["n_walls"] = len(lay.walls)
    row["n_doors"] = len(lay.doors)
    row["n_windows"] = len(lay.windows)
    row["n_bboxes"] = len(lay.boxes)
    row["gate_c_layout"] = bool(lay.walls and lay.boxes)

    # (b) frame check: layout bbox centres vs GT centres (no registration)
    gt = np.asarray(all_gt.get("scannet/" + scene, []), float)
    if len(gt) == 0 or not lay.boxes:
        row["gate_b_frame"] = False
        row["n_gt_matched_0p3m"] = 0
        return row
    ours = np.array([[b.cx, b.cy, b.cz] for b in lay.boxes])
    d = np.linalg.norm(gt[:, None, :3] - ours[None, :, :], axis=2)
    hits = int((d.min(axis=1) <= FRAME_RADIUS_M).sum())
    row["n_gt_matched_0p3m"] = hits
    row["n_gt_boxes"] = int(len(gt))
    row["median_nn_gt_to_layout_m"] = round(float(np.median(d.min(axis=1))), 3)
    row["gate_b_frame"] = hits >= FRAME_MIN_HITS

    # sweep summary (informational)
    sp = os.path.join(sd, f"{scene}_sweep_objects.json")
    if os.path.isfile(sp):
        s = json.load(open(sp))
        row["n_sweep"] = len(s.get("objects", []))
        row["sweep_runtime_s"] = s.get("stats", {}).get("runtime_s")
        sw = np.array([o["center"] for o in s["objects"]]) if s["objects"] else None
        if sw is not None and len(gt):
            ds = np.linalg.norm(gt[:, None, :3] - sw[None, :, :], axis=2)
            row["n_gt_matched_sweep_0p3m"] = int((ds.min(1) <= 0.3).sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=SUITE)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    all_gt = json.load(open(GT_BOXES))
    rows = [gate_scene(s, all_gt) for s in a.scenes]
    hdr = ("scene            pts    vx  frm  wall d w bbox sweep |  floor_z  "
           "gt_floor_band     A | gtmatch/gt   B | C")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if "error" in r:
            print("%-13s ERROR %s" % (r["scene"], r["error"]))
            continue
        band = r.get("gt_floor_band") or [float("nan")] * 2
        print("%-13s %7d %.3f %4s %4d %1d %1d %4d %5s | %+8.4f "
              "[%+.3f,%+.3f] %s | %3d/%-3d %s | %s"
              % (r["scene"], r.get("n_points", 0) or 0, r.get("voxel_m") or 0,
                 r.get("n_frames_used", "-"), r["n_walls"], r["n_doors"],
                 r["n_windows"], r["n_bboxes"], r.get("n_sweep", "-"),
                 r["median_z_lowest_5pct"], band[0], band[1],
                 "OK " if r["gate_a_floor"] else "BAD",
                 r["n_gt_matched_0p3m"], r.get("n_gt_boxes", 0),
                 "OK " if r["gate_b_frame"] else "BAD",
                 "OK " if r["gate_c_layout"] else "BAD"))
    n = len(rows)
    for g in ("gate_a_floor", "gate_b_frame", "gate_c_layout"):
        print("%s: %d/%d pass" % (g, sum(bool(r.get(g)) for r in rows), n))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
        print("->", a.json)


if __name__ == "__main__":
    main()
