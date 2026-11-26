#!/usr/bin/env python3
"""Metric-scale sanity gate: layout floor area vs the VSI-Bench room-size ground truth."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import re
import sys

import numpy as np
from scipy.spatial import ConvexHull

VSI = paths.VSI_QUESTIONS
ROOT = paths.SCENES_ROOT

gt_room = {}
for line in open(VSI):
    r = json.loads(line)
    if r["question_type"] == "room_size_estimation":
        gt_room[r["scene_name"]] = float(r["ground_truth"])

scenes = sys.argv[1:] or sorted(os.listdir(ROOT))
errs = []
for s in scenes:
    layout = os.path.join(ROOT, s, f"{s}_images_layout.txt")
    if not os.path.isfile(layout):
        continue
    pts = []
    for line in open(layout):
        m = re.match(r"wall_\d+=Wall\(([^)]+)\)", line)
        if m:
            v = [float(x) for x in m.group(1).split(",")]
            pts.append(v[0:2])
            pts.append(v[3:5])
    if len(pts) < 6:
        print(f"{s:24s} <3 walls, skip")
        continue
    pts = np.array(pts)
    try:
        area = ConvexHull(pts).volume
    except Exception as e:
        print(f"{s:24s} hull error: {e}")
        continue
    gt = gt_room.get(s)
    if gt:
        rel = abs(area - gt) / gt * 100
        errs.append(rel)
        print(f"{s:24s} hull={area:6.1f} m2  GT={gt:6.1f} m2  err={rel:5.1f}%")
    else:
        print(f"{s:24s} hull={area:6.1f} m2  (no room_size GT)")

if errs:
    print(f"-- median rel err: {np.median(errs):.1f}%  (n={len(errs)}, gate: <=30%)")
