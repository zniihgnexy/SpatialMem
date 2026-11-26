#!/usr/bin/env python3
"""Summarize the per-scene build reports. Usage: check_reports.py [scene ...]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from spatialmem import paths  # noqa: E402

import glob
import json
import os
import sys

ROOT = paths.SCENES_ROOT

scenes = sys.argv[1:]
if not scenes:
    scenes = sorted(os.path.basename(os.path.dirname(p))
                    for p in glob.glob(f"{ROOT}/*/build_report.json"))

ok = failed = missing = 0
totals = []
for s in scenes:
    r = os.path.join(ROOT, s, "build_report.json")
    if not os.path.isfile(r):
        print(f"{s:24s} (no report)")
        missing += 1
        continue
    d = json.load(open(r))
    if d.get("status") == "ok":
        ss = d.get("stage_seconds", {})
        lc = d.get("layout_counts", {})
        totals.append(ss.get("total", 0))
        ok += 1
        print(f"{s:24s} OK   total={ss.get('total','?'):>5}s geo={d.get('geo_mode','?'):4s} "
              f"walls={lc.get('wall','?'):>3} bbox={lc.get('bbox','?'):>3} "
              f"desc={len(d.get('described_objects', [])):>3}")
    else:
        failed += 1
        print(f"{s:24s} FAIL at {d.get('stage')}")

if totals:
    totals.sort()
    med = totals[len(totals) // 2]
    p90 = totals[min(len(totals) - 1, int(len(totals) * 0.9))]
    print(f"-- {ok} ok / {failed} failed / {missing} pending | "
          f"median={med}s p90={p90}s max={totals[-1]}s")
