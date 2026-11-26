#!/usr/bin/env python3
"""Scalability evidence for the paper: memory footprint and build cost.

Reads the per-scene build reports and measures on-disk sizes of the memory
tiers, separating what a deployed system must keep (the queryable index) from
the annotation artefacts and the discardable reconstruction intermediates.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import glob
import json
import os
import statistics as st

ROOT = paths.SCENES_ROOT
OUT = os.path.join(paths.SUITE_RESULTS, "scalability.json")


def dir_bytes(path):
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


def size_of(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def main():
    rows = []
    for rep_path in sorted(glob.glob(os.path.join(ROOT, "*", "build_report.json"))):
        d = json.load(open(rep_path))
        if d.get("status") != "ok":
            continue
        sd = os.path.dirname(rep_path)
        scene = d["scene"]
        layout = size_of(os.path.join(sd, f"{scene}_images_layout.txt"))
        layout += size_of(os.path.join(sd, f"{scene}_images_layout_inverse.txt"))
        sweep = size_of(os.path.join(sd, f"{scene}_sweep_objects.json"))
        ply = size_of(os.path.join(sd, f"{scene}_images_aligned.ply"))
        sparse = dir_bytes(os.path.join(sd, "sparse"))
        images = dir_bytes(os.path.join(sd, "images"))
        describe = sum(dir_bytes(p) for p in glob.glob(os.path.join(sd, "*_describe")))
        boxes = sum(dir_bytes(p) for p in glob.glob(os.path.join(sd, "*_boxes")))
        anno = sum(dir_bytes(p) for p in glob.glob(os.path.join(sd, "anno_result_image*")))
        n_obj = d.get("layout_counts", {}).get("bbox", 0)
        n_sweep = 0
        if sweep:
            try:
                n_sweep = len(json.load(open(
                    os.path.join(sd, f"{scene}_sweep_objects.json")))["objects"])
            except Exception:
                pass
        rows.append({
            "scene": scene,
            "n_frames": d.get("n_frames", 0),
            "n_layout_objects": n_obj,
            "n_sweep_objects": n_sweep,
            "n_nodes": n_obj + n_sweep + d.get("layout_counts", {}).get("wall", 0),
            "build_seconds": d.get("stage_seconds", {}).get("total", 0),
            "stage_seconds": d.get("stage_seconds", {}),
            "bytes": {
                "queryable_index": layout + sweep,      # what a query needs
                "point_cloud": ply,
                "evidence_text_crops": describe + boxes + anno,
                "reconstruction_intermediates": sparse,
                "source_frames": images,
            },
        })

    def med(f):
        vals = [f(r) for r in rows]
        return round(st.median(vals), 1) if vals else 0

    summary = {
        "n_scenes": len(rows),
        "median_build_seconds": med(lambda r: r["build_seconds"]),
        "median_nodes": med(lambda r: r["n_nodes"]),
        "median_kb": {
            k: med(lambda r, k=k: r["bytes"][k] / 1024.0)
            for k in rows[0]["bytes"]
        } if rows else {},
        "total_gb": round(sum(sum(r["bytes"].values()) for r in rows) / 2**30, 2),
        "queryable_total_mb": round(
            sum(r["bytes"]["queryable_index"] for r in rows) / 2**20, 2),
    }
    json.dump({"summary": summary, "scenes": rows}, open(OUT, "w"), indent=1)

    print("scenes: %d | median build %.0f s | median nodes %.0f"
          % (summary["n_scenes"], summary["median_build_seconds"],
             summary["median_nodes"]))
    print("median per-scene size (KB):")
    for k, v in sorted(summary["median_kb"].items(), key=lambda t: -t[1]):
        print("   %-32s %10.1f" % (k, v))
    print("queryable index for all %d scenes: %.2f MB (whole corpus %.2f GB)"
          % (summary["n_scenes"], summary["queryable_total_mb"],
             summary["total_gb"]))
    bs = sorted(r["build_seconds"] for r in rows)
    print("build seconds p10/p50/p90/max: %d/%d/%d/%d"
          % (bs[len(bs) // 10], bs[len(bs) // 2], bs[int(len(bs) * 0.9)], bs[-1]))
    print("->", OUT)


if __name__ == "__main__":
    main()
