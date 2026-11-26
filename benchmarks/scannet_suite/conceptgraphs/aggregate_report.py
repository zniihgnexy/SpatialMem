#!/usr/bin/env python3
"""Aggregate ConceptGraphs baseline results across scenes into one report."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import os
import json
from pathlib import Path

import numpy as np

SCENES = [
    "scene0207_02", "scene0645_00", "scene0591_01", "scene0608_00",
    "scene0643_00", "scene0697_01", "scene0353_00", "scene0580_01",
    "scene0653_00", "scene0426_00", "scene0593_00", "scene0231_00",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map_dir", default=os.path.join(paths.CG, "maps"))
    ap.add_argument("--ans_dir", default=os.path.join(paths.CG, "answers"))
    ap.add_argument("--out", default=os.path.join(paths.CG, "report.json"))
    args = ap.parse_args()

    rows = []
    for scene in SCENES:
        m_path = Path(args.ans_dir) / f"{scene}_metrics.json"
        meta_path = Path(args.map_dir) / f"{scene}_meta.json"
        if not m_path.exists():
            rows.append({"scene": scene, "status": "missing"})
            continue
        m = json.load(open(m_path))
        meta = json.load(open(meta_path)) if meta_path.exists() else {}
        rows.append(
            {
                "scene": scene,
                "status": "ok",
                "n_cg_objects": m["coverage"]["n_cg_objects"],
                "n_gt_instances": m["coverage"]["n_gt_instances"],
                "rel_acc": m["relation"]["acc"],
                "rel_acc_pos": m["relation"]["acc_pos"],
                "rel_acc_neg": m["relation"]["acc_neg"],
                "rel_matched": m["relation"]["both_matched_rate"],
                "rel_acc_matched": m["relation"]["acc_when_matched"],
                "sr_obj": m["retrieval"]["sr_obj"],
                "ret_match": m["retrieval"]["match_rate"],
                "med_dist": m["retrieval"]["median_dist_when_matched_m"],
                "acc_parent": m["retrieval"]["acc_parent"],
                "map_runtime_s": meta.get("runtime_s"),
                "frames_used": meta.get("frames_used"),
                "sanity_min_z": meta.get("sanity_min_bbox_z"),
            }
        )

    done = [r for r in rows if r["status"] == "ok"]

    def mean(key):
        vals = [r[key] for r in done if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    macro = {
        "n_scenes_done": len(done),
        "rel_acc": mean("rel_acc"),
        "rel_acc_pos": mean("rel_acc_pos"),
        "rel_acc_neg": mean("rel_acc_neg"),
        "rel_matched": mean("rel_matched"),
        "rel_acc_matched": mean("rel_acc_matched"),
        "sr_obj": mean("sr_obj"),
        "ret_match": mean("ret_match"),
        "acc_parent": mean("acc_parent"),
        "mean_map_runtime_s": mean("map_runtime_s"),
    }

    hdr = (
        f"{'scene':<15}{'objs':>5}{'gtIn':>5}{'relAcc':>8}{'pos':>6}{'neg':>6}"
        f"{'match':>7}{'SRobj':>7}{'medD':>6}{'accPar':>8}{'time':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['scene']:<15}  -- missing --")
            continue
        print(
            f"{r['scene']:<15}{r['n_cg_objects']:>5}{r['n_gt_instances'] or '?':>5}"
            f"{r['rel_acc']:>8}{r['rel_acc_pos']:>6}{r['rel_acc_neg']:>6}"
            f"{r['rel_matched']:>7}{r['sr_obj']:>7}{r['med_dist'] or '-':>6}"
            f"{r['acc_parent']:>8}{r['map_runtime_s'] or '-':>7}"
        )
    print("-" * len(hdr))
    print("MACRO:", json.dumps(macro))

    with open(args.out, "w") as f:
        json.dump({"per_scene": rows, "macro": macro}, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
