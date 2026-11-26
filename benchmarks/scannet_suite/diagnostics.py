#!/usr/bin/env python3
"""Diagnostics on the 12-scene suite (external ground truth).

Three measurements, all on annotation-derived ground
truth rather than on the self-proposed episodes:

1. Anchor / hierarchy ablation. The previous ablation removed the anchor layer
   and reported that path accuracy fell to zero, which is true by construction.
   Here the anchor layer is ablated while scoring Acc_parent and SR_obj against
   official annotations, where the outcome is not predetermined:
     full      anchors + hierarchy (walls, doors, windows as parents)
     no_walls  only door/window anchors may be parents (walls dropped, as a
               conventional open-vocabulary scene graph does)
     flat      no structural parent at all: every object attaches to the room
2. SR_obj at 0.5 m and 1.0 m, with the per-scene registration residual, because
   the median residual (0.44 m) is close to the 0.5 m success radius.
3. Metric-task accuracy restricted to episodes whose entities resolve in memory,
   separating what the memory answers from what a fallback guesses.

Usage: diagnostics.py [--rgbd] [--out PATH]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import answer_ours_suite as A  # noqa: E402
import register  # noqa: E402
from spatialmem import spatial_memory as sm  # noqa: E402

SR = paths.SUITE_RESULTS
SUBSET = os.path.join(SR, "eval_subset.json")
AUDIT_APPLIED = os.path.join(SR, "audit_applied.json")


def ci(vals, n_boot=1000, seed=42):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    return (sum(vals) / n, boots[int(0.025 * n_boot)],
            boots[int(0.975 * n_boot)], n)


def fmt(t):
    return "--" if t[3] == 0 else "%.3f [%.3f,%.3f] n=%d" % t


def exclusions():
    if not os.path.isfile(AUDIT_APPLIED):
        return set(), set()
    d = json.load(open(AUDIT_APPLIED))
    rel = {e["key"] for e in d.get("excluded", []) if e.get("kind") == "rel"}
    ret = {e["key"] for e in d.get("excluded", []) if e.get("kind") == "ret"}
    return rel, ret


def anchor_parent(mem, obj, mode):
    """Predicted structural parent under an ablation mode.

    The "full" mode delegates to the same routine the main results use, so this
    table's full row is identical to the headline number by construction rather
    than by coincidence.
    """
    if mode == "flat":
        return None, None
    if mode == "full":
        kind, pos, _ = A.nearest_anchor(mem, obj)
        return kind, pos
    cands = [("door", (d.cx, d.cy)) for d in mem.layout.doors]
    cands += [("window", (w.cx, w.cy)) for w in mem.layout.windows]
    best, bd = (None, None), 1e9
    for kind, pos in cands:
        d = math.hypot(obj.cx - pos[0], obj.cy - pos[1])
        if d < bd:
            best, bd = (kind, pos), d
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgbd", action="store_true",
                    help="use the matched-input RGB-D memories")
    ap.add_argument("--out", default=os.path.join(SR, "diagnostics.json"))
    a = ap.parse_args()

    root = (paths.RGBD_SCENES_ROOT if a.rgbd
            else paths.SCENES_ROOT)
    A.SCENES_ROOT = root
    excl_rel, excl_ret = exclusions()
    subset = json.load(open(SUBSET))
    retr = [e for e in subset["retrieval"]
            if not any(e["key"].startswith(p) for p in excl_ret)]
    all_gt = json.load(open(A.GT_BOXES))
    gt_labels = A.load_gt_labels()

    mems, regs = {}, {}
    for e in retr:
        s = e["scene"]
        if s in mems:
            continue
        mem = sm.SceneMemory(os.path.join(root, s))
        if a.rgbd:
            tf, info = None, {"source": "identity (matched input)"}
        else:
            ours = [(A.norm(o.label), (o.cx, o.cy, o.cz))
                    for o in A.all_objects(mem)]
            tf, info = register.fit(ours, gt_labels.get(s, []))
        mems[s] = (mem, tf)
        regs[s] = info

    modes = ["full", "no_walls", "flat"]
    res = {m: {"sr05": [], "sr10": [], "parent": []} for m in modes}
    per_scene = {}
    for e in retr:
        s = e["scene"]
        mem, tf = mems[s]
        hits, mode_match = A.match_objects(mem, e["target_label"])
        if not hits:
            for m in modes:
                res[m]["sr05"].append(0.0)
                res[m]["sr10"].append(0.0)
                res[m]["parent"].append(0.0)
            continue
        pick, _ = A.disambiguate(mem, e.get("query", ""), hits)
        xyz = [pick.cx, pick.cy, pick.cz]
        if tf is not None:
            xyz = [float(v) for v in register.apply(tf, xyz)]
        d = math.dist(xyz, e["target_box"]["center"])
        raw = all_gt.get("scannet/" + s, [])
        boxes = dict(enumerate(raw)) if isinstance(raw, list) else {}
        gt_anchor = boxes.get(e.get("anchor_objectId"))
        gt_type = A.base_label(e["parent_gt"])
        ps = per_scene.setdefault(s, {"n": 0, "sr05": 0, "d": []})
        ps["n"] += 1
        ps["d"].append(d)
        if d <= 0.5:
            ps["sr05"] += 1
        for m in modes:
            res[m]["sr05"].append(1.0 if d <= 0.5 else 0.0)
            res[m]["sr10"].append(1.0 if d <= 1.0 else 0.0)
            kind, pos = anchor_parent(mem, pick, m)
            ok = False
            if kind is not None and gt_anchor is not None:
                p = pos
                if tf is not None:
                    p3 = register.apply(tf, [pos[0], pos[1], 0.0])
                    p = (float(p3[0]), float(p3[1]))
                ok = (kind == gt_type
                      and math.hypot(p[0] - gt_anchor[0],
                                     p[1] - gt_anchor[1]) <= 1.0)
            res[m]["parent"].append(1.0 if ok else 0.0)

    out = {"memory": "RGB-D (matched input)" if a.rgbd else "RGB video",
           "n_retrieval": len(retr), "registration": regs,
           "ablation": {m: {k: list(ci(v)) for k, v in d.items()}
                        for m, d in res.items()},
           "per_scene": {s: {"n": v["n"],
                             "sr05": round(v["sr05"] / max(1, v["n"]), 3),
                             "median_dist_m": round(sorted(v["d"])[len(v["d"]) // 2], 3)}
                         for s, v in per_scene.items()}}
    json.dump(out, open(a.out, "w"), indent=1)

    print("memory: %s | retrieval episodes: %d" % (out["memory"], len(retr)))
    print("\n%-10s %-28s %-28s %s" % ("variant", "SR_obj@0.5m", "SR_obj@1.0m",
                                      "Acc_parent"))
    for m in modes:
        d = res[m]
        print("%-10s %-28s %-28s %s" % (m, fmt(ci(d["sr05"])),
                                        fmt(ci(d["sr10"])), fmt(ci(d["parent"]))))
    print("\nper-scene registration residual vs SR@0.5m:")
    for s in sorted(per_scene):
        r = regs.get(s, {})
        v = per_scene[s]
        med = sorted(v["d"])[len(v["d"]) // 2] if v["d"] else float("nan")
        print("  %-14s resid=%-6s SR=%.2f median_err=%.2f m (n=%d)"
              % (s, r.get("median_residual_m", "n/a"),
                 v["sr05"] / max(1, v["n"]), med, v["n"]))
    print("\n->", a.out)


if __name__ == "__main__":
    main()
