#!/usr/bin/env python
"""Inspect answer_from_memory result JSONLs: per-type breakdowns, worst
cases, matched-vs-absent splits, and what-if policy scores (absdist center
vs surface, room-size estimator variants) computed from the recorded details
without re-running geometry.

  python inspect_results.py OUT.jsonl [--worst N] [--type QT]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics  # noqa: E402


def sc(r, pred=None):
    p = r["prediction"] if pred is None else pred
    return metrics.score_record(r["question_type"], r["ground_truth"], p)


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def breakdown(recs):
    print("=== matched-vs-absent breakdown (x100) ===")
    for qt in sorted({r["question_type"] for r in recs}):
        rs = [r for r in recs if r["question_type"] == qt]
        ok = [r for r in rs if not r["detail"].get("absent")]
        ab = [r for r in rs if r["detail"].get("absent")]

        def m(v):
            return f"{100 * sum(sc(r) for r in v) / len(v):6.1f}" if v else "   n/a"

        print(f"{qt:32s} all={len(rs):3d}:{m(rs)}  ok={len(ok):3d}:{m(ok)}"
              f"  absent={len(ab):3d}:{m(ab)}")


def whatif_absdist(recs):
    rs = [r for r in recs if r["question_type"] == "object_abs_distance"
          and r["detail"].get("surface_m") is not None]
    if not rs:
        print("\n(no matched abs_distance records for policy calibration)")
        return
    for pol in ("surface", "center"):
        preds = [f"{r['detail'][pol + '_m']:.2f}" for r in rs]
        s = sum(sc(r, p) for r, p in zip(rs, preds)) / len(rs)
        print(f"abs_distance what-if policy={pol:8s} n={len(rs)} "
              f"MRA={100 * s:.2f}")


def whatif_room(recs):
    rs = [r for r in recs if r["question_type"] == "room_size_estimation"]
    if not rs:
        return
    print("\n=== room size what-if estimators ===")
    for r in rs:
        a = r["detail"]["areas_m2"]
        print(f" {r['scene_name']:14s} gt={r['gt']:>6} hull={a.get('hull')} "
              f"hull_raw={a.get('hull_raw')} walls={a.get('walls')} "
              f"grid={a.get('grid')} n_pts={r['detail'].get('n_floor_pts')}")
    for est in ("hull", "walls", "grid"):
        vals, tot = [], 0.0
        for r in rs:
            v = r["detail"]["areas_m2"].get(est)
            p = "" if not v else f"{v:.1f}"
            tot += sc(r, p)
        print(f" estimator={est:6s} MRA={100 * tot / len(rs):.2f}")
    tot = 0.0
    for r in rs:
        a = r["detail"]["areas_m2"]
        v = max([x for x in (a.get("hull"), a.get("walls")) if x] or [0])
        tot += sc(r, f"{v:.1f}" if v else "")
    print(f" estimator=max(hull,walls) MRA={100 * tot / len(rs):.2f}")


def worst(recs, qt, n):
    rs = [r for r in recs if r["question_type"] == qt or
          (qt == "object_rel_direction" and r["question_type"].startswith(qt))]
    rs.sort(key=sc)
    print(f"\n=== {qt}: {n} worst of {len(rs)} ===")
    for r in rs[:n]:
        print(f"--- id={r['id']} scene={r['scene_name']} pred={r['pred']!r} "
              f"gt={r['gt']!r} score={sc(r):.2f} handler={r['handler']}")
        print(f"    q: {r['question'][:140]}")
        print(f"    detail: {json.dumps(r['detail'])[:400]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--worst", type=int, default=0)
    ap.add_argument("--type", default=None)
    args = ap.parse_args()
    recs = load(args.jsonl)
    breakdown(recs)
    print()
    whatif_absdist(recs)
    whatif_room(recs)
    if args.worst:
        types = ([args.type] if args.type else
                 ["object_counting", "object_abs_distance",
                  "object_size_estimation", "object_rel_distance",
                  "object_rel_direction", "route_planning",
                  "obj_appearance_order"])
        for qt in types:
            worst(recs, qt, args.worst)


if __name__ == "__main__":
    main()
