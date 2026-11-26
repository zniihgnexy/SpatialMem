#!/usr/bin/env python3
"""Scale-perturbation ablation for the suite: rebuild Tab. 6's ±10% rows.

The submitted version perturbed the metric scale by ±10% on one scene against
self-proposed ground truth; this reruns the same switch on the audited suite
against official annotations. The perturbation is applied to the loaded memory
-- every coordinate and extent multiplied by s -- which is exactly what a
mis-estimated height prior would do to the construction. The registration fit
stays ON for the RGB row, as in the reference run: a scoring-time similarity
fit absorbs a global scale error by design, so what this ablation actually
measures is the part of the pipeline the fit cannot repair (and the honest
caption says so; the no-registration variant is reported alongside).

Pure CPU. Usage, on the remote host:
  python answer_scaled.py --scale 0.9
  python answer_scaled.py --scale 1.1
  python answer_scaled.py --scale 0.9 --no-register
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402


import argparse
import json
import os
import sys

paths.use("scannet_suite")

import answer_ours_suite as ans  # noqa: E402
import register  # noqa: E402
from spatialmem import spatial_memory as sm  # noqa: E402

SR = paths.SUITE_RESULTS


def scale_memory(mem: sm.SceneMemory, s: float) -> sm.SceneMemory:
    """Multiply every metric quantity of the loaded memory by s, in place."""
    for w in mem.layout.walls:
        for k in ("x1", "y1", "z1", "x2", "y2", "z2", "height", "thickness"):
            w[k] = w[k] * s
    for group in (mem.layout.doors, mem.layout.windows, mem.layout.boxes,
                  getattr(mem, "sweep", []) or []):
        for o in group:
            o.cx *= s
            o.cy *= s
            o.cz *= s
            o.sx *= s
            o.sy *= s
            o.sz *= s
    return mem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--no-register", action="store_true",
                    help="freeze the reference run's transforms instead of "
                         "refitting, so the fit cannot absorb the scale")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tag = ("m" if args.scale < 1 else "p") + str(
        int(round(abs(args.scale - 1) * 100)))
    if args.no_register:
        tag += "_noreg"
    out_path = args.out or os.path.join(SR, f"ours_scale_{tag}_pred.json")

    subset = json.load(open(ans.SUBSET))
    all_gt = json.load(open(ans.GT_BOXES))
    gt_labels = ans.load_gt_labels()

    ref_tf = None
    if args.no_register:
        # Reuse the reference run's fitted transforms unchanged: register.fit
        # returns (tf, info); we bypass it by refitting once on the UNSCALED
        # memory and freezing the result for the scaled one.
        ref_tf = {}

    mems, out = {}, {"relation": [], "retrieval": [], "registration": {},
                     "scale": args.scale, "no_register": args.no_register}

    def memory(scene: str):
        if scene not in mems:
            mem = sm.SceneMemory(os.path.join(ans.SCENES_ROOT, scene))
            if args.no_register:
                ours = [(ans.norm(o.label), (o.cx, o.cy, o.cz))
                        for o in ans.all_objects(mem)]
                tf, info = register.fit(ours, gt_labels.get(scene, []))
                scale_memory(mem, args.scale)
            else:
                scale_memory(mem, args.scale)
                ours = [(ans.norm(o.label), (o.cx, o.cy, o.cz))
                        for o in ans.all_objects(mem)]
                tf, info = register.fit(ours, gt_labels.get(scene, []))
            out["registration"][scene] = info
            mems[scene] = (mem, tf)
        return mems[scene]

    for e in subset["relation"]:
        mem, _ = memory(e["scene"])
        pred, det = ans.predict_relation(mem, e)
        out["relation"].append({
            "key": e["key"], "scene": e["scene"],
            "answer_gt": e["answer_gt"], "answer_pred": pred,
            "correct": (pred == e["answer_gt"]),
            "relation_gt": e["relation_gt"], **det})

    for e in subset["retrieval"]:
        mem, tf = memory(e["scene"])
        raw = all_gt.get("scannet/" + e["scene"], [])
        boxes = (dict(enumerate(raw)) if isinstance(raw, list)
                 else {int(k): v for k, v in raw.items()})
        pred, det = ans.predict_retrieval(mem, e, boxes, tf, use_hint=True)
        out["retrieval"].append({"key": e["key"], "scene": e["scene"],
                                 "target_label": e["target_label"],
                                 "pred": pred, **det})

    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)

    rel = out["relation"]
    ret = out["retrieval"]
    print(f"scale={args.scale} no_register={args.no_register}")
    print("relation acc %.3f | SR@0.5 %.3f | SR@1.0 %.3f | parent %.3f"
          % (sum(r["correct"] for r in rel) / len(rel),
             sum(bool(r.get("sr_obj")) for r in ret) / len(ret),
             sum(bool(r.get("sr_obj_1m")) for r in ret) / len(ret),
             sum(bool(r.get("parent_correct")) for r in ret) / len(ret)))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
