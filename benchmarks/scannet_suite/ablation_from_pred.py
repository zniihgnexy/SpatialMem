#!/usr/bin/env python3
"""Anchor ablation and registration summary, both read from the prediction files.

The ablation variants are recorded by the answerer on the same episode, with the
same matched object and the same scoring-time transform, so the full row here is
the headline number rather than a re-derivation of it. It also summarises the
per-scene similarity fit (scale and residual), which is what charges alignment
error against each input condition.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
import statistics as st

SR = paths.SUITE_RESULTS
AUDIT = os.path.join(SR, "audit_applied.json")
OUT = os.path.join(SR, "anchor_ablation.json")
VARIANTS = [("full", "parent_correct"),
            ("no_walls", "parent_correct_no_walls"),
            ("flat", "parent_correct_flat")]


def ci(vals, n_boot=1000, seed=42):
    if not vals:
        return (float("nan"),) * 3 + (0,)
    rng = random.Random(seed)
    n = len(vals)
    b = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
               for _ in range(n_boot))
    return (sum(vals) / n, b[int(0.025 * n_boot)], b[int(0.975 * n_boot)], n)


def fmt(t):
    return "--" if t[3] == 0 else "%.3f [%.3f,%.3f]" % t[:3]


def excluded():
    if not os.path.isfile(AUDIT):
        return set()
    d = json.load(open(AUDIT))
    return {e["key"] for e in d.get("excluded", []) if e.get("kind") == "ret"}


def main():
    excl = excluded()
    report = {}
    for name, path in (("SpatialMem", "ours_pred.json"),
                       ("SpatialMem-RGBD", "ours_rgbd_pred.json")):
        d = json.load(open(os.path.join(SR, path)))
        ret = [r for r in d["retrieval"]
               if not any(r["key"].startswith(p) for p in excl)]
        row = {"n": len(ret),
               "sr_obj": list(ci([1.0 if r.get("sr_obj") else 0.0 for r in ret])),
               "sr_obj_1m": list(ci([1.0 if r.get("sr_obj_1m") else 0.0
                                     for r in ret]))}
        for label, field in VARIANTS:
            row[label] = list(ci([1.0 if r.get(field) else 0.0 for r in ret]))
        reg = d.get("registration", {})
        sc = [v["scale"] for v in reg.values() if "scale" in v]
        res = [v["median_residual_m"] for v in reg.values()
               if v.get("median_residual_m") is not None]
        if not sc:
            # The matched-input memories are native to the ScanNet GT frame, so
            # no scoring-time alignment is fitted for them at all.
            row["registration"] = {"n_scenes": 0, "note": "not applicable"}
            report[name] = row
            continue
        row["registration"] = {
            "n_scenes": len(sc),
            "scale_min": round(min(sc), 3), "scale_max": round(max(sc), 3),
            "scale_median": round(st.median(sc), 3),
            "scale_iqr": [round(st.quantiles(sc, n=4)[0], 3),
                          round(st.quantiles(sc, n=4)[2], 3)],
            "residual_median_m": round(st.median(res), 3),
            "residual_max_m": round(max(res), 3),
            "n_converged": sum(1 for v in res if v <= 0.6),
            "per_scene": {s: {"scale": v.get("scale"),
                              "yaw_deg": v.get("yaw_deg"),
                              "residual_m": v.get("median_residual_m")}
                          for s, v in reg.items()}}
        report[name] = row

    json.dump(report, open(OUT, "w"), indent=1)
    print("%-18s %-8s %-22s %-22s %-22s %-22s %s"
          % ("memory", "n", "SR_obj@0.5m", "SR_obj@1.0m", "Acc_parent full",
             "no_walls", "flat"))
    for name, row in report.items():
        print("%-18s %-8d %-22s %-22s %-22s %-22s %s"
              % (name, row["n"], fmt(tuple(row["sr_obj"])),
                 fmt(tuple(row["sr_obj_1m"])), fmt(tuple(row["full"])),
                 fmt(tuple(row["no_walls"])), fmt(tuple(row["flat"]))))
    print("\nscoring-time similarity fit (charged against us, not the baseline):")
    for name, row in report.items():
        r = row["registration"]
        if not r.get("n_scenes"):
            print("  %-18s not applicable (memory native to the GT frame)" % name)
            continue
        print("  %-18s scale median %.3f (IQR %.3f-%.3f, range %.3f-%.3f) | "
              "residual median %.2f m, max %.2f m | %d/%d scenes converge (<=0.6 m)"
              % (name, r["scale_median"], r["scale_iqr"][0], r["scale_iqr"][1],
                 r["scale_min"], r["scale_max"], r["residual_median_m"],
                 r["residual_max_m"], r["n_converged"], r["n_scenes"]))
    print("\n->", OUT)


if __name__ == "__main__":
    main()
