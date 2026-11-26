#!/usr/bin/env python3
"""Retrieval success split by whether the scoring-time frame fit converged.

The RGB-only row is charged for a per-scene similarity fit that the privileged
baseline never needs. Splitting by the fit residual separates the two failure
sources: on scenes where the fit converges the remaining error is the memory's,
and on the rest it is dominated by the alignment.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random

SR = paths.SUITE_RESULTS
THR = 0.6


def ci(vals, n_boot=1000, seed=42):
    if not vals:
        return (float("nan"),) * 3 + (0,)
    rng = random.Random(seed)
    n = len(vals)
    b = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
               for _ in range(n_boot))
    return (sum(vals) / n, b[int(0.025 * n_boot)], b[int(0.975 * n_boot)], n)


def main():
    excl = {e["key"] for e in json.load(open(os.path.join(SR, "audit_applied.json")))
            .get("excluded", []) if e.get("kind") == "ret"}
    d = json.load(open(os.path.join(SR, "ours_pred.json")))
    reg = d["registration"]
    conv = {s for s, v in reg.items()
            if v.get("median_residual_m") is not None
            and v["median_residual_m"] <= THR}
    ret = [r for r in d["retrieval"]
           if not any(r["key"].startswith(p) for p in excl)]
    groups = {"fit converged (<=%.1f m)" % THR: [], "fit failed": []}
    for r in ret:
        k = ("fit converged (<=%.1f m)" % THR if r["scene"] in conv
             else "fit failed")
        groups[k].append(1.0 if r.get("sr_obj") else 0.0)

    rgbd = json.load(open(os.path.join(SR, "ours_rgbd_pred.json")))
    rd = [1.0 if r.get("sr_obj") else 0.0 for r in rgbd["retrieval"]
          if not any(r["key"].startswith(p) for p in excl)]

    out = {"threshold_m": THR, "converged_scenes": sorted(conv),
           "groups": {k: list(ci(v)) for k, v in groups.items()},
           "matched_input_all_scenes": list(ci(rd))}
    json.dump(out, open(os.path.join(SR, "converged_split.json"), "w"), indent=1)
    print("converged scenes: %d/%d" % (len(conv), len(reg)))
    for k, v in out["groups"].items():
        t = tuple(v)
        print("  RGB-only, %-26s SR_obj %.3f [%.3f,%.3f] n=%d" % ((k,) + t))
    t = tuple(out["matched_input_all_scenes"])
    print("  matched input, all scenes      SR_obj %.3f [%.3f,%.3f] n=%d" % t)


if __name__ == "__main__":
    main()
