#!/usr/bin/env python3
"""Apply the human audit verdicts to the suite ground truth.

The auditor reviewed a seeded sample of the auto-generated episodes and marked
each one correct, wrong/ambiguous, or skipped, and supplied colour attributes
that ScanNet does not annotate. This script:

  * writes an exclusion list of episode keys the auditor rejected,
  * injects the colour labels into the description ground truth,
  * reports generator precision (the fraction of sampled episodes confirmed).

Systems are then rescored on the audited subset by score_suite.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import glob
import json
import os
from collections import Counter

AUDIT = os.path.join(paths.AUDIT, "results")
GT = paths.SUITE_GT
SR = paths.SUITE_RESULTS
OUT = os.path.join(SR, "audit_applied.json")


def main():
    files = sorted(glob.glob(os.path.join(AUDIT, "audit_*_results.json")))
    if not files:
        raise SystemExit("no audit files under " + AUDIT)

    verdicts = {}
    for f in files:
        verdicts.update(json.load(open(f)))

    excluded, colours = [], {}
    stats = Counter()
    for key, v in verdicts.items():
        verdict = (v or {}).get("verdict")
        stats[verdict or "none"] += 1
        parts = key.split("|")
        kind = parts[1] if len(parts) > 1 else "?"
        stats["kind_" + kind] += 1
        if verdict in ("no", "skip"):
            excluded.append({"key": key, "verdict": verdict,
                             "note": (v or {}).get("corr", ""),
                             "kind": kind})
            stats["excluded_" + kind] += 1
        if (v or {}).get("color"):
            colours[key] = v["color"]

    audited = stats["ok"] + stats["no"]          # skips carry no judgement
    precision = stats["ok"] / audited if audited else float("nan")

    # inject colour labels into the description ground truth
    updated_files = 0
    for path in sorted(glob.glob(os.path.join(GT, "*_description.json"))):
        scene = os.path.basename(path)[:-len("_description.json")]
        eps = json.load(open(path))
        touched = False
        for e in eps:
            key = "|".join([scene, "desc", e.get("object", "")])
            if key in colours:
                e["color_gt"] = colours[key]
                e["needs_human_label"] = False
                e["color_source"] = "human_audit"
                touched = True
        if touched:
            json.dump(eps, open(path, "w"), indent=1)
            updated_files += 1

    payload = {
        "n_audit_files": len(files),
        "n_verdicts": len(verdicts),
        "verdict_counts": {k: v for k, v in stats.items()
                           if not k.startswith(("kind_", "excluded_"))},
        "per_kind": {k[5:]: v for k, v in stats.items() if k.startswith("kind_")},
        "excluded_per_kind": {k[9:]: v for k, v in stats.items()
                              if k.startswith("excluded_")},
        "generator_precision": round(precision, 4),
        "n_excluded": len(excluded),
        "n_colour_labels": len(colours),
        "description_files_updated": updated_files,
        "excluded": excluded,
    }
    json.dump(payload, open(OUT, "w"), indent=1)

    print("audit files            : %d" % len(files))
    print("verdicts               : %d (%s)" % (len(verdicts), dict(
        (k, v) for k, v in stats.items() if k in ("ok", "no", "skip"))))
    print("per kind               : %s" % payload["per_kind"])
    print("generator precision    : %.3f  (%d/%d confirmed)"
          % (precision, stats["ok"], audited))
    print("excluded episodes      : %d %s"
          % (len(excluded), payload["excluded_per_kind"]))
    print("colour labels injected : %d into %d description files"
          % (len(colours), updated_files))
    print("->", OUT)


if __name__ == "__main__":
    main()
