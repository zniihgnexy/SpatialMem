#!/usr/bin/env python3
"""Score the baselines on exactly the episodes our system resolves.

Reporting our accuracy over resolvable episodes against a baseline's accuracy
over all episodes compares two different question sets. Our answerer abstains and
the baselines never do, so the honest comparison restricts every system to the
episodes a given memory could resolve. Each of our two memories yields its own
subset, so each gets its own column of baseline numbers.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
import re

SR = paths.SUITE_RESULTS
SUBSET = os.path.join(SR, "eval_subset.json")
AUDIT = os.path.join(SR, "audit_applied.json")
BASE_RAW = os.path.join(SR, "baselines_raw.jsonl")
CG_DIR = os.path.join(paths.CG, "answers")
OUT = os.path.join(SR, "matched_subset.json")
MODELS = {"gpt4o": "GPT-4o", "gemini": "Gemini-2.5-Flash",
          "qwen": "Qwen2.5-VL-72B", "gpt4omini": "GPT-4o-mini"}
YES = re.compile(r"\b(yes|yeah|correct|true)\b", re.I)
NO = re.compile(r"\b(no|not|isn'?t|false|incorrect)\b", re.I)


def ci(vals, n_boot=1000, seed=42):
    if not vals:
        return (float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(seed)
    n = len(vals)
    b = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
               for _ in range(n_boot))
    return (sum(vals) / n, b[int(0.025 * n_boot)], b[int(0.975 * n_boot)], n)


def fmt(t):
    return "--" if t[3] == 0 else "%.3f [%.3f,%.3f] n=%d" % t


def parse_yes_no(text):
    t = (text or "").strip()
    if not t or t.startswith("Error"):
        return None
    for probe in (t[:40], t):
        if YES.search(probe):
            return "yes"
        if NO.search(probe):
            return "no"
    return None


def main():
    excl = set()
    if os.path.isfile(AUDIT):
        excl = {e["key"] for e in json.load(open(AUDIT)).get("excluded", [])
                if e.get("kind") == "rel"}
    subset = json.load(open(SUBSET))
    rel = [e for e in subset["relation"] if e["key"] not in excl]
    gt = {e["key"]: e["answer_gt"] for e in rel}
    query_of = {e["key"]: (e["scene"], e["query"].strip()) for e in rel}

    resolvable = {}
    for name, path in (("SpatialMem", "ours_pred.json"),
                       ("SpatialMem-RGBD", "ours_rgbd_pred.json")):
        p = os.path.join(SR, path)
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        keys = {r["key"] for r in d["relation"]
                if r["key"] in gt and not r.get("absent")}
        correct = {r["key"]: bool(r.get("correct")) for r in d["relation"]}
        resolvable[name] = (keys, correct)

    cg = {}
    for f in sorted(os.listdir(CG_DIR)):
        if not f.endswith("_relation_pred.json"):
            continue
        scene = f[:-len("_relation_pred.json")]
        for e in json.load(open(os.path.join(CG_DIR, f))):
            cg[(scene, (e.get("query") or "").strip())] = bool(e.get("correct"))
    mllm = {}
    for line in open(BASE_RAW):
        try:
            r = json.loads(line)
        except Exception:
            continue
        mllm.setdefault(r["model"], {})[r["key"]] = r["answer"]

    report, rows = {}, []
    for ours, (keys, correct) in resolvable.items():
        share = len(keys) / len(rel)
        col = {"n_resolvable": len(keys), "n_total": len(rel),
               "share": round(share, 3),
               ours: list(ci([1.0 if correct[k] else 0.0 for k in keys]))}
        cg_vals = [1.0 if cg[query_of[k]] else 0.0 for k in keys
                   if query_of[k] in cg]
        col["ConceptGraphs"] = list(ci(cg_vals))
        for mk, disp in MODELS.items():
            got = mllm.get(mk, {})
            col[disp] = list(ci([1.0 if parse_yes_no(got.get(k)) == gt[k] else 0.0
                                 for k in keys]))
        report[ours] = col
        rows.append((ours, col))

    json.dump(report, open(OUT, "w"), indent=2)
    for ours, col in rows:
        print("\n=== episodes resolvable by %s: %d/%d (%.1f%%) ==="
              % (ours, col["n_resolvable"], col["n_total"], 100 * col["share"]))
        for name in [ours, "ConceptGraphs"] + list(MODELS.values()):
            if name in col:
                print("  %-20s %s" % (name, fmt(tuple(col[name]))))
    print("\n->", OUT)


if __name__ == "__main__":
    main()
