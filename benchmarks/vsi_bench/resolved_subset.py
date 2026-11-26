#!/usr/bin/env python3
"""Split the VSI-Bench metric tasks by whether the memory resolved the entities.

How are the metric questions answered for the 44% of entities
that do not resolve to a memory object: if those fall back to an estimate, the
headline metric scores partly measure the fallback rather than the memory. Each
stored answer records the handler that produced it and the entity mapping it
used, so the two populations can be separated exactly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
from collections import defaultdict

import metrics as M  # noqa: E402

RUN = os.path.join(paths.OUTPUTS, "vsi_memory_answers_v2.jsonl")
OUT = os.path.join(paths.SUITE_RESULTS, "resolved_subset.json")
METRIC_TASKS = ["object_abs_distance", "object_size_estimation",
                "room_size_estimation", "object_counting"]
NBOOT, SEED = 1000, 42


def ci(vals):
    if not vals:
        return (float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(SEED)
    n = len(vals)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(NBOOT))
    return (100 * sum(vals) / n, 100 * boots[int(0.025 * NBOOT)],
            100 * boots[int(0.975 * NBOOT)], n)


def resolved(rec):
    """True when the answer came from geometry over matched memory objects."""
    handler = rec.get("handler", "")
    if "llm" in handler or "fallback" in handler:
        return False
    detail = rec.get("detail")
    if isinstance(detail, str):
        try:
            detail = json.loads(detail.replace("'", '"'))
        except Exception:
            detail = {}
    if isinstance(detail, dict):
        if detail.get("absent"):
            return False
        ents = detail.get("entities")
        if isinstance(ents, dict) and ents:
            return all(bool(v) for v in ents.values())
    return True


def main():
    groups = defaultdict(lambda: {"res": [], "unres": []})
    handlers = defaultdict(lambda: defaultdict(int))
    with open(RUN) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qt = r.get("question_type")
            if qt not in METRIC_TASKS:
                continue
            gt = r.get("gt") or r.get("ground_truth")
            pred = r.get("pred") if r.get("pred") is not None else r.get("prediction", "")
            score = float(M.score_record(qt, str(gt), str(pred)))
            key = "res" if resolved(r) else "unres"
            groups[qt][key].append(score)
            handlers[qt][r.get("handler", "?")] += 1

    report = {}
    print("%-26s %-26s %-26s %s" % ("task", "entities resolved",
                                    "not resolved", "share resolved"))
    for qt in METRIC_TASKS:
        g = groups[qt]
        a, b = ci(g["res"]), ci(g["unres"])
        share = a[3] / max(1, a[3] + b[3])
        report[qt] = {"resolved": list(a), "unresolved": list(b),
                      "share_resolved": round(share, 3),
                      "handlers": dict(handlers[qt])}
        f = lambda t: "--" if t[3] == 0 else "%5.1f [%4.1f,%4.1f] n=%d" % t
        print("%-26s %-26s %-26s %.0f%%" % (qt, f(a), f(b), 100 * share))
    json.dump(report, open(OUT, "w"), indent=1)
    print("\nhandlers per task:")
    for qt in METRIC_TASKS:
        print(" ", qt, dict(handlers[qt]))
    print("\n->", OUT)


if __name__ == "__main__":
    main()
