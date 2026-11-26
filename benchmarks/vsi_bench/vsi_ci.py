#!/usr/bin/env python3
"""Bootstrap confidence intervals for the VSI-Bench results.

Re-scores every stored answer with the official vendored metric functions, then
resamples questions to put intervals on the per-task means and the overall
score. Aggregation follows the benchmark: the three relative-direction
difficulties each contribute their own mean, and the overall score is the
unweighted mean of the eight canonical task means -- so the bootstrap resamples
within each difficulty and then averages, rather than pooling questions.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
from collections import defaultdict

import metrics as M  # noqa: E402  (official vendored metric functions)

OUTDIR = paths.OUTPUTS
RUNS = {
    "SpatialMem": "vsi_memory_answers_v2.jsonl",
    "SpatialMem w/o sweep": "vsi_memory_answers_nosweep.jsonl",
    "LLaVA-Video-7B (ours)": "vsi_frames_llava_video_7b_qwen2.jsonl",
}
OUT = os.path.join(paths.SUITE_RESULTS, "vsi_ci.json")
NBOOT, SEED = 1000, 42
CANON = {"object_rel_direction_easy": "object_rel_direction",
         "object_rel_direction_medium": "object_rel_direction",
         "object_rel_direction_hard": "object_rel_direction"}


def per_subtype_scores(path):
    """question_type -> [score per question], using the official scorer."""
    out = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qtype = r.get("question_type") or r.get("qtype")
            gt = r.get("gt") or r.get("ground_truth")
            pred = r.get("pred")
            if pred is None:
                pred = r.get("prediction")
            if pred is None:
                pred = r.get("answer", "")
            if qtype is None or gt is None:
                continue
            out[qtype].append(float(M.score_record(qtype, str(gt), str(pred))))
    return out


def grouped(raw):
    """canonical task -> [per-subtype value lists]."""
    g = defaultdict(list)
    for qtype, vals in sorted(raw.items()):
        g[CANON.get(qtype, qtype)].append(vals)
    return dict(g)


def mean_of(buckets):
    return sum(sum(b) / len(b) for b in buckets) / len(buckets)


def boot(buckets, rng):
    ms = []
    for b in buckets:
        n = len(b)
        ms.append(sum(b[rng.randrange(n)] for _ in range(n)) / n)
    return sum(ms) / len(ms)


def interval(samples):
    samples.sort()
    return samples[int(0.025 * NBOOT)], samples[int(0.975 * NBOOT)]


def main():
    report = {}
    for name, fn in RUNS.items():
        path = os.path.join(OUTDIR, fn)
        if not os.path.isfile(path):
            print("skip (missing):", fn)
            continue
        tasks = grouped(per_subtype_scores(path))
        rng = random.Random(SEED)
        rows = {}
        for task, buckets in sorted(tasks.items()):
            lo, hi = interval([boot(buckets, rng) for _ in range(NBOOT)])
            rows[task] = {"mean": round(100 * mean_of(buckets), 2),
                          "lo": round(100 * lo, 2), "hi": round(100 * hi, 2),
                          "n": sum(len(b) for b in buckets)}
        names = sorted(tasks)
        rng = random.Random(SEED + 1)
        samples = [sum(boot(tasks[t], rng) for t in names) / len(names)
                   for _ in range(NBOOT)]
        lo, hi = interval(samples)
        rows["overall"] = {
            "mean": round(100 * sum(mean_of(tasks[t]) for t in names)
                          / len(names), 2),
            "lo": round(100 * lo, 2), "hi": round(100 * hi, 2),
            "n": sum(len(b) for t in names for b in tasks[t])}
        report[name] = rows
        print("\n%s" % name)
        for t, r in rows.items():
            print("  %-28s %6.2f [%6.2f,%6.2f] n=%d"
                  % (t, r["mean"], r["lo"], r["hi"], r["n"]))
    json.dump(report, open(OUT, "w"), indent=1)
    print("\n->", OUT)


if __name__ == "__main__":
    main()
