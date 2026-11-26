#!/usr/bin/env python3
"""Per-query index-scan latency over the OpenEQA retrieval path (no API, CPU only)."""
import collections, json, os, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import answer_openeqa as A
from serialize_memory import load_memory

def pctl(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]

def nodes(mem):
    n = len(getattr(mem, "sweep", []) or [])
    lay = getattr(mem, "layout", None)
    for attr in ("walls", "doors", "windows", "boxes"):
        v = getattr(lay, attr, None)
        if v is not None:
            n += len(v)
    return n

questions = A.load_questions(A.DEFAULT_QUESTIONS, A.DEFAULT_SCENES_ROOT)
by_scene = collections.defaultdict(list)
for q in questions:
    by_scene[q["scene_dir"]].append(q["question"])

load_ms, sel_ms, per_scene = [], [], []
for sdir, qlist in sorted(by_scene.items()):
    t0 = time.perf_counter()
    mem = load_memory(sdir)
    load_ms.append((time.perf_counter() - t0) * 1e3)
    n = nodes(mem)
    ts = []
    for question in qlist:
        t0 = time.perf_counter()
        A.select_evidence_frames(mem, question, 8)
        ts.append((time.perf_counter() - t0) * 1e3)
    sel_ms.extend(ts)
    per_scene.append((n, statistics.median(ts)))

per_scene.sort()
half = len(per_scene) // 2
lo = [t for _, t in per_scene[:half]]
hi = [t for _, t in per_scene[half:]]
out = dict(
    scenes=len(by_scene), queries=len(sel_ms),
    load_median_ms=round(statistics.median(load_ms), 2),
    load_p95_ms=round(pctl(load_ms, 95), 2),
    sel_median_ms=round(statistics.median(sel_ms), 3),
    sel_p95_ms=round(pctl(sel_ms, 95), 3),
    nodes_min=per_scene[0][0], nodes_max=per_scene[-1][0],
    nodes_median=per_scene[half][0],
    sel_median_small_half_ms=round(statistics.median(lo), 3),
    sel_median_large_half_ms=round(statistics.median(hi), 3),
)
print(json.dumps(out, indent=1))
