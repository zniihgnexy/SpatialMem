#!/usr/bin/env python3
"""Frame-based MLLM baselines on the 12-scene ScanNet suite subset (T1).

Reuses the June harness's OpenRouter transport and frame sampling
(eval/run_baselines.py) so the protocol matches the existing paper numbers:
8 uniformly sampled frames per scene, 512 px, one query per episode.

Relation probes are asked as the SAME balanced yes/no question our system and
ConceptGraphs answer, so that column is directly comparable. Retrieval is asked
as presence + location in words: a frame-based model cannot return a 3D
instance, so it is scored as presence detection and reported in its own column
(instance-level SR_obj stays "--" for these models).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

paths.use("egocentric")  # OpenRouter transport and frame sampling
import run_baselines as rb  # noqa: E402  (transport + frame sampling)

SUBSET = os.path.join(paths.SUITE_RESULTS, "eval_subset.json")
SCENES_ROOT = paths.SCENES_ROOT
RAW = os.path.join(paths.SUITE_RESULTS, "baselines_raw.jsonl")


def build_jobs(subset, models, done):
    jobs = []
    for e in subset["relation"]:
        q = ("These are frames of ONE indoor room. " + e["query"] +
             " Answer with exactly one word: yes or no.")
        for m in models:
            if (m, e["key"]) not in done:
                jobs.append((m, e["scene"], "relation", e["key"], q))
    for e in subset["retrieval"]:
        label = e["target_label"].replace("_", " ")
        q = ("These are frames of ONE indoor room. Is there a " + label +
             " in this room? Answer 'yes' or 'no', then in one sentence say "
             "where it is.")
        for m in models:
            if (m, e["key"]) not in done:
                jobs.append((m, e["scene"], "retrieval", e["key"], q))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt4o,gemini,qwen,gpt4omini")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rb.load_env()
    subset = json.load(open(SUBSET))
    models = a.models.split(",")

    done = set()
    if os.path.exists(RAW):
        for line in open(RAW):
            try:
                r = json.loads(line)
                done.add((r["model"], r["key"]))
            except Exception:
                pass

    scenes = sorted({e["scene"] for e in subset["relation"]} |
                    {e["scene"] for e in subset["retrieval"]})
    frames = {s: rb.sample_frames(os.path.join(SCENES_ROOT, s), a.frames)
              for s in scenes}
    print("scenes %d, frames/scene %s" % (
        len(scenes), sorted({len(v) for v in frames.values()})), flush=True)

    jobs = build_jobs(subset, models, done)
    if a.limit:
        jobs = jobs[:a.limit]
    print("jobs %d (resumed %d)" % (len(jobs), len(done)), flush=True)

    n = fails = 0
    with open(RAW, "a") as fout, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(rb.call_model, m, q, frames[s]): (m, s, t, k)
                for m, s, t, k, q in jobs}
        for fut in as_completed(futs):
            m, s, t, k = futs[fut]
            try:
                ans = fut.result()
            except Exception as exc:
                ans = "Error: %s" % exc
            if ans.startswith("Error") or "No parts" in ans:
                fails += 1
            fout.write(json.dumps({"model": m, "scene": s, "task": t,
                                   "key": k, "answer": ans}) + "\n")
            fout.flush()
            n += 1
            if n % 100 == 0:
                print("  [%d/%d] fails=%d last=%r" % (n, len(jobs), fails,
                                                      ans[:70]), flush=True)
    print("done: %d answers (%d failed) -> %s" % (n, fails, RAW), flush=True)


if __name__ == "__main__":
    main()
