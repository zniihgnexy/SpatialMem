#!/usr/bin/env python3
"""Does accuracy degrade on longer videos?

The memory is built from a fixed budget of uniformly sampled frames, so a longer
capture receives sparser temporal coverage. This groups the VSI-Bench results by
video duration and reports the overall score and entity-resolution rate per
quartile, which is the check for whether the frame budget -- rather than scene
size -- is what caps coverage.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import json
import os
import random
import subprocess
from collections import defaultdict

import metrics as M  # noqa: E402

RUN = os.path.join(paths.OUTPUTS, "vsi_memory_answers_v2.jsonl")
VIDEOS = {"scannet": os.path.join(paths.VSI_VIDEO_ROOT, "scannet"),
          "scannetpp": os.path.join(paths.VSI_VIDEO_ROOT, "scannetpp"),
          "arkitscenes": os.path.join(paths.VSI_VIDEO_ROOT, "arkitscenes")}
QUESTIONS = paths.VSI_QUESTIONS
CACHE = os.path.join(paths.SUITE_RESULTS, "video_durations.json")
OUT = os.path.join(paths.SUITE_RESULTS, "duration_analysis.json")
CANON = {"object_rel_direction_easy": "object_rel_direction",
         "object_rel_direction_medium": "object_rel_direction",
         "object_rel_direction_hard": "object_rel_direction"}
NBOOT, SEED = 1000, 42


def durations(scene_to_ds):
    if os.path.isfile(CACHE):
        return json.load(open(CACHE))
    out = {}
    for scene, ds in scene_to_ds.items():
        path = os.path.join(VIDEOS[ds], scene + ".mp4")
        try:
            v = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", path],
                capture_output=True, text=True, timeout=30).stdout.strip()
            out[scene] = float(v)
        except Exception:
            pass
    json.dump(out, open(CACHE, "w"))
    return out


def macro(by_task):
    return 100.0 * sum(sum(v) / len(v) for v in by_task.values()) / len(by_task)


def boot_ci(by_task):
    rng = random.Random(SEED)
    samples = []
    for _ in range(NBOOT):
        acc = []
        for v in by_task.values():
            n = len(v)
            acc.append(sum(v[rng.randrange(n)] for _ in range(n)) / n)
        samples.append(100.0 * sum(acc) / len(acc))
    samples.sort()
    return samples[int(0.025 * NBOOT)], samples[int(0.975 * NBOOT)]


def main():
    scene_ds = {}
    for line in open(QUESTIONS):
        r = json.loads(line)
        scene_ds[r["scene_name"]] = r["dataset"]
    dur = durations(scene_ds)
    print("durations known for %d/%d scenes" % (len(dur), len(scene_ds)))

    per_scene = defaultdict(lambda: {"tasks": defaultdict(list), "res": []})
    for line in open(RUN):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        sc = r.get("scene_name")
        qt = r.get("question_type")
        if sc not in dur or qt is None:
            continue
        gt = r.get("gt") or r.get("ground_truth")
        pred = r.get("pred") if r.get("pred") is not None else r.get("prediction", "")
        per_scene[sc]["tasks"][CANON.get(qt, qt)].append(
            float(M.score_record(qt, str(gt), str(pred))))
        detail = r.get("detail")
        if isinstance(detail, str):
            try:
                detail = json.loads(detail.replace("'", '"'))
            except Exception:
                detail = {}
        if isinstance(detail, dict) and isinstance(detail.get("entities"), dict):
            for v in detail["entities"].values():
                per_scene[sc]["res"].append(1.0 if v else 0.0)

    scenes = sorted(per_scene, key=lambda s: dur[s])
    q = len(scenes) // 4
    groups = [("Q1 shortest", scenes[:q]), ("Q2", scenes[q:2 * q]),
              ("Q3", scenes[2 * q:3 * q]), ("Q4 longest", scenes[3 * q:])]
    report = {}
    print("\n%-12s %-14s %-24s %-16s %s"
          % ("quartile", "duration (s)", "overall", "entity resolved", "scenes"))
    for name, group in groups:
        by_task = defaultdict(list)
        res = []
        for sc in group:
            for t, v in per_scene[sc]["tasks"].items():
                by_task[t].extend(v)
            res.extend(per_scene[sc]["res"])
        lo, hi = boot_ci(by_task)
        ds = [dur[s] for s in group]
        rate = sum(res) / len(res) if res else float("nan")
        report[name] = {"n_scenes": len(group),
                       "duration_range_s": [round(min(ds), 1), round(max(ds), 1)],
                       "overall": round(macro(by_task), 2),
                       "ci": [round(lo, 2), round(hi, 2)],
                       "entity_resolved": round(rate, 3),
                       "n_questions": sum(len(v) for v in by_task.values())}
        print("%-12s %-14s %6.2f [%5.2f,%5.2f]   %14.3f   %d"
              % (name, "%.0f-%.0f" % (min(ds), max(ds)), macro(by_task), lo, hi,
                 rate, len(group)))
    json.dump(report, open(OUT, "w"), indent=1)
    print("\n->", OUT)


if __name__ == "__main__":
    main()
