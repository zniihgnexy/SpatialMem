#!/usr/bin/env python3
"""Add jobs to the GPU queue (safe while queue_runner.py is running).

Usage:
  enqueue.py build <scene> <video_path> [n_frames]   one memory-build job
  enqueue.py vsi                                     every VSI-Bench scene not built yet
  enqueue.py openeqa                                 every OpenEQA ScanNet scene not built yet
  enqueue.py sweeps [extra sweep_scene.py args...]   detection sweep for built scenes lacking one
  enqueue.py cmd <id> '<shell command with {gpu}>'   arbitrary job
  enqueue.py list                                    show queue state

A scene counts as built when <scenes>/<scene>/build_report.json says "ok".
Videos are looked up under VSI_VIDEO_ROOT/<dataset>/<scene>.mp4 and
OPENEQA_VIDEO_ROOT/<scene>.mp4 (see spatialmem/paths.py).
"""
import fcntl
import json
import os
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

QDIR = paths.QUEUE
JOBS = os.path.join(QDIR, "jobs.jsonl")
LOCK = os.path.join(QDIR, ".lock")
LOGDIR = paths.LOGS
BUILD = os.path.join(paths.REPO_ROOT, "pipeline", "build_scene.sh")
SWEEP = os.path.join(paths.REPO_ROOT, "pipeline", "sweep_scene.py")


def append(job):
    os.makedirs(QDIR, exist_ok=True)
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        existing = set()
        if os.path.isfile(JOBS):
            for line in open(JOBS):
                if line.strip():
                    existing.add(json.loads(line)["id"])
        if job["id"] in existing:
            print(f"skip (exists): {job['id']}")
            return False
        with open(JOBS, "a") as f:
            f.write(json.dumps(job, ensure_ascii=False) + "\n")
        print(f"queued: {job['id']}")
        return True


def build_ok(scene):
    report = os.path.join(paths.SCENES_ROOT, scene, "build_report.json")
    try:
        return json.load(open(report)).get("status") == "ok"
    except (OSError, ValueError):
        return False


def enqueue_build(scene, video, n_frames="64"):
    # stage 6 (the sweep) is part of build_scene.sh unless SWEEP=0 is exported
    return append({
        "id": f"build_{scene}",
        "cmd": (f"bash {shlex.quote(BUILD)} {shlex.quote(scene)} "
                f"{shlex.quote(video)} {{gpu}} {shlex.quote(str(n_frames))}"),
        "status": "pending",
        "log": os.path.join(LOGDIR, f"build_{scene}.log"),
    })


def vsi_scenes():
    seen = {}
    with open(paths.VSI_QUESTIONS) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                seen[r["scene_name"]] = r["dataset"]
    return [(scene, os.path.join(paths.VSI_VIDEO_ROOT, dataset, scene + ".mp4"))
            for scene, dataset in sorted(seen.items())]


def openeqa_scenes():
    scenes = set()
    for q in json.load(open(paths.OPENEQA_QUESTIONS)):
        episode = q.get("episode_history", "")
        if "-scannet-" in episode:
            scenes.add(episode.split("-scannet-")[1])
    return [(s, os.path.join(paths.OPENEQA_VIDEO_ROOT, s + ".mp4"))
            for s in sorted(scenes)]


def enqueue_benchmark(pairs):
    queued = built = missing = 0
    for scene, video in pairs:
        if build_ok(scene):
            built += 1
        elif not os.path.isfile(video):
            missing += 1
            print(f"no video: {video}")
        elif enqueue_build(scene, video):
            queued += 1
    print(f"{queued} queued, {built} already built, {missing} without a video")


def enqueue_sweeps(extra):
    n = 0
    for scene in sorted(os.listdir(paths.SCENES_ROOT)):
        scene_dir = os.path.join(paths.SCENES_ROOT, scene)
        if not build_ok(scene):
            continue
        sweep_file = os.path.join(scene_dir, f"{scene}_sweep_objects.json")
        try:
            if json.load(open(sweep_file)).get("sweep_version") == "v2":
                continue
        except (OSError, ValueError):
            pass
        python = os.environ.get("PY_PERCEPTION", "python")
        cmd = (f"CUDA_VISIBLE_DEVICES={{gpu}} {shlex.quote(python)} {shlex.quote(SWEEP)} "
               f"--scene_dir {shlex.quote(scene_dir)} {' '.join(extra)}").strip()
        n += bool(append({"id": f"sweep_{scene}", "cmd": cmd, "status": "pending",
                          "log": os.path.join(LOGDIR, f"sweep_{scene}.log")}))
    print(f"enqueued {n} sweep jobs")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    mode = sys.argv[1]
    if mode == "build" and len(sys.argv) >= 4:
        enqueue_build(sys.argv[2], sys.argv[3],
                      sys.argv[4] if len(sys.argv) > 4 else "64")
    elif mode == "vsi":
        enqueue_benchmark(vsi_scenes())
    elif mode == "openeqa":
        enqueue_benchmark(openeqa_scenes())
    elif mode == "sweeps":
        enqueue_sweeps(sys.argv[2:])
    elif mode == "cmd" and len(sys.argv) >= 4:
        append({"id": sys.argv[2], "cmd": sys.argv[3], "status": "pending",
                "log": os.path.join(LOGDIR, f"{sys.argv[2]}.log")})
    elif mode == "list":
        if os.path.isfile(JOBS):
            for line in open(JOBS):
                j = json.loads(line)
                print(f"{j['status']:8s} gpu{j.get('gpu', '-')} {j['id']}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
