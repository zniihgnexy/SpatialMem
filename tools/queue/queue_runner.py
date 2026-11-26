#!/usr/bin/env python3
"""Tiny multi-GPU job queue for building many scenes (stdlib only).

Jobs live in <work>/queue/jobs.jsonl, one JSON object per line:
  {"id": "build_scene0207_02", "cmd": "bash ... {gpu} ...", "status": "pending"}
The literal token {gpu} in cmd is replaced with the assigned GPU at launch.

Run it in tmux or screen; every cycle (60 s) it
  - reaps finished jobs (pid gone -> reads <log>.rc for the exit status),
  - finds free GPUs among the allowed ones (a GPU that other processes already
    occupy with more than 2 GB is skipped, never contended),
  - launches one pending job per free GPU.

Allowed GPUs, re-read every cycle so the set can be changed while running:
  1. <work>/queue/allowed_gpus.txt   (whitespace-separated indices), else
  2. the SPATIALMEM_GPUS environment variable ("0,1,3"), else
  3. every GPU nvidia-smi reports.

Add jobs with enqueue.py.  State is rewritten atomically under a file lock.
"""
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

QDIR = paths.QUEUE
JOBS = os.path.join(QDIR, "jobs.jsonl")
LOCK = os.path.join(QDIR, ".lock")
LOGDIR = paths.LOGS
ALLOWED_FILE = os.path.join(QDIR, "allowed_gpus.txt")

FOREIGN_MEM_MIB = 2000  # a GPU with >this used by non-queue procs is off-limits
CYCLE_S = 60


def gpu_snapshot():
    """index -> used memory in MiB, for every GPU nvidia-smi reports."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=30)
    except Exception:
        return {}
    snap = {}
    for line in out.strip().splitlines():
        idx, used = line.split(",")
        snap[int(idx)] = int(used)
    return snap


def allowed_gpus(snapshot):
    try:
        txt = open(ALLOWED_FILE).read()
        gpus = sorted({int(t) for t in txt.split() if t.strip().isdigit()})
        if gpus:
            return gpus
    except OSError:
        pass
    env = os.environ.get("SPATIALMEM_GPUS", "")
    gpus = sorted({int(t) for t in env.replace(",", " ").split() if t.isdigit()})
    return gpus or sorted(snapshot)


def gpu_uuid(idx):
    """nvidia-smi index -> UUID, for CUDA_VISIBLE_DEVICES.

    When a card is in an error state, CUDA enumeration and nvidia-smi indices
    stop agreeing and an integer index can select the wrong (or no) device.
    UUIDs are immune to enumeration order.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout
        for line in out.strip().split("\n"):
            i, u = [t.strip() for t in line.split(",")]
            if int(i) == idx:
                return u
    except Exception:
        pass
    return str(idx)


def locked(fn):
    def wrap(*a, **k):
        os.makedirs(QDIR, exist_ok=True)
        with open(LOCK, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                return fn(*a, **k)
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
    return wrap


def read_jobs():
    if not os.path.isfile(JOBS):
        return []
    out = []
    for line in open(JOBS):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def write_jobs(jobs):
    tmp = JOBS + ".tmp"
    with open(tmp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    os.replace(tmp, JOBS)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, TypeError):
        return False
    except PermissionError:
        return True


@locked
def cycle():
    jobs = read_jobs()
    changed = False

    # reap
    ours_on_gpu = {}
    for j in jobs:
        if j.get("status") == "running":
            if pid_alive(j.get("pid")):
                ours_on_gpu[j["gpu"]] = j["id"]
            else:
                rc_file = j["log"] + ".rc"
                rc = None
                if os.path.isfile(rc_file):
                    try:
                        rc = int(open(rc_file).read().strip())
                    except ValueError:
                        rc = -1
                j["status"] = "done" if rc == 0 else "failed"
                j["rc"] = rc
                j["t_end"] = int(time.time())
                changed = True

    # free GPUs: allowed, not ours, not busy with someone else's process
    snap = gpu_snapshot()
    free = [g for g in allowed_gpus(snap)
            if g not in ours_on_gpu and snap.get(g, 10**9) < FOREIGN_MEM_MIB]

    # launch
    pending = [j for j in jobs if j.get("status") == "pending"]
    for gpu, job in zip(free, pending):
        log = job.get("log") or os.path.join(LOGDIR, f"{job['id']}.log")
        cmd = job["cmd"].replace("{gpu}", gpu_uuid(gpu))
        wrapped = f"({cmd}); echo $? > {shlex.quote(log)}.rc"
        with open(log, "a") as lf:
            p = subprocess.Popen(["bash", "-c", wrapped], stdout=lf,
                                 stderr=subprocess.STDOUT,
                                 start_new_session=True)
        job.update(status="running", gpu=gpu, pid=p.pid, log=log,
                   t_start=int(time.time()))
        print(f"[queue] launched {job['id']} on GPU {gpu} pid {p.pid}", flush=True)
        changed = True

    if changed:
        write_jobs(jobs)
    counts = {}
    for j in jobs:
        counts[j["status"]] = counts.get(j["status"], 0) + 1
    print(f"[queue] {time.strftime('%H:%M:%S')} {counts} free_gpus={free}", flush=True)
    return counts


if __name__ == "__main__":
    os.makedirs(LOGDIR, exist_ok=True)
    once = "--once" in sys.argv
    while True:
        try:
            cycle()
        except Exception as e:
            print(f"[queue] cycle error: {e}", flush=True)
        if once:
            break
        time.sleep(CYCLE_S)
