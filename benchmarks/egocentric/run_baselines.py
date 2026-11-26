#!/usr/bin/env python3
"""
Run VLM baselines on the GT eval queries (the real CP-B contrast).

All models are reached through OpenRouter (OPENROUTER_API_KEY). Each scene's
frames are sampled evenly and sent with the GT-derived question. Raw answers
append to <work>/egocentric/pred/baselines_raw.jsonl (resumable).

  python eval/run_baselines.py --smoke              # 1 episode/model/provider sanity
  python eval/run_baselines.py                      # full run (background)
  python eval/run_baselines.py --models gpt4o,gemini --scenes ht
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import os, sys, json, glob, base64, time, argparse, io
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_gt import SCENES                                  # noqa: E402
GT = paths.EGO_GT; PRED = paths.EGO_PRED
RAW = os.path.join(PRED, "baselines_raw.jsonl")


def load_env():
    """API keys come from the environment.

    ``spatialmem.paths`` has already loaded the repository-level ``.env``
    into ``os.environ``, so this is just a snapshot of it.
    """
    return dict(os.environ)
ENV = load_env()

# All baselines are routed through OpenRouter (one gateway, one key).
_OR = {"base": "https://openrouter.ai/api/v1", "key": "OPENROUTER_API_KEY",
       "extra": {"HTTP-Referer": "https://spatialmem.eval", "X-Title": "spatialmem-eval"}}
MODELS = {
    "gpt4o":     {**_OR, "model": "openai/gpt-4o"},
    "gemini":    {**_OR, "model": "google/gemini-2.5-flash"},
    "qwen":      {**_OR, "model": "qwen/qwen2.5-vl-72b-instruct"},
    "gpt4omini": {**_OR, "model": "openai/gpt-4o-mini"},
    "llama":     {**_OR, "model": "meta-llama/llama-3.2-11b-vision-instruct"},
    "qwen2vl":   {**_OR, "model": "qwen/qwen-2-vl-72b-instruct"},
}


def _post(url, payload, headers, timeout=120):
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", **headers}
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def sample_frames(scene_dir, k=8, maxpx=512):
    imgs = sorted(glob.glob(os.path.join(scene_dir, "images", "*.jpg")) +
                  glob.glob(os.path.join(scene_dir, "images", "*.png")))
    if not imgs:
        return []
    idx = [int(i * (len(imgs) - 1) / max(k - 1, 1)) for i in range(min(k, len(imgs)))]
    out = []
    for i in sorted(set(idx)):
        b = open(imgs[i], "rb").read()
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(b)).convert("RGB")
            im.thumbnail((maxpx, maxpx))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=80); b = buf.getvalue()
        except Exception:
            pass
        out.append(base64.b64encode(b).decode())
    return out


def call_model(mk, question, frames_b64, retries=2):
    m = MODELS[mk]; key = ENV.get(m["key"], "")
    if not key:
        return f"Error: no key {m['key']}"
    content = [{"type": "text", "text": question}] + \
              [{"type": "image_url", "image_url":
                {"url": f"data:image/jpeg;base64,{b}"}} for b in frames_b64]
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}",
               **m.get("extra", {})}
    payload = {"model": m["model"], "temperature": 0, "max_tokens": 512,
               "messages": [{"role": "user", "content": content}]}
    last = ""
    for attempt in range(retries + 1):
        try:
            r = _post(f"{m['base']}/chat/completions", payload, headers)
            msg = r["choices"][0]["message"].get("content")
            return msg if msg else "No answer"
        except urllib.error.HTTPError as e:
            last = f"Error: HTTP {e.code} {e.read()[:200]}"
            if e.code in (429, 500, 502, 503):     # transient -> retry
                time.sleep(2 * (attempt + 1)); continue
            return last
        except Exception as e:
            last = f"Error: {type(e).__name__} {str(e)[:160]}"
            time.sleep(2 * (attempt + 1))
    return last


def build_episodes(scenes, tasks):
    eps = []
    for s in scenes:
        for task in tasks:
            f = os.path.join(GT, f"{s}_{task}.json")
            if not os.path.exists(f):
                continue
            for e in json.load(open(f)):
                if task == "relation":
                    q = (f"These are frames of ONE indoor room. Considering the room from its "
                         f"entrance, what is the spatial relationship of the {e['A_label']} "
                         f"relative to the {e['B_label']}? Answer with EXACTLY ONE word from: "
                         f"left, right, front, behind, near, on, above, below.")
                    key = f"{s}|relation|{e['A']}|{e['B']}|{e['relation_gt']}"
                elif task == "retrieval":
                    q = (f"These are frames of ONE indoor room. Is there a "
                         f"{e['target_label'].replace('_',' ')} in this room? Answer 'yes' or "
                         f"'no', then in one sentence say where it is.")
                    key = f"{s}|retrieval|{e['target']}"
                else:  # description
                    q = (f"These are frames of ONE indoor room. Describe the "
                         f"{e['label'].replace('_',' ')}: its colour(s) and where it is located.")
                    key = f"{s}|description|{e['object']}"
                eps.append({"scene": s, "task": task, "key": key, "q": q})
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt4o,gemini,qwen")
    ap.add_argument("--scenes", default="ht,yellow_dog,Replica_room")
    ap.add_argument("--tasks", default="relation,retrieval,description")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(PRED, exist_ok=True)
    models = a.models.split(","); scenes = a.scenes.split(","); tasks = a.tasks.split(",")

    done = set()
    if os.path.exists(RAW) and not a.smoke:
        for line in open(RAW):
            try:
                r = json.loads(line); done.add((r["model"], r["key"]))
            except Exception:
                pass

    frames = {s: sample_frames(SCENES[s]["dir"], a.frames) for s in scenes}
    for s in scenes:
        print(f"[{s}] sampled {len(frames[s])} frames", flush=True)

    eps = build_episodes(scenes, tasks)
    if a.smoke:
        eps = eps[:1] + [e for e in eps if e["task"] == "retrieval"][:1]
    jobs = [(mk, e) for mk in models for e in eps if (mk, e["key"]) not in done]
    print(f"models={models} episodes={len(eps)} jobs={len(jobs)} (resumed {len(done)})", flush=True)

    n = 0
    with open(RAW, "a") as fout, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(call_model, mk, e["q"], frames[e["scene"]]): (mk, e)
                for mk, e in jobs}
        for fut in as_completed(futs):
            mk, e = futs[fut]
            ans = fut.result()
            rec = {"model": mk, "scene": e["scene"], "task": e["task"],
                   "key": e["key"], "q": e["q"], "answer": ans}
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            n += 1
            if a.smoke or n % 25 == 0:
                tag = "OK" if not ans.startswith("Error") and "No parts" not in ans else "FAIL"
                print(f"  [{n}/{len(jobs)}] {mk} {e['task']} {tag}: {ans[:90]!r}", flush=True)
    print(f"done: {n} new answers -> {RAW}", flush=True)


if __name__ == "__main__":
    main()
