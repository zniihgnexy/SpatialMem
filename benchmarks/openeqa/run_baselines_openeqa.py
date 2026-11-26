#!/usr/bin/env python3
"""Frame-sampling baselines for the OpenEQA episodic-memory split.

Protocol choice, stated in the paper: the frames handed to a baseline are the
same frames our memory was built from, uniformly subsampled to K. That makes
the comparison "same pixels, different representation" rather than "different
evidence", which is the only version of it that isolates the memory. K is
recorded per record and printed in the table's Frames@query column, because the
published rows differ in K too (50 for the multi-frame VLM, 5 for GraphPad,
3.1 for 3D-Mem).

The answering instruction is the benchmark's own gpt4v prompt, verbatim.

Runs on the remote host. No GPU. Needs the API tunnel.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402


import argparse
import base64
import io
import json
import os
import sys
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from answer_openeqa import (  # noqa: E402
    DEFAULT_QUESTIONS, DEFAULT_SCENES_ROOT, load_done, load_questions,
)
from spatialmem.llm_client import LLMClient  # noqa: E402

# Verbatim from prompts/gpt4v.txt in the OpenEQA repository.
FRAME_PROMPT = """You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.
You will be shown a set of images that have been collected from a single location.
Given a user query, you must output `text` to answer to the question asked by the user.
User Query: {question}"""

MAX_SIDE = 512
JPEG_QUALITY = 80
IMG_EXT = (".jpg", ".jpeg", ".png")


def scene_frames(scene_dir: str, k: int) -> List[str]:
    """Uniformly subsample the frames the memory was built from."""
    idir = os.path.join(scene_dir, "images")
    if not os.path.isdir(idir):
        return []
    files = sorted(f for f in os.listdir(idir) if f.lower().endswith(IMG_EXT))
    if not files:
        return []
    if len(files) <= k:
        return [os.path.join(idir, f) for f in files]
    step = len(files) / float(k)
    picked = [files[min(int(i * step), len(files) - 1)] for i in range(k)]
    return [os.path.join(idir, f) for f in picked]


def encode_image(path: str) -> str:
    """Downscaled JPEG data URL; keeps the token bill proportional to K."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, MAX_SIDE / float(max(w, h)))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def build_message(question: str, frames: List[str]) -> List[dict]:
    content: List[dict] = [
        {"type": "text", "text": FRAME_PROMPT.format(question=question)}
    ]
    for p in frames:
        content.append({"type": "image_url",
                        "image_url": {"url": encode_image(p),
                                      "detail": "low"}})
    return [{"role": "user", "content": content}]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", default=DEFAULT_QUESTIONS)
    ap.add_argument("--scenes-root", default=DEFAULT_SCENES_ROOT)
    ap.add_argument("--model", required=True,
                    help="e.g. openai/gpt-4o, google/gemini-2.5-flash, "
                         "qwen/qwen2.5-vl-72b-instruct")
    ap.add_argument("--frames", type=int, default=20,
                    help="K frames per question (recorded per record)")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scenes", default="")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].replace(".", "").replace("-", "")
    out = args.out or os.path.join(paths.OPENEQA_OUTPUTS,
                                   f"openeqa_{tag}_k{args.frames}.jsonl")

    # Frames, not memories, are this script's evidence: keep every question
    # whose scene has extracted frames, built or not.
    qs = load_questions(args.questions, args.scenes_root, require_built=False)
    qs = [q for q in qs
          if os.path.isdir(os.path.join(q["scene_dir"], "images"))]
    if args.scenes:
        keep = set(args.scenes.split(","))
        qs = [q for q in qs if q["scene"] in keep]
    if args.limit:
        qs = qs[:args.limit]
    print(f"[baseline] {len(qs)} questions, model={args.model}, "
          f"K={args.frames}", flush=True)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = load_done(out)
    if done:
        print(f"[baseline] resuming: {len(done)} already answered", flush=True)

    client = LLMClient(cache_dir=os.path.join(paths.CACHE, "openeqa"),
                       model=args.model)
    frames_cache: Dict[str, List[str]] = {}
    n = 0
    with open(out, "a") as f:
        for q in qs:
            if q["question_id"] in done:
                continue
            sdir = q["scene_dir"]
            if sdir not in frames_cache:
                frames_cache[sdir] = scene_frames(sdir, args.frames)
            frames = frames_cache[sdir]
            if not frames:
                print(f"[baseline] no frames for {q['scene']}; skipped",
                      flush=True)
                continue
            text = client.chat(build_message(q["question"], frames),
                               model=args.model, max_tokens=args.max_tokens)
            f.write(json.dumps({
                "question_id": q["question_id"],
                "scene": q["scene"],
                "category": q.get("category"),
                "question": q["question"],
                "answer": q.get("answer"),
                "prediction": (text or "").strip(),
                "variant": f"frames_k{args.frames}",
                "model": args.model,
                "n_frames": len(frames),
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 25 == 0:
                f.flush()
                print(f"[baseline] {n} answered, usage={client.run_usage}",
                      flush=True)

    print(f"[baseline] usage: {client.run_usage}", flush=True)
    print(f"[baseline] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
