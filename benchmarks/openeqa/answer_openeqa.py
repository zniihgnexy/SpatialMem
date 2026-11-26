#!/usr/bin/env python3
"""Answer OpenEQA episodic-memory questions from a prebuilt SpatialMem memory.

Scope (fixed after checking what the remote actually holds): the ScanNet
portion of the episodic-memory split, 953 questions over 79 scenes. The
ScanNet portion has 1,079 questions over 89 scenes; the 10 omitted scenes are
all scene07xx, which belong to the held-out ScanNet test split and are not in
the public release, so no frames exist for them on any machine.

Modes, each a single switch so the ablation rows are comparable:
  (default)        full memory context
  --no-sweep       memory without the open-vocabulary object-node layer
  --layer layer1   raw per-view captions instead of the consolidated layer
  --layer none     no descriptions
  --blind          no memory at all (the benchmark's language-prior control)

Resumable: existing records in --out are kept and skipped. Every LLM call is
disk-cached by the shared client, so re-runs are free and deterministic.

Runs on the remote host. No GPU. Needs the API tunnel for the answering model.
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
import re
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from spatialmem.llm_client import LLMClient  # noqa: E402
from serialize_memory import load_memory, serialize  # noqa: E402
from spatialmem.spatial_memory import scene_ok  # noqa: E402

DEFAULT_QUESTIONS = paths.OPENEQA_QUESTIONS
DEFAULT_SCENES_ROOT = paths.SCENES_ROOT
DEFAULT_CACHE = os.path.join(paths.CACHE, "openeqa")

# The benchmark's own prompt for the language-prior control, verbatim from
# prompts/blind-llm.txt in the OpenEQA repository.
BLIND_PROMPT = """You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.

If the question does not provide enough information to properly answer, provide an appropriate guess.

Q: What machine is on top of the stove?
A: The microwave
Explanation: stoves are typically found in kitchens and near microwaves.

Q: What piece of furniture is in the middle of the bedroom?
A: a bed
Explanation: bedrooms almost always contain a bed.

Q: Is the door open or closed?
A: open
Explanation: the door can be in either state, so we just randomly pick one.

Q: {question}"""

# Memory-conditioned prompt. Kept as close to the benchmark's answering
# instruction as the input allows: same role, same "output text" contract, with
# the episode history replaced by the memory rather than by frames.
MEMORY_PROMPT = """You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.

Instead of images, you are given a persistent spatial memory of the space, built once from a walkthrough video. It lists the room extent, the structural elements, and the objects with their metric positions and sizes.

Answer from the memory. Keep the answer as short as the question allows: a noun phrase, a yes/no, a colour, or a number with its unit. Do not explain. If the memory does not contain what the question asks about, give your best guess rather than refusing.

Spatial memory:
{context}

Q: {question}
A:"""

# Retrieval mode: the memory selects which evidence frames the VLM sees.
# This is the role a persistent memory plays in the systems that lead this
# benchmark (snapshot selection in 3D-Mem, keyframe retrieval in GraphPad):
# the pixels answer the question, the memory decides which pixels are worth
# looking at -- here via the evidence-frame lists stored per object node.
EVIDENCE_PROMPT = """You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.
You are given a persistent spatial memory of the space (room extent, structural elements, objects with metric positions), and the frames of the walkthrough video that this memory links to the objects mentioned in the question.

Answer from the images, using the memory for spatial context. Keep the answer as short as the question allows. If neither shows what the question asks about, give your best guess rather than refusing.

Spatial memory:
{context}

Q: {question}"""

# Verbatim from prompts/gpt4v.txt in the OpenEQA repository (same as the
# uniform-frame control uses), so the only difference between this row and
# that control is WHICH frames are attached.
FRAME_ONLY_PROMPT = """You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.
You will be shown a set of images that have been collected from a single location.
Given a user query, you must output `text` to answer to the question asked by the user.
User Query: {question}"""

_STOP_WORDS = frozenset(
    "the a an is are was were of on in at to for with near next left right "
    "front behind above below and or what which where how many color colour "
    "shape there any i my you your it its this that between".split())

MAX_SIDE = 512
JPEG_QUALITY = 80


def _encode_image(path: str) -> str:
    """Downscaled JPEG data URL (same settings as the frame baselines)."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, MAX_SIDE / float(max(w, h)))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return ("data:image/jpeg;base64,"
            + base64.b64encode(buf.getvalue()).decode())


def _norm_token(t: str) -> str:
    t = t.lower().strip(".,?!()'\"")
    return t[:-1] if t.endswith("s") and len(t) > 3 else t


def select_evidence_frames(mem, question: str, k: int) -> List[str]:
    """Frames the memory links to the entities the question names.

    Votes: a frame scores one point per matched label whose evidence list
    contains it, plus the first-sighting frames of matched sweep objects.
    Falls back to uniform coverage when nothing matches or to pad up to k.
    """
    idir = os.path.join(mem.scene_dir, "images")
    if not os.path.isdir(idir):
        return []
    files = sorted(f for f in os.listdir(idir) if f.endswith(".jpg"))
    if not files:
        return []

    q_tokens = {_norm_token(t) for t in re.split(r"\W+", question)}
    q_tokens -= _STOP_WORDS

    ev = mem.evidence_frames()
    labels = set(ev) | {o.label for o in getattr(mem, "sweep", []) or []}
    labels |= {b.label for b in mem.layout.boxes}

    def label_matches(label: str) -> bool:
        toks = {_norm_token(t) for t in re.split(r"[\s_]+", label)}
        return bool(toks & q_tokens)

    votes: Dict[int, int] = {}
    for label in labels:
        if not label_matches(label):
            continue
        for fr in ev.get(label, []):
            votes[fr] = votes.get(fr, 0) + 1
        for o in getattr(mem, "sweep", []) or []:
            if o.label == label and o.first_frame >= 1:
                votes[o.first_frame] = votes.get(o.first_frame, 0) + 1

    def frame_path(idx: int) -> Optional[str]:
        name = "%06d.jpg" % idx
        pth = os.path.join(idir, name)
        return pth if name in files else None

    picked: List[str] = []
    for idx, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])):
        pth = frame_path(idx)
        if pth and pth not in picked:
            picked.append(pth)
        if len(picked) >= k:
            return picked
    # pad with uniform coverage of the capture
    step = max(1, len(files) // max(1, k - len(picked)))
    for f in files[::step]:
        pth = os.path.join(idir, f)
        if pth not in picked:
            picked.append(pth)
        if len(picked) >= k:
            break
    return picked


def scene_of(episode: str) -> Optional[str]:
    """'002-scannet-scene0709_00' -> 'scene0709_00'."""
    if "-scannet-" in episode:
        return episode.split("-scannet-")[1]
    return None


VIDEO_ROOT = paths.OPENEQA_VIDEO_ROOT


def load_questions(path: str, scenes_root: str,
                   require_built: bool = True) -> List[dict]:
    """ScanNet questions in scope.

    require_built=True keeps questions whose memory exists on this machine
    (the memory and ablation rows). require_built=False keeps every question
    whose source video exists (the blind control and, once frames are
    extracted, the frame baselines) -- this is the paper's 953-question
    scope; the 10 scenes without public data are excluded either way.
    """
    with open(path) as f:
        data = json.load(f)
    out = []
    for q in data:
        scene = scene_of(q.get("episode_history", ""))
        if not scene:
            continue
        sdir = os.path.join(scenes_root, scene)
        if require_built:
            if not os.path.isdir(sdir) or not scene_ok(sdir):
                continue
        else:
            if not os.path.isfile(os.path.join(VIDEO_ROOT, scene + ".mp4")):
                continue
        out.append({**q, "scene": scene, "scene_dir": sdir})
    return out


def load_done(path: str) -> Dict[str, dict]:
    done: Dict[str, dict] = {}
    if not os.path.isfile(path):
        return done
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("question_id"):
                done[rec["question_id"]] = rec
    return done


def answer_scene(scene_dir: str, qs: List[dict], client: LLMClient,
                 args) -> List[dict]:
    context = ""
    if not args.blind:
        mem = load_memory(scene_dir, use_sweep=not args.no_sweep)
        context = serialize(mem, layer=args.layer)
    out = []
    for q in qs:
        if args.blind:
            messages = [{"role": "user",
                         "content": BLIND_PROMPT.format(question=q["question"])}]
        elif args.evidence > 0:
            frames = select_evidence_frames(mem, q["question"], args.evidence)
            if args.no_text:
                # frames chosen by the memory, but no serialized context:
                # isolates frame selection from the text-anchoring effect
                head = FRAME_ONLY_PROMPT.format(question=q["question"])
            else:
                head = EVIDENCE_PROMPT.format(context=context,
                                              question=q["question"])
            content = [{"type": "text", "text": head}]
            for pth in frames:
                content.append({"type": "image_url",
                                "image_url": {"url": _encode_image(pth),
                                              "detail": "low"}})
            messages = [{"role": "user", "content": content}]
        else:
            messages = [{"role": "user",
                         "content": MEMORY_PROMPT.format(context=context,
                                                         question=q["question"])}]
        text = client.chat(messages,
                           model=args.model, max_tokens=args.max_tokens)
        out.append({
            "question_id": q["question_id"],
            "scene": q["scene"],
            "category": q.get("category"),
            "question": q["question"],
            "answer": q.get("answer"),
            "prediction": (text or "").strip(),
            "variant": args.variant,
            "model": args.model,
            "context_chars": len(context),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", default=DEFAULT_QUESTIONS)
    ap.add_argument("--scenes-root", default=DEFAULT_SCENES_ROOT)
    ap.add_argument("--out", default=os.path.join(paths.OPENEQA_OUTPUTS,
                                                  "openeqa_ours.jsonl"))
    ap.add_argument("--model", default="openai/gpt-4o-mini",
                    help="answering model (same for every row of a block)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--layer", default="both",
                    choices=["both", "layer1", "layer2", "none"])
    ap.add_argument("--blind", action="store_true",
                    help="language-prior control: no memory context")
    ap.add_argument("--evidence", type=int, default=0,
                    help="attach K memory-selected evidence frames "
                         "(retrieval mode; 0 = text-only memory)")
    ap.add_argument("--no-text", action="store_true",
                    help="evidence mode without the serialized memory text "
                         "(the benchmark's own frame prompt)")
    ap.add_argument("--variant", default="",
                    help="label recorded on every record")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scenes", default="",
                    help="comma-separated subset, for smoke tests")
    args = ap.parse_args()

    if not args.variant:
        args.variant = ("blind" if args.blind else
                        (f"evidence_k{args.evidence}_notext" if args.no_text
                         else f"evidence_k{args.evidence}") if args.evidence else
                        "no_sweep" if args.no_sweep else
                        f"full_{args.layer}")

    qs = load_questions(args.questions, args.scenes_root,
                        require_built=not args.blind)
    if args.scenes:
        keep = set(args.scenes.split(","))
        qs = [q for q in qs if q["scene"] in keep]
    if args.limit:
        qs = qs[:args.limit]
    scenes = sorted({q["scene"] for q in qs})
    print(f"[openeqa] {len(qs)} questions over {len(scenes)} built scenes "
          f"(variant={args.variant}, model={args.model})", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = load_done(args.out)
    if done:
        print(f"[openeqa] resuming: {len(done)} already answered", flush=True)

    client = LLMClient(cache_dir=DEFAULT_CACHE, model=args.model)
    by_scene: Dict[str, List[dict]] = {}
    for q in qs:
        if q["question_id"] in done:
            continue
        by_scene.setdefault(q["scene_dir"], []).append(q)

    with open(args.out, "a") as f:
        for i, (sdir, group) in enumerate(sorted(by_scene.items()), 1):
            recs = answer_scene(sdir, group, client, args)
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[openeqa] {i}/{len(by_scene)} {os.path.basename(sdir)}: "
                  f"{len(recs)} answered", flush=True)

    print(f"[openeqa] usage: {client.run_usage}", flush=True)
    print(f"[openeqa] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
