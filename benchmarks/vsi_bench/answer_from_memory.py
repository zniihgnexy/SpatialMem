#!/usr/bin/env python
"""SpatialMem VSI-Bench answerer: deterministic geometry over scene memory.

Hybrid design: every spatial quantity (areas, sizes, distances, directions,
route turns, appearance order) is computed deterministically from the built
scene memory (SpatialLM layout + aligned point cloud + sparse per-frame point
observations + per-frame evidence dirs).  The LLM (openai/gpt-4o-mini via
OpenRouter) is used ONLY for language work:
  * mapping question entity names to memory labels (one batched call/scene,
    cached on disk), and
  * optional fallback answers (--llm-fallback) when a required entity is
    absent from the memory or a route/appearance question is under-determined
    -- every fallback answer is flagged in `detail.fallback`.

Answer formats match the official scorer (metrics.py, first-token parsing):
numerical tasks emit a bare number (object_size in cm, abs_distance in m,
room_size in m^2, counting an integer), MCQs emit the option letter.

Usage:
  python answer_from_memory.py \
      --scenes testbed --out testbed.jsonl --llm-fallback --score
Resumable: ids already in --out are skipped.  --workers N parallelizes over
scenes (each worker touches only its own scene's caches).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

VSI_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, VSI_DIR)

import metrics  # noqa: E402  vendored official scorer
from spatialmem.llm_client import LLMClient, LLMError, parse_json_loose  # noqa: E402
from spatialmem.spatial_memory import (  # noqa: E402
    Obj, SceneMemory, center_distance, egocentric_angle_deg,
    heading_angle_deg, scene_ok, surface_distance,
)

DEFAULT_QUESTIONS = paths.VSI_QUESTIONS
DEFAULT_SCENES_ROOT = paths.SCENES_ROOT
CACHE_DIR = os.path.join(paths.CACHE, "vsi")

TESTBED = ["scene0207_02", "scene0645_00", "0d2ee665be", "c4c04e6d6c",
           "42897528", "47332005"]

# Distance-policy calibration (see mem_report.md): the 6-scene testbed has
# ZERO abs_distance questions with both entities in memory, so the policy was
# calibrated on ALL built scenes' abs_distance questions
# (outputs_mem/calib_absdist.jsonl, 82 matched pairs of 834):
#   closest-surface box distance MRA 39.27 | center-to-center MRA 26.71.
# Surface wins and matches the question wording ("measuring from the closest
# point of each object").  Both variants stay recorded per record in
# detail.surface_m / detail.center_m for future re-checks.
DEFAULT_ABSDIST_POLICY = "surface"

REL_DIR_TYPES = ("object_rel_direction_easy", "object_rel_direction_medium",
                 "object_rel_direction_hard")


# ================================================================ parsing ====

RE_COUNT = re.compile(r"how many (.+?)\(s\)", re.I)
RE_COUNT2 = re.compile(r"how many (.+?) (?:are|is|do|can)", re.I)
# anchored so the object name (not the "(length, width, or height)"
# parenthetical) is captured; fallback pattern forbids commas in the name
RE_SIZE = re.compile(
    r"\(length, width, or height\) of the (.+?), measured in centimeters",
    re.I)
RE_SIZE2 = re.compile(r"of the ([^,]+?), measured in centimeters", re.I)
RE_ABS = re.compile(r"between the (.+?) and the (.+?)\s*\(in meters\)", re.I)
RE_RELD = re.compile(r"\(([^)]+)\)\s+is the closest to the (.+?)\?", re.I)
RE_DIR = re.compile(
    r"standing by the (.+?) and facing the (.+?), is the (.+?) to (?:my|the)\s",
    re.I)
RE_APPEAR = re.compile(r"categories in the video:\s*(.+?)\?", re.I)
RE_OPTION = re.compile(r"^\s*([A-Z])[\.\)]\s*(.*?)\s*$")

RE_ROUTE_BEGIN = re.compile(
    r"beginning at the (.+?),? (?:and )?facing(?: the)? (.+?)[.,]", re.I)
RE_ROUTE_BACK = re.compile(
    r"beginning at the (.+?),? with your back to(?: the)? (.+?)[.,]", re.I)
RE_ROUTE_NAV = re.compile(r"navigate to the (.+?)\.", re.I)
RE_ROUTE_FWD = re.compile(
    r"go\s+fo?r?ward(?:\s+\w+){0,3}?\s+until\s+(?:you reach\s+)?(?:the\s+)?(.+)$",
    re.I)
# positional stop conditions: "until the X is on your right/left" etc.
RE_ROUTE_POSSTOP = re.compile(
    r"\s+is (?:on|to|directly on|directly to) your (?:right|left|front|back)\s*$",
    re.I)


def parse_options(options: Optional[Sequence[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for opt in options or []:
        m = RE_OPTION.match(opt)
        if m:
            out[m.group(1).upper()] = m.group(2)
    return out


def extract_route(text: str) -> Optional[dict]:
    """Parse a VSI route_planning question into start/facing + ordered steps.

    Returns {"a": start, "b": facing (or None), "back_to": obj (or None),
             "steps": ["FILL" | ("FWD", waypoint_name), ...]} or None.
    """
    m = RE_ROUTE_BEGIN.search(text)
    back = None
    if not m:
        mb = RE_ROUTE_BACK.search(text)
        if not mb:
            return None
        a, back = mb.group(1).strip(), mb.group(2).strip()
        b = None
    else:
        a, b = m.group(1).strip(), m.group(2).strip()
    idx = text.find("):")
    end = text.find("You have reached")
    if idx < 0 or end <= idx:
        return None
    body = text[idx + 2:end]
    raw = [s.strip().rstrip(".").rstrip(",")
           for s in re.split(r"\d+\.\s*", body) if s.strip()]
    steps: List = []
    for s in raw:
        sl = s.lower()
        if sl.startswith("[please fill in]"):
            steps.append("FILL")
            continue
        fm = RE_ROUTE_FWD.match(sl)
        if fm:
            w = fm.group(1).strip().rstrip(".")
            w = RE_ROUTE_POSSTOP.sub("", w).strip()
            steps.append(("FWD", w))
            continue
        return None  # unknown action grammar
    if "FILL" not in steps or not any(isinstance(s, tuple) for s in steps):
        return None
    return {"a": a, "b": b, "back_to": back, "steps": steps}


def extract_entities(q: dict) -> Optional[dict]:
    """Deterministic extraction from the official VSI question templates.

    Returns a type-specific dict, or None when the template regex fails.
    """
    qt, text = q["question_type"], q["question"]
    if qt == "object_counting":
        m = RE_COUNT.search(text) or RE_COUNT2.search(text)
        return {"name": m.group(1).strip()} if m else None
    if qt == "object_size_estimation":
        m = RE_SIZE.search(text) or RE_SIZE2.search(text)
        return {"name": m.group(1).strip()} if m else None
    if qt == "object_abs_distance":
        m = RE_ABS.search(text)
        return {"a": m.group(1).strip(), "b": m.group(2).strip()} if m else None
    if qt == "object_rel_distance":
        m = RE_RELD.search(text)
        opts = parse_options(q.get("options"))
        cands = {L: t.strip() for L, t in opts.items()}
        if m:
            return {"target": m.group(2).strip(), "candidates": cands}
        return {"target": None, "candidates": cands} if cands else None
    if qt in REL_DIR_TYPES:
        m = RE_DIR.search(text)
        if not m:
            return None
        return {"a": m.group(1).strip(), "b": m.group(2).strip(),
                "c": m.group(3).strip()}
    if qt == "obj_appearance_order":
        m = RE_APPEAR.search(text)
        if m:
            cats = [c.strip() for c in m.group(1).split(",") if c.strip()]
            if len(cats) >= 2:
                return {"categories": cats}
        opts = parse_options(q.get("options"))
        if opts:
            cats = [c.strip() for c in list(opts.values())[0].split(",")]
            return {"categories": cats}
        return None
    if qt == "route_planning":
        return extract_route(text)  # may be None -> LLM fallback
    return {}  # room_size needs no extraction


def entities_of(q: dict, parsed: Optional[dict]) -> List[str]:
    if not parsed:
        return []
    qt = q["question_type"]
    if qt in ("object_counting", "object_size_estimation"):
        return [parsed["name"]]
    if qt == "object_abs_distance":
        return [parsed["a"], parsed["b"]]
    if qt == "object_rel_distance":
        ents = list(parsed["candidates"].values())
        if parsed.get("target"):
            ents.append(parsed["target"])
        return ents
    if qt in REL_DIR_TYPES:
        return [parsed["a"], parsed["b"], parsed["c"]]
    if qt == "obj_appearance_order":
        return list(parsed["categories"])
    if qt == "route_planning":
        ents = [parsed["a"]]
        for k in ("b", "back_to"):
            if parsed.get(k):
                ents.append(parsed[k])
        ents += [s[1] for s in parsed["steps"] if isinstance(s, tuple)]
        return ents
    return []


# ======================================================== entity matching ====

MATCH_SYSTEM = (
    "You match object category names mentioned in questions to the label "
    "vocabulary of a 3D scene object memory. For EVERY question entity, "
    "output ALL memory labels that denote the same kind of physical object.\n"
    "Rules:\n"
    "- A memory label matches if it names the same object type or a more "
    "specific subtype: entity 'chair' -> ['dining_chair','bar_chair']; "
    "entity 'bed' -> ['multifunctional_combination_bed'].\n"
    "- Synonyms match: 'washer'->'washing_machine', 'couch'->'sofa', "
    "'trash can'->'trash_bin', 'doorframe'/'doorway'->'door', "
    "'picture'->'painting', 'tv'->'television'.\n"
    "- Descriptive phrases match their head object: 'sofa with two blankets "
    "on it' -> ['sofa'].\n"
    "- Do NOT match merely related/nearby objects: 'tv' must NOT map to "
    "'tv_cabinet'; 'table' must NOT map to 'chair'; 'window' must NOT map "
    "to 'curtain'.\n"
    "- If nothing matches, output an empty list for that entity.\n"
    "Reply with STRICT JSON: {\"<entity>\": [\"<label>\", ...], ...} using "
    "the exact entity strings given."
)


def _norm_variants(name: str) -> List[str]:
    n = name.lower().strip().replace("-", "_").replace(" ", "_")
    n = n.replace("(s)", "")
    out = [n]
    if n.endswith("ies"):
        out.append(n[:-3] + "y")
    if n.endswith("es"):
        out.append(n[:-2])
    if n.endswith("s"):
        out.append(n[:-1])
    return out


def _head_noun_match(ent_vars: Sequence[str], label_vars: Sequence[str]) -> bool:
    """True when the label is an underscore-compound whose HEAD (last token)
    is the entity: 'chair' matches 'dining_chair' (a dining chair IS a
    chair), but 'tv' does NOT match 'tv_cabinet' (a tv cabinet is a
    cabinet)."""
    for lv in label_vars:
        for ev in ent_vars:
            if lv.endswith("_" + ev):
                return True
    return False


class EntityMatcher:
    """Question-entity -> memory-label mapping; trivial pass (exact + head
    noun) + one batched LLM call per scene; cached on disk per scene."""

    def __init__(self, client: Optional[LLMClient], cache_dir: str):
        self.client = client
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _cache_path(self, scene: str) -> str:
        return os.path.join(self.cache_dir, f"{scene}.json")

    def map_scene(self, scene: str, entities: Sequence[str],
                  labels: Sequence[str]) -> Dict[str, List[str]]:
        entities = sorted(set(e for e in entities if e))
        cache: Dict[str, List[str]] = {}
        cpath = self._cache_path(scene)
        if os.path.isfile(cpath):
            try:
                with open(cpath) as f:
                    cache = json.load(f)
            except (OSError, ValueError):
                cache = {}

        label_vars = {lab: _norm_variants(lab) for lab in labels}
        mapping: Dict[str, List[str]] = {}
        todo: List[str] = []
        for ent in entities:
            # deterministic (trivial + head-noun) matches always apply, and
            # UNION with any cached LLM decision: a stale cached [] from an
            # older matcher version must never shadow a deterministic match
            evars = _norm_variants(ent)
            evset = set(evars)
            triv = [lab for lab, lv in label_vars.items()
                    if evset & set(lv) or _head_noun_match(evars, lv)]
            cached = cache.get(ent)
            vals = set(triv) | {l for l in (cached or []) if l in labels}
            if vals:
                mapping[ent] = sorted(vals)
            elif cached is not None:  # LLM already said absent; agree
                mapping[ent] = []
            else:
                todo.append(ent)

        if todo and self.client is not None:
            llm_map = self._llm_map(todo, list(labels))
            for ent in todo:
                mapping[ent] = llm_map.get(ent, [])
        elif todo:
            for ent in todo:
                mapping[ent] = []

        cache.update(mapping)
        tmp = cpath + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(cache, f, indent=1, sort_keys=True)
        os.replace(tmp, cpath)
        return mapping

    def _llm_map(self, entities: List[str],
                 labels: List[str]) -> Dict[str, List[str]]:
        user = json.dumps({"question_entities": entities,
                           "memory_labels": labels}, indent=1)
        try:
            text = self.client.chat(
                [{"role": "system", "content": MATCH_SYSTEM},
                 {"role": "user", "content": user}],
                json_mode=True, max_tokens=900)
        except LLMError as e:
            print(f"[match] LLM failed ({e}); treating batch as unmatched",
                  flush=True)
            return {}
        obj = parse_json_loose(text) or {}
        out: Dict[str, List[str]] = {}
        lset = set(labels)
        for ent in entities:
            vals = obj.get(ent, [])
            if isinstance(vals, str):
                vals = [vals]
            if not isinstance(vals, list):
                vals = []
            out[ent] = sorted({v for v in vals
                               if isinstance(v, str) and v in lset})
        return out


# =============================================================== handlers ====


def _fmt(v: float, nd: int) -> str:
    return f"{v:.{nd}f}"


def _r(v, nd=3):
    return None if v is None else round(float(v), nd)


def handle_room_size(q, mem: SceneMemory, ctx) -> Tuple[str, dict]:
    """Room area = max(wall-endpoint hull, all-points hull): every estimate
    from a partial scan/layout is a LOWER bound of the true area (walls can
    be missed by SpatialLM; unscanned floor is absent from the cloud), so
    the max of the two independent lower bounds is the tightest available
    estimate.  Floor-band hull kept as last-resort fallback + diagnostic."""
    area = mem.room_area()
    detail = {"areas_m2": {k: _r(v) for k, v in area.items()
                           if k != "n_floor_pts"},
              "n_floor_pts": area["n_floor_pts"]}
    cands = [(v, src) for src, v in
             (("walls", area["walls"]), ("allpts", area["allpts"]))
             if v]
    if cands:
        val, src = max(cands)
    elif area["hull"]:
        val, src = area["hull"], "floor_hull"
    else:
        return "", {**detail, "error": "no walls and no usable point cloud"}
    detail["source"] = src
    return _fmt(val, 1), detail


def handle_size(q, parsed, mem: SceneMemory, mapping, ctx) -> Tuple[str, dict]:
    name = parsed["name"]
    labels = mapping.get(name, [])
    inst = mem.instances(labels, prefer_layout=True)
    # Metric extents need well-supported boxes: sweep boxes come from sparse
    # correspondence lifting, so a thinly-supported one is worse than letting
    # the numeric fallback estimate the size (measured on the testbed).
    inst = [o for o in inst if o.kind != "sweep" or o.n_views >= 3]
    detail = {"entities": {name: labels}, "n_instances": len(inst)}
    if not inst:
        detail["absent"] = True
        if ctx["llm_fallback"]:
            return llm_numeric_fallback(q, mem, ctx, detail,
                                        unit="centimeters")
        return "", detail
    best = max(inst, key=lambda o: o.max_dim)
    cm = best.max_dim * 100.0
    detail["chosen"] = {"label": best.label, "dims_m": [_r(best.sx), _r(best.sy),
                                                        _r(best.sz)]}
    return str(int(round(cm))), detail


def _pair_distances(inst_a: List[Obj], inst_b: List[Obj]) -> dict:
    """Min over instance pairs, separately for both distance definitions."""
    best = {"surface": None, "center": None,
            "surface_pair": None, "center_pair": None}
    for a in inst_a:
        for b in inst_b:
            if a is b:
                continue
            s = surface_distance(a, b)
            c = center_distance(a, b)
            if best["surface"] is None or s < best["surface"]:
                best["surface"], best["surface_pair"] = s, (a.label, b.label)
            if best["center"] is None or c < best["center"]:
                best["center"], best["center_pair"] = c, (a.label, b.label)
    return best


def handle_abs_distance(q, parsed, mem, mapping, ctx) -> Tuple[str, dict]:
    la, lb = mapping.get(parsed["a"], []), mapping.get(parsed["b"], [])
    ia, ib = mem.instances(la), mem.instances(lb)
    detail = {"entities": {parsed["a"]: la, parsed["b"]: lb},
              "n_instances": [len(ia), len(ib)],
              "policy": ctx["absdist_policy"]}
    if not ia or not ib:
        detail["absent"] = True
        if ctx["llm_fallback"]:
            return llm_numeric_fallback(q, mem, ctx, detail, unit="meters")
        return "", detail
    d = _pair_distances(ia, ib)
    detail["surface_m"] = _r(d["surface"])
    detail["center_m"] = _r(d["center"])
    detail["surface_pair"] = d["surface_pair"]
    val = d[ctx["absdist_policy"]]
    return _fmt(val, 2), detail


def handle_counting(q, parsed, mem, mapping, ctx) -> Tuple[str, dict]:
    name = parsed["name"]
    labels = mapping.get(name, [])
    n = mem.count(labels)
    detail = {"entities": {name: labels}, "count": n,
              "n_layout_instances": len(mem.instances(labels))}
    if not labels:
        detail["absent"] = True
    # honest count from memory; SpatialLM under-detection means this is a
    # known lower bound (documented weakness), no fabricated priors.
    return str(n), detail


def handle_rel_distance(q, parsed, mem, mapping, ctx) -> Tuple[str, dict]:
    target = parsed.get("target")
    tlabels = mapping.get(target, []) if target else []
    ti = mem.instances(tlabels)
    detail = {"entities": {str(target): tlabels}, "per_candidate": {}}
    if not ti:
        detail["absent"] = "target"
        if ctx["llm_fallback"]:
            hint = (f"the target '{target}' is not in the reconstructed "
                    f"layout; judge from where a {target} would typically "
                    f"be relative to the listed objects")
            return llm_mcq_fallback(q, mem, ctx, detail, hint=hint)
        return "A", {**detail, "fallback": "fixed_guess"}
    # rank by closest-surface distance ("measuring from the closest point of
    # each object"); SpatialLM boxes often touch/overlap, saturating surface
    # distance at 0, so exact surface ties are broken by center distance.
    best_letter, best_key = None, None
    for letter, cname in sorted(parsed["candidates"].items()):
        clabels = mapping.get(cname, [])
        detail["entities"][cname] = clabels
        ci = [o for o in mem.instances(clabels)]
        if not ci:
            detail["per_candidate"][letter] = {"name": cname, "absent": True}
            continue
        d = _pair_distances(ci, ti)
        detail["per_candidate"][letter] = {"name": cname,
                                           "surface_m": _r(d["surface"]),
                                           "center_m": _r(d["center"])}
        key = (d["surface"], d["center"])
        if key[0] is not None and (best_key is None or key < best_key):
            best_letter, best_key = letter, key
    if best_letter is None:
        detail["absent"] = "all_candidates"
        if ctx["llm_fallback"]:
            return llm_mcq_fallback(q, mem, ctx, detail)
        return "A", {**detail, "fallback": "fixed_guess"}
    return best_letter, detail


def _largest_instance(mem: SceneMemory, labels: List[str]) -> Optional[Obj]:
    inst = mem.instances(labels)
    return max(inst, key=lambda o: o.volume) if inst else None


def _nearest_instance(mem: SceneMemory, labels: List[str],
                      ref_xy: Tuple[float, float]) -> Optional[Obj]:
    inst = mem.instances(labels)
    if not inst:
        return None
    return min(inst, key=lambda o: (o.cx - ref_xy[0]) ** 2
               + (o.cy - ref_xy[1]) ** 2)


def handle_rel_direction(q, parsed, mem, mapping, ctx) -> Tuple[str, dict]:
    names = [parsed["a"], parsed["b"], parsed["c"]]
    detail = {"entities": {n: mapping.get(n, []) for n in names},
              "variant": q["question_type"].rsplit("_", 1)[-1]}
    a = _largest_instance(mem, mapping.get(parsed["a"], []))
    # duplicate-detection tolerant: pick B and C instances nearest the viewer
    b = c = None
    if a is not None:
        b = _nearest_instance(mem, mapping.get(parsed["b"], []), (a.cx, a.cy))
        c = _nearest_instance(mem, mapping.get(parsed["c"], []), (a.cx, a.cy))
    objs = [a, b, c]
    if any(o is None for o in objs):
        detail["absent"] = [n for n, o in zip(names, objs) if o is None]
        if ctx["llm_fallback"]:
            return llm_mcq_fallback(q, mem, ctx, detail)
        return "A", {**detail, "fallback": "fixed_guess"}
    ang = egocentric_angle_deg((a.cx, a.cy), (b.cx, b.cy), (c.cx, c.cy))
    if ang is None:
        detail["error"] = "degenerate geometry (A==B or C==A)"
        return "A", {**detail, "fallback": "fixed_guess"}
    detail["angle_deg"] = _r(ang, 1)
    variant = detail["variant"]
    if variant == "easy":
        word = "left" if ang > 0 else "right"
    elif variant == "medium":
        word = "back" if abs(ang) >= 135 else ("left" if ang > 0 else "right")
    else:  # hard: quadrants of the plane, facing +y
        fb = "front" if abs(ang) < 90 else "back"
        lr = "left" if ang > 0 else "right"
        word = f"{fb}-{lr}"
    detail["word"] = word
    opts = parse_options(q.get("options"))
    for letter, text in opts.items():
        if text.strip().lower().replace(" ", "-") == word:
            return letter, detail
    detail["error"] = f"direction word {word!r} not among options"
    return "A", {**detail, "fallback": "fixed_guess"}


def handle_appearance(q, parsed, mem, mapping, ctx) -> Tuple[str, dict]:
    cats = parsed["categories"]
    firsts: Dict[str, Optional[int]] = {}
    detail = {"entities": {}, "first_frames": {}, "evidence_src": {}}
    for cat in cats:
        labels = mapping.get(cat, [])
        detail["entities"][cat] = labels
        # primary: detector evidence frames + sparse-track first visibility
        ff = mem.first_appearance(labels)
        src_ = "detect" if ff is not None else None
        if ff is None:
            # secondary: DAM describe texts mentioning the category per
            # frame (weak but deterministic; lifts categories that have no
            # layout box at all -- measured in mem_report.md)
            ff = mem.mention_first_frame(_norm_variants(cat) + [cat])
            src_ = "text" if ff is not None else None
        firsts[cat] = ff
        detail["first_frames"][cat] = ff
        detail["evidence_src"][cat] = src_
    known = [c for c in cats if firsts[c] is not None]
    detail["coverage"] = f"{len(known)}/{len(cats)}"
    opts = parse_options(q.get("options"))
    if not opts:
        return "A", {**detail, "error": "no options"}

    def parse_order(text: str) -> List[str]:
        return [t.strip() for t in text.split(",")]

    # score each option by pairwise agreement with the observed first-frame
    # partial order (ties in first frame constrain nothing)
    best_letters, best_score = [], -1
    for letter, text in sorted(opts.items()):
        order = parse_order(text)
        pos = {c: i for i, c in enumerate(order)}
        score = 0
        for i, c1 in enumerate(known):
            for c2 in known[i + 1:]:
                if c1 not in pos or c2 not in pos or firsts[c1] == firsts[c2]:
                    continue
                obs = firsts[c1] < firsts[c2]
                opt = pos[c1] < pos[c2]
                score += 1 if obs == opt else 0
        if score > best_score:
            best_letters, best_score = [letter], score
        elif score == best_score:
            best_letters.append(letter)
    detail["pairwise_best_score"] = best_score
    detail["tied_options"] = best_letters if len(best_letters) > 1 else None
    if len(best_letters) > 1 and ctx["llm_fallback"]:
        hints = []
        for c in known:
            hints.append(f"category '{c}' is first evidenced around frame "
                         f"{firsts[c]} of 64 (uniform video sampling)")
        for c in cats:
            if firsts[c] is None:
                hints.append(f"category '{c}' has no appearance evidence in "
                             f"the memory")
        hints.append("options consistent with this evidence: "
                     + ", ".join(best_letters))
        return llm_mcq_fallback(q, mem, ctx, detail,
                                hint="\n".join(hints),
                                allowed=best_letters)
    return best_letters[0], detail


# ------------------------------------------------------- route planning ----

TURN_WORDS = ("back", "left", "right")


def classify_turn(ang: float) -> str:
    """Map a signed heading change (deg, +left) to turn back/left/right."""
    if abs(ang) >= 135.0:
        return "back"
    return "left" if ang > 0 else "right"


def parse_turn_option(text: str) -> List[str]:
    out = []
    for part in text.split(","):
        p = part.strip().lower().replace("turn", "").strip()
        if p in TURN_WORDS:
            out.append(p)
    return out


def handle_route(q, parsed, mem: SceneMemory, mapping, ctx) -> Tuple[str, dict]:
    """Deterministic route solver over the memory layout.

    Walk the templated route: start at A facing B (or back to X); each
    'Go forward until W' moves to W and sets the heading to the direction of
    travel; each fill-in turn is classified from the signed angle between the
    current heading and the direction of the NEXT waypoint.  The predicted
    turn sequence is matched against the option turn sequences."""
    detail: dict = {"handler_note": "deterministic route geometry"}
    if parsed is None:
        detail["error"] = "route template parse failed"
        if ctx.get("client") is not None:  # route = designated LLM task
            return llm_mcq_fallback(q, mem, ctx, detail)
        return "A", {**detail, "fallback": "fixed_guess"}

    names = entities_of(q, parsed)
    detail["entities"] = {n: mapping.get(n, []) for n in set(names)}
    a = _largest_instance(mem, mapping.get(parsed["a"], []))
    if a is None:
        detail["absent"] = [parsed["a"]]
        if ctx.get("client") is not None:  # route = designated LLM task
            return llm_mcq_fallback(q, mem, ctx, detail)
        return "A", {**detail, "fallback": "fixed_guess"}
    pos = (a.cx, a.cy)
    heading = None
    if parsed.get("b"):
        b = _nearest_instance(mem, mapping.get(parsed["b"], []), pos)
        if b is not None:
            heading = (b.cx - pos[0], b.cy - pos[1])
    elif parsed.get("back_to"):
        x = _nearest_instance(mem, mapping.get(parsed["back_to"], []), pos)
        if x is not None:
            heading = (pos[0] - x.cx, pos[1] - x.cy)
    if heading is None or math.hypot(*heading) < 1e-9:
        detail["absent"] = [parsed.get("b") or parsed.get("back_to")]
        if ctx.get("client") is not None:  # route = designated LLM task
            return llm_mcq_fallback(q, mem, ctx, detail)
        return "A", {**detail, "fallback": "fixed_guess"}

    turns: List[str] = []
    angles: List[float] = []
    steps = parsed["steps"]
    for i, step in enumerate(steps):
        if step == "FILL":
            nxt = next((s for s in steps[i + 1:] if isinstance(s, tuple)),
                       None)
            if nxt is None:
                detail["error"] = "fill-in with no following waypoint"
                break
            w = _nearest_instance(mem, mapping.get(nxt[1], []), pos)
            if w is None:
                detail.setdefault("absent", []).append(nxt[1])
                break
            ang = heading_angle_deg(heading, (w.cx - pos[0], w.cy - pos[1]))
            if ang is None:
                detail["error"] = "degenerate turn geometry"
                break
            angles.append(round(ang, 1))
            turns.append(classify_turn(ang))
        else:
            w = _nearest_instance(mem, mapping.get(step[1], []), pos)
            if w is None:
                detail.setdefault("absent", []).append(step[1])
                break
            newpos = (w.cx, w.cy)
            vec = (newpos[0] - pos[0], newpos[1] - pos[1])
            if math.hypot(*vec) > 1e-9:
                heading = vec
            pos = newpos
    n_fills = sum(1 for s in steps if s == "FILL")
    detail["turns"] = turns
    detail["turn_angles_deg"] = angles
    if len(turns) != n_fills:
        if ctx.get("client") is not None:  # route = designated LLM task
            hint = ""
            if turns:
                hint = (f"the first {len(turns)} turn(s) computed from the "
                        f"layout geometry: {', '.join(turns)}; the remaining "
                        f"waypoints are missing from the layout")
            return llm_mcq_fallback(q, mem, ctx, detail, hint=hint)
        return "A", {**detail, "fallback": "fixed_guess"}

    opts = parse_options(q.get("options"))
    best_letter, best_score = None, -1
    exact = None
    for letter, text in sorted(opts.items()):
        oturns = parse_turn_option(text)
        if oturns == turns:
            exact = letter
        score = sum(1 for x, y in zip(oturns, turns) if x == y) \
            - abs(len(oturns) - len(turns))
        if score > best_score:
            best_letter, best_score = letter, score
    if exact is not None:
        detail["match"] = "exact"
        return exact, detail
    if best_letter is not None:
        detail["match"] = f"partial({best_score})"
        return best_letter, detail
    detail["error"] = "no parseable options"
    return "A", {**detail, "fallback": "fixed_guess"}


# ------------------------------------------------------------ LLM fallback --

MCQ_SYSTEM = (
    "You answer a multiple-choice question about a real room shown in a "
    "video, using an INCOMPLETE reconstructed 3D layout of it (metric "
    "meters, z up). Objects mentioned in the question may be MISSING from "
    "the layout even though they exist in the room -- infer their likely "
    "position from the listed objects, walls, doors and typical room "
    "arrangements. Never refuse. Reason briefly, then commit to one option "
    "letter. Reply with STRICT JSON: "
    "{\"reasoning\": \"...\", \"answer\": \"<letter>\"}."
)

NUM_SYSTEM = (
    "You estimate a numeric quantity about a real room shown in a video, "
    "using an INCOMPLETE reconstructed 3D layout of it (metric meters) and "
    "object descriptions. Objects mentioned in the question may be MISSING "
    "from the layout even though they exist in the room: combine the room's "
    "scale from the layout with typical real-world object sizes and "
    "placements to give your best estimate. NEVER refuse and NEVER answer "
    "0. Reply with STRICT JSON: {\"reasoning\": \"...\", \"answer\": "
    "<positive number>} in the unit the question asks for."
)


def _mcq_letter(text: str, opts: Dict[str, str]) -> str:
    obj = parse_json_loose(text)
    if obj and isinstance(obj.get("answer"), str):
        cand = obj["answer"].strip().upper()[:1]
        if cand in opts or cand in "ABCD":
            return cand
    m = re.search(r"\b([A-D])\b", text or "")
    return m.group(1) if m else "A"


def entity_hints(mem: SceneMemory, names) -> str:
    """For entities absent from the layout, cite which objects' DAM texts
    mention them -- a deterministic location association recovered from the
    memory ('tv' mentioned only in the tv_cabinet descriptions => the tv
    sits on/near the tv_cabinet)."""
    lines = []
    for n in dict.fromkeys(n for n in names if n):
        labs = mem.mention_labels(_norm_variants(n) + [n])
        if labs:
            lines.append(f"  '{n}' is absent from the object list but "
                         f"appears in the descriptions of: "
                         f"{', '.join(labs)} (likely on or near them)")
    if not lines:
        return ""
    return ("ENTITY LOCATION HINTS (from per-object description texts):\n"
            + "\n".join(lines))


def llm_mcq_fallback(q, mem: SceneMemory, ctx, detail,
                     hint: str = "", allowed: Optional[List[str]] = None
                     ) -> Tuple[str, dict]:
    """LLM over serialized layout.  `hint` injects deterministic partial
    evidence; `allowed` restricts the final answer to geometry-consistent
    option letters (the LLM only breaks the tie)."""
    opts = parse_options(q.get("options"))
    user = (mem.serialize_layout(max_desc=25) + "\n\nQUESTION:\n"
            + q["question"] + "\nOPTIONS:\n"
            + "\n".join(q.get("options") or []))
    loc = entity_hints(mem, [n for n, ls in
                             (detail.get("entities") or {}).items()
                             if not ls])
    if loc:
        user += "\n\n" + loc
    if hint:
        user += "\n\nDETERMINISTIC EVIDENCE FROM THE VIDEO MEMORY:\n" + hint
    try:
        text = ctx["client"].chat(
            [{"role": "system", "content": MCQ_SYSTEM},
             {"role": "user", "content": user}], json_mode=True,
            max_tokens=600)
    except LLMError as e:
        letter = (allowed[0] if allowed else "A")
        return letter, {**detail, "fallback": "fixed_guess",
                        "llm_error": str(e)}
    letter = _mcq_letter(text, opts)
    fb = "llm_layout_hint" if hint else "llm_layout"
    if allowed and letter not in allowed:
        # geometry already ruled that option out; keep the consistent set
        return allowed[0], {**detail, "fallback": fb,
                            "llm_overridden": letter}
    return letter, {**detail, "fallback": fb}


def _fallback_distance_m(mem: SceneMemory) -> float:
    """Scale-anchored default distance: ~mean distance between two random
    points in a square room of the reconstructed area (0.52*sqrt(area))."""
    try:
        area = mem.room_area()
        val = max(a for a in (area.get("walls"), area.get("allpts"),
                              area.get("hull"), 4.0) if a)
    except Exception:
        val = 4.0
    return 0.52 * math.sqrt(val)


def llm_numeric_fallback(q, mem: SceneMemory, ctx, detail,
                         unit: str) -> Tuple[str, dict]:
    user = (mem.serialize_layout(max_desc=25) + "\n\nQUESTION:\n"
            + q["question"]
            + f"\n(The asked object(s) may be missing from the layout above"
            f" but they exist in the room; estimate anyway. The answer must"
            f" be a positive number in {unit}.)")
    loc = entity_hints(mem, [n for n, ls in
                             (detail.get("entities") or {}).items()
                             if not ls])
    if loc:
        user += "\n\n" + loc
    val = None
    try:
        text = ctx["client"].chat(
            [{"role": "system", "content": NUM_SYSTEM},
             {"role": "user", "content": user}], json_mode=True,
            max_tokens=600)
        obj = parse_json_loose(text) or {}
        try:
            val = float(obj.get("answer"))
        except (TypeError, ValueError):
            val = None
    except LLMError as e:
        detail = {**detail, "llm_error": str(e)}
    if val is not None and val > 0.01:
        return _fmt(val, 2), {**detail, "fallback": "llm_layout"}
    # LLM refused/failed: deterministic scale-anchored backstop
    if unit == "meters":
        d = _fallback_distance_m(mem)
        return _fmt(d, 2), {**detail, "fallback": "scale_backstop",
                            "llm_answer": val}
    return "", {**detail, "fallback": "llm_layout",
                "llm_error": "no positive number"}


def answer_one(q: dict, mem: SceneMemory, mapping: Dict[str, List[str]],
               ctx: dict) -> Tuple[str, str, dict]:
    """Returns (pred, handler_name, detail)."""
    qt = q["question_type"]
    parsed = q.get("_parsed")
    if qt == "room_size_estimation":
        pred, detail = handle_room_size(q, mem, ctx)
        return pred, "room_size", detail
    if qt == "route_planning":
        pred, detail = handle_route(q, parsed, mem, mapping, ctx)
        return pred, "route_geom", detail
    if parsed is None:
        detail = {"error": "template extraction failed"}
        if qt in metrics.MCA_QUESTION_TYPES:
            if ctx["llm_fallback"]:
                pred, detail = llm_mcq_fallback(q, mem, ctx, detail)
            else:
                pred = "A"
        else:
            pred = ""
        return pred, "extract_fail", detail
    if qt == "object_size_estimation":
        pred, detail = handle_size(q, parsed, mem, mapping, ctx)
        return pred, "size_geom", detail
    if qt == "object_abs_distance":
        pred, detail = handle_abs_distance(q, parsed, mem, mapping, ctx)
        return pred, "absdist_geom", detail
    if qt == "object_counting":
        pred, detail = handle_counting(q, parsed, mem, mapping, ctx)
        return pred, "count_geom", detail
    if qt == "object_rel_distance":
        pred, detail = handle_rel_distance(q, parsed, mem, mapping, ctx)
        return pred, "reldist_geom", detail
    if qt in REL_DIR_TYPES:
        pred, detail = handle_rel_direction(q, parsed, mem, mapping, ctx)
        return pred, "reldir_geom", detail
    if qt == "obj_appearance_order":
        pred, detail = handle_appearance(q, parsed, mem, mapping, ctx)
        return pred, "appear_evidence", detail
    return "", "unknown_type", {"error": f"unhandled type {qt}"}


# ================================================================== main ====


def load_questions(path: str) -> List[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def resolve_scenes(arg: str, questions: List[dict], root: str) -> List[str]:
    if arg == "testbed":
        names = list(TESTBED)
    elif arg == "all":
        qscenes = {q["scene_name"] for q in questions}
        names = sorted(qscenes)
    else:
        names = [s.strip() for s in arg.split(",") if s.strip()]
    ok = []
    for s in names:
        d = os.path.join(root, s)
        if os.path.isdir(d) and scene_ok(d):
            ok.append(s)
        else:
            print(f"[skip] scene {s}: missing or build_report not ok",
                  flush=True)
    return ok


def check_extraction(questions: List[dict]):
    fails: Dict[str, List[dict]] = {}
    totals: Dict[str, int] = {}
    for q in questions:
        qt = q["question_type"]
        totals[qt] = totals.get(qt, 0) + 1
        if qt == "room_size_estimation":
            continue
        if extract_entities(q) is None:
            fails.setdefault(qt, []).append(q)
    print("extraction check over", len(questions), "questions")
    for qt in sorted(totals):
        n_fail = len(fails.get(qt, []))
        print(f"  {qt:35s} total={totals[qt]:5d} fails={n_fail}")
        for q in fails.get(qt, [])[:3]:
            print(f"      e.g. id={q['id']}: {q['question'][:100]!r}")


def summarize_matching(records: List[dict]) -> str:
    total = matched = 0
    for r in records:
        ents = (r.get("detail") or {}).get("entities") or {}
        for _, labels in ents.items():
            total += 1
            matched += 1 if labels else 0
    if not total:
        return "entity matching: n/a"
    return (f"entity matching: {matched}/{total} question entities matched "
            f"to memory labels ({100.0 * matched / total:.1f}%)")


def compare_absdist(records: List[dict]) -> str:
    """Offline surface-vs-center comparison from recorded details."""
    lines = []
    for policy in ("surface", "center"):
        scores = []
        for r in records:
            if r["question_type"] != "object_abs_distance":
                continue
            d = r.get("detail") or {}
            v = d.get(f"{policy}_m")
            pred = "" if v is None else f"{v:.2f}"
            if d.get("fallback"):
                pred = r.get("prediction", "")
            scores.append(metrics.score_record(
                "object_abs_distance", r["ground_truth"], pred))
        if scores:
            lines.append(f"  absdist policy {policy:8s}: "
                         f"MRA={100.0 * sum(scores) / len(scores):.2f} "
                         f"(n={len(scores)})")
    return "\n".join(lines) if lines else "  no abs_distance records"


def score_and_print(out_path: str):
    records = load_questions(out_path)
    agg = metrics.aggregate(records)
    per_type: Dict[str, List[float]] = {}
    for r in records:
        s = metrics.score_record(r["question_type"], r["ground_truth"],
                                 r.get("prediction", ""))
        per_type.setdefault(r["question_type"], []).append(s)
    print("\n=== official aggregate (metrics.py, x100) ===")
    print(metrics.tabulate(agg))
    print("\n=== per question_type (raw splits) ===")
    for qt in sorted(per_type):
        v = per_type[qt]
        print(f"  {qt:35s} n={len(v):4d} mean={100.0 * sum(v) / len(v):7.2f}")
    print("\n=== absdist policy comparison (from details) ===")
    print(compare_absdist(records))
    print("\n" + summarize_matching(records))


def process_scene(scene: str, qs: List[dict], args) -> List[dict]:
    """Answer all given questions of one scene; returns records."""
    client = None
    if not args.no_llm:
        try:
            client = LLMClient(cache_dir=os.path.join(CACHE_DIR, "llm"),
                               spend_path=os.path.join(CACHE_DIR, "spend.jsonl"),
                               model=args.model)
        except LLMError as e:
            print(f"[scene {scene}] LLM unavailable: {e}", flush=True)
    matcher = EntityMatcher(client, os.path.join(CACHE_DIR, "entity_map"))
    ctx = {"client": client, "absdist_policy": args.absdist_policy,
           "llm_fallback": args.llm_fallback and client is not None}
    mem = SceneMemory(os.path.join(args.scenes_root, scene))
    ents: List[str] = []
    for q in qs:
        q["_parsed"] = extract_entities(q)
        ents.extend(entities_of(q, q["_parsed"]))
    mapping = matcher.map_scene(scene, ents, mem.labels)
    records = []
    for q in qs:
        try:
            pred, handler, detail = answer_one(q, mem, mapping, ctx)
        except Exception as e:  # never crash the batch
            pred, handler = "", "handler_error"
            detail = {"error": f"{type(e).__name__}: {e}"}
        pred = str(pred).split()[0] if str(pred).split() else ""
        records.append({
            "id": q["id"], "scene_name": scene,
            "question_type": q["question_type"],
            "question": q["question"],
            "pred": pred, "gt": q["ground_truth"],
            "handler": handler, "detail": detail,
            # duplicate keys so metrics.score_jsonl works directly
            "prediction": pred, "ground_truth": q["ground_truth"],
        })
    note = getattr(mem, "_transform_note", None)
    if note:
        print(f"[scene {scene}] transform note: {note}", flush=True)
    return records


def _worker(job):
    scene, qs, args = job
    try:
        return scene, process_scene(scene, qs, args)
    except Exception as e:
        print(f"[scene {scene}] FAILED: {type(e).__name__}: {e}", flush=True)
        return scene, []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", default=DEFAULT_QUESTIONS)
    ap.add_argument("--scenes-root", default=DEFAULT_SCENES_ROOT)
    ap.add_argument("--scenes", default="testbed",
                    help="'testbed', 'all', or comma-separated scene names")
    ap.add_argument("--types", default="",
                    help="comma-separated question_type filter (calibration)")
    ap.add_argument("--limit", type=int, default=0,
                    help="max questions this run (0 = no limit)")
    ap.add_argument("--out", default=os.path.join(VSI_DIR, "outputs_mem",
                                                  "testbed.jsonl"))
    ap.add_argument("--score", action="store_true",
                    help="run metrics.py aggregation at the end")
    ap.add_argument("--absdist-policy", choices=["surface", "center"],
                    default=DEFAULT_ABSDIST_POLICY)
    ap.add_argument("--llm-fallback", action="store_true",
                    help="LLM-over-layout fallback when entities are absent")
    ap.add_argument("--no-sweep", action="store_true",
                    help="ablation: ignore <scene>_sweep_objects.json "
                         "(layout-only memory, i.e. the v1 configuration)")
    ap.add_argument("--no-llm", action="store_true",
                    help="fully offline (no entity-match LLM, no fallback)")
    ap.add_argument("--model", default="openai/gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel scene workers (<=8)")
    ap.add_argument("--check-extraction", action="store_true")
    args = ap.parse_args()
    args.workers = max(1, min(8, args.workers))
    if args.no_sweep:
        os.environ["SPATIALMEM_NO_SWEEP"] = "1"   # inherited by workers
        from spatialmem import spatial_memory as _sm
        _sm.USE_SWEEP = False

    questions = load_questions(args.questions)
    if args.check_extraction:
        check_extraction(questions)
        return

    scenes = resolve_scenes(args.scenes, questions, args.scenes_root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = set()
    if os.path.isfile(args.out):
        for r in load_questions(args.out):
            done.add(r["id"])

    by_scene: Dict[str, List[dict]] = {}
    n_planned = 0
    type_filter = {t.strip() for t in args.types.split(",") if t.strip()}
    for q in questions:
        if type_filter and q["question_type"] not in type_filter:
            continue
        if q["scene_name"] in set(scenes) and q["id"] not in done:
            if args.limit and n_planned >= args.limit:
                break
            by_scene.setdefault(q["scene_name"], []).append(q)
            n_planned += 1
    jobs = [(s, sorted(by_scene[s], key=lambda r: r["id"]), args)
            for s in scenes if by_scene.get(s)]
    print(f"{len(jobs)} scenes / {n_planned} questions to answer "
          f"({len(done)} already done)", flush=True)

    n_new = 0
    with open(args.out, "a") as out_f:
        def emit(scene, records):
            nonlocal n_new
            for rec in records:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            n_new += len(records)
            print(f"[scene {scene}] wrote {len(records)} records "
                  f"({n_new}/{n_planned})", flush=True)

        if args.workers == 1:
            for job in jobs:
                scene, records = _worker(job)
                emit(scene, records)
        else:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(args.workers) as pool:
                for scene, records in pool.imap_unordered(_worker, jobs):
                    emit(scene, records)

    print(f"\nwrote {n_new} new records to {args.out}")
    if args.score:
        score_and_print(args.out)


if __name__ == "__main__":
    main()
