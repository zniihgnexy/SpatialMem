#!/usr/bin/env python3
"""Parse free-text VLM answers into structured predictions for scoring.
Derived from the recon characterization of the video_baselines output shapes
(fenced JSON / single-quoted dict / pure prose / failure sentinels)."""
import re, json, ast

REL = ["attached", "above", "below", "behind", "front", "left", "right", "near", "on"]
FAIL_SENTINELS = ("No parts in content", "Error:", "No valid JSON", "No answer",
                  "No output", "RESOURCE_EXHAUSTED", "quota")


def _strip_fence(t):
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    return m.group(1).strip() if m else t.strip()

def _loads_loose(t):
    s = _strip_fence(t)
    for fn in (json.loads, ast.literal_eval):
        try:
            v = fn(s)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        for fn in (json.loads, ast.literal_eval):
            try:
                return fn(m.group(0))
            except Exception:
                pass
    return None


def parse_vlm(answer_text, task, gt_options=None):
    raw = answer_text or ""
    if (not raw.strip()) or any(s in raw for s in FAIL_SENTINELS):
        return {"parsed": None, "method": "fail_sentinel", "raw": raw[:200]}
    low = raw.lower()
    gt_options = gt_options or {}

    if task == "relation":
        rel = None
        for r in REL:                       # most-specific first
            if re.search(rf"\b{r}\b", low):
                rel = r; break
        d = _loads_loose(raw)
        if d:
            for k in ("relation", "answer", "rel"):
                if k in d and str(d[k]).lower() in REL:
                    rel = str(d[k]).lower(); break
        return {"parsed": {"relation": rel}, "method": "regex", "raw": raw[:200]}

    if task == "retrieval":
        d = _loads_loose(raw)
        present = None
        if d and "answer" in d:
            present = str(d["answer"]).lower().startswith("y")
        elif re.search(r"\b(yes|i can see|is (visible|present|located)|there is)\b", low):
            present = True
        elif re.search(r"\b(no|not (visible|present)|cannot (see|find)|isn'?t|there is no)\b", low):
            present = False
        named = None
        for lbl in gt_options.get("candidate_labels", []):
            if re.search(rf"\b{re.escape(lbl.replace('_', ' '))}\b", low):
                named = lbl; break
        return {"parsed": {"present": present, "named_object": named},
                "method": "regex+json", "raw": raw[:200]}

    if task == "description":
        COLORS = ["black", "white", "gray", "grey", "green", "blue", "red", "brown",
                  "beige", "yellow", "dark", "light", "silver", "wood", "wooden",
                  "tan", "cream", "orange", "pink", "purple", "gold", "metallic", "glass"]
        found = sorted({("gray" if c == "grey" else c) for c in COLORS
                        if re.search(rf"\b{c}\b", low)})
        loc = re.findall(r"on the \w+ side|against the \w+ wall|in the \w+ (?:corner|of the room)|"
                         r"underneath [\w ]+|near (?:the )?\w+|by the (?:window|door)", low)
        return {"parsed": {"colors": found, "locs": loc[:3]}, "method": "regex", "raw": raw[:200]}

    raise ValueError(f"unknown task {task}")
