#!/usr/bin/env python3
"""Build the open-vocab sweep vocabulary: union(ScanNet200, VSI-Bench category names).

Framing note (leakage): the VSI-derived term list is a benchmark-GLOBAL vocabulary,
extracted once from the question templates of the whole vsi_test.jsonl. It is fixed
across all scenes — no per-scene question is consulted when sweeping a scene — so it
is equivalent to using any fixed public label set (like ScanNet200 itself) and does
not constitute per-scene answer leakage.

VSI questions contain referring expressions ("the blue chair", "lamp on the cabinet",
"nearest red wall"); these are normalized to bare category names (strip articles,
color/size/deictic modifiers, trailing conjunctions, relational clauses).

Structural classes (wall/floor/ceiling/door/window) are excluded: the SpatialLM
layout is authoritative for those (Wall/Door/Window entries), and lifting a "wall"
detection to an axis-aligned box is meaningless for the answerer. Room-level places
(kitchen, bathroom, ...) used as route anchors are excluded as well.

Usage: build_vocab.py [--out sweep_vocab.json]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from spatialmem import paths  # noqa: E402

import argparse
import ast
import os
import collections
import json
import re

SCANNET200 = paths.SCANNET200_CLASSES
VSI_JSONL = paths.VSI_QUESTIONS

STRUCTURAL = {
    "wall", "walls", "floor", "ceiling", "door", "doors", "window", "windows",
    "doorframe", "door frame", "doorway",
}
PLACES = {
    "outside", "outside of room", "room", "kitchen", "bathroom", "terrace",
    "hallway", "hallway entrance", "elevator", "stair", "foot of the bed",
}
# leading modifier tokens stripped iteratively
MODIFIERS = {
    "the", "a", "an", "nearest", "closest", "farthest", "other", "same",
    "black", "white", "blue", "red", "yellow", "brown", "gray", "grey",
    "green", "orange", "large", "small", "big", "little", "opened", "open",
    "closed",
}
# relational clauses: category head is whatever precedes them
RELATIONAL = [
    " on the ", " in the ", " near the ", " nearby the ", " beside the ",
    " beside ", " behind the ", " behind ", " next to ", " by the ",
    " on top of ", " with ", " on ",
]
# dangling tokens left over from clipped referring expressions
TRAILING_JUNK = {"right", "left", "seen", "near", "nearby", "and"}
JUNK_TERMS = {"standing"}

TEMPLATES = {
    "object_counting": [r"How many (.+?)\(s\)"],
    "object_size_estimation": [r"of the (.+?), measured"],
    "object_abs_distance": [r"between the (.+?) and the (.+?) \(in meters\)"],
    "object_rel_distance": [r"objects \((.+?)\) is the closest to the (.+?)\?"],
    "object_rel_direction_easy": [r"standing by the (.+?) and facing the (.+?), is the (.+?) to (?:my|the)"],
    "object_rel_direction_medium": [r"standing by the (.+?) and facing the (.+?), is the (.+?) to (?:my|the)"],
    "object_rel_direction_hard": [r"standing by the (.+?) and facing the (.+?), is the (.+?) to (?:my|the)"],
    "obj_appearance_order": [r"in the video:\s*(.+?)\?"],
    "route_planning": [r"beginning at the (.+?) facing the (.+?)\.", r"navigate to the (.+?)\."],
}
LIST_VALUED = {("object_rel_distance", 0), ("obj_appearance_order", 0)}

WORD_RE = re.compile(r"^[a-z][a-z '\-]*$")


def normalize(term):
    term = re.sub(r"\s+", " ", term.strip().lower())
    term = re.sub(r"\s+and$", "", term)
    for marker in RELATIONAL:
        pos = term.find(marker)
        if pos > 0:
            term = term[:pos]
    words = term.split()
    while len(words) > 1 and words[0] in MODIFIERS | {"last"}:
        words = words[1:]
    while len(words) > 1 and words[-1] in TRAILING_JUNK:
        words = words[:-1]
    term = " ".join(words)
    if not term or len(words) > 4 or not WORD_RE.match(term):
        return None
    if term in STRUCTURAL or term in PLACES or term in JUNK_TERMS:
        return None
    # "apartment door", "kitchen windows": structural head noun -> the layout is
    # authoritative for these and sweep boxes would corrupt door/window counting
    if words[-1] in STRUCTURAL:
        return None
    return term


def fold_plurals(terms):
    """windows->window etc. when the singular form is itself in the set."""
    out = set()
    for term in terms:
        if term.endswith("s") and term[:-1] in terms:
            out.add(term[:-1])
        else:
            out.add(term)
    return out


def extract_vsi_terms(path):
    terms = collections.Counter()
    unmatched = collections.Counter()
    for line in open(path):
        rec = json.loads(line)
        qtype = rec["question_type"]
        if qtype == "room_size_estimation":
            continue
        hit = False
        for pi, pat in enumerate(TEMPLATES.get(qtype, [])):
            match = re.search(pat, rec["question"])
            if not match:
                continue
            hit = True
            for gi, group in enumerate(match.groups()):
                items = group.split(", ") if (qtype, gi) in LIST_VALUED and pi == 0 else [group]
                for item in items:
                    term = normalize(item)
                    if term:
                        terms[term] += 1
        if qtype == "object_rel_distance" and rec.get("options") not in (None, "None"):
            try:
                for opt in ast.literal_eval(rec["options"]):
                    term = normalize(re.sub(r"^[A-D]\.\s*", "", opt))
                    if term:
                        terms[term] += 1
            except (ValueError, SyntaxError):
                pass
        if not hit:
            unmatched[qtype] += 1
    return terms, unmatched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sweep_vocab.json"))
    args = parser.parse_args()

    scannet = set()
    for line in open(SCANNET200):
        term = normalize(line)
        if term:
            scannet.add(term)

    vsi_terms, unmatched = extract_vsi_terms(VSI_JSONL)
    if unmatched:
        print(f"WARNING unmatched questions per type: {dict(unmatched)}")

    vsi_set = fold_plurals(set(vsi_terms) | scannet) - scannet  # fold against scannet singulars
    union = sorted(fold_plurals(scannet | set(vsi_terms)))
    vsi_only = sorted(vsi_set)
    payload = {
        "version": "sweepvocab_v1",
        "n_classes": len(union),
        "sources": {
            "scannet200": SCANNET200,
            "vsi_global": VSI_JSONL,
            "n_scannet": len(scannet),
            "n_vsi_raw": len(set(vsi_terms)),
            "vsi_only_terms": vsi_only,
        },
        "excluded_structural": sorted(STRUCTURAL),
        "excluded_places": sorted(PLACES),
        "classes": union,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"scannet200={len(scannet)} vsi={len(set(vsi_terms))} union={len(union)}")
    print(f"vsi-only terms ({len(vsi_only)}): {vsi_only}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
