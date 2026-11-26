"""Shared label semantics for the sweep pipeline and the counting eval.

Canonicalization = lowercase, underscores->spaces, synonym-group mapping.
Two labels are "same semantic class" when their canonical forms match or
their singularized head nouns match (dining chair ~ chair).
"""
import re

# labels normalized before lookup: lower, "_"->" ", collapse spaces
SYNONYM_GROUPS = [
    {"refrigerator", "fridge", "mini fridge"},
    {"sofa", "couch", "single-seat sofa", "single seater silver sofa",
     "single-seater sofa"},
    {"trash bin", "trash can", "garbage bin", "garbage can", "waste bin",
     "trashbin", "recycling bin", "bin"},
    {"tv", "television"},
    {"picture", "painting", "hanging picture", "drawing", "poster"},
    {"bathtub", "bath tub", "bathtube"},
    {"table", "dinning table", "dining table"},
    {"monitor", "computer monitor"},
    {"lamp", "standing lamps", "standing lamp", "floor lamp", "table lamp"},
    {"plant", "potted plant", "plants", "houseplant"},
    {"stove", "gas stove", "cooktop"},
    {"whiteboard", "electronic white board", "white board"},
    {"nightstand", "night stand", "bedside table"},
    {"shelf", "shelves", "wall shelf"},
    {"box", "boxes"},
]

_IRREGULAR_SINGULAR = {
    "shelves": "shelf", "boxes": "box", "dishes": "dish", "benches": "bench",
    "couches": "couch", "glasses": "glasses", "blinds": "blinds",
    "stairs": "stairs", "curtains": "curtain", "clothes": "clothes",
}

_CANON = {}
for group in SYNONYM_GROUPS:
    rep = sorted(group)[0]
    for term in group:
        _CANON[term] = rep


def normalize(label):
    s = re.sub(r"\s+", " ", label.strip().lower().replace("_", " "))
    return s


def singularize(word):
    if word in _IRREGULAR_SINGULAR:
        return _IRREGULAR_SINGULAR[word]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def canon(label):
    s = normalize(label)
    return _CANON.get(s, s)


def head_noun(label):
    return singularize(canon(label).split()[-1])


def same_semantic_class(a, b):
    ca, cb = canon(a), canon(b)
    return ca == cb or head_noun(ca) == head_noun(cb)
