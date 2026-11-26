#!/usr/bin/env python
"""Unit tests for the deterministic pieces of answer_from_memory (geometry,
layout parsing, template extraction, direction classification, appearance
option scoring, route solving, evidence filtering).  Plain asserts -- run
directly, no pytest in the env:

  python test_answer_from_memory.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402

import math
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from spatialmem.spatial_memory import (
    Obj, center_distance, convex_hull, egocentric_angle_deg, grid_filter_xy,
    heading_angle_deg, obb_corners_xy, parse_layout, polygon_area,
    rect_dist_2d, surface_distance,
)
import answer_from_memory as afm


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


# ---------------------------------------------------------------- layout ----

LAYOUT_SNIPPET = """wall_0=Wall(0.0,0.0,0.0,4.0,0.0,0.0,2.9,0.0)
wall_1=Wall(4.0,0.0,0.0,4.0,3.0,0.0,2.9,0.0)
door_0=Door(wall_0,2.0,0.0,1.1,0.9,2.2)
window_0=Window(wall_1,4.0,1.5,1.6,1.2,1.0)
bbox_0=Bbox(sofa,1.0,1.0,0.4,-3.1416,2.0,0.8,0.8)
bbox_1=Bbox(dining_chair,3.0,2.0,0.4,-1.5708,0.5,0.5,0.9)
"""


def test_parse_layout():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(LAYOUT_SNIPPET)
        path = f.name
    lay = parse_layout(path)
    os.unlink(path)
    assert len(lay.walls) == 2
    assert len(lay.doors) == 1 and len(lay.windows) == 1
    assert len(lay.boxes) == 2
    sofa = lay.boxes[0]
    assert sofa.label == "sofa" and approx(sofa.sx, 2.0)
    assert approx(sofa.rot, -3.1416)
    # door oriented along wall_0 (x axis)
    assert approx(lay.doors[0].rot, 0.0)
    # window on wall_1 (y axis): rot pi/2
    assert approx(lay.windows[0].rot, math.pi / 2, 1e-3)


# -------------------------------------------------------------- geometry ----

def test_obb_and_distances():
    # two unit boxes 3 m apart on x, no rotation
    a = Obj("a", 0, 0, 0.5, 0.0, 1, 1, 1)
    b = Obj("b", 3, 0, 0.5, 0.0, 1, 1, 1)
    assert approx(center_distance(a, b), 3.0)
    assert approx(surface_distance(a, b), 2.0)  # 3 - 0.5 - 0.5

    # overlapping boxes -> surface distance 0
    c = Obj("c", 0.5, 0.0, 0.5, 0.0, 1, 1, 1)
    assert approx(surface_distance(a, c), 0.0)

    # z-separated stacked boxes: xy overlap, z gap 1.0
    d = Obj("d", 0, 0, 2.5, 0.0, 1, 1, 1)
    assert approx(surface_distance(a, d), 1.0)

    # rotated box: 45 deg square, corner reaches sqrt(2)/2 toward b
    e = Obj("e", 0, 0, 0.5, math.pi / 4, 1, 1, 1)
    exp = 3.0 - math.sqrt(2) / 2 - 0.5
    assert approx(surface_distance(e, b), exp, 1e-6)

    # containment -> 0
    big = Obj("big", 0, 0, 0.5, 0.0, 4, 4, 1)
    small = Obj("small", 0.2, 0.2, 0.5, 0.3, 0.5, 0.5, 1)
    assert approx(surface_distance(big, small), 0.0)


def test_rect_dist_direct():
    A = obb_corners_xy(0, 0, 2, 2, 0)
    B = obb_corners_xy(5, 0, 2, 2, 0)
    assert approx(rect_dist_2d(A, B), 3.0)
    # diagonal separation: closest corners (1,1) and (3,3) -> 2*sqrt(2)
    C = obb_corners_xy(4, 4, 2, 2, 0)
    assert approx(rect_dist_2d(A, C), 2 * math.sqrt(2))


def test_hull_and_area():
    pts = np.array([[0, 0], [4, 0], [4, 3], [0, 3], [2, 1.5], [1, 1]])
    hull = convex_hull(pts)
    assert approx(polygon_area(hull), 12.0)
    # grid filter drops an isolated flyer
    base = np.random.RandomState(0).uniform(0, 1, size=(200, 2))
    fly = np.array([[50.0, 50.0]])
    filt = grid_filter_xy(np.vstack([base, fly]), cell=0.2, min_pts=3)
    assert (filt.max(axis=0) < 2.0).all()


def test_egocentric_angles():
    a, b = (0, 0), (0, 1)  # facing +y
    assert approx(egocentric_angle_deg(a, b, (-1, 1)), 45.0)   # front-left
    assert approx(egocentric_angle_deg(a, b, (1, 1)), -45.0)   # front-right
    assert approx(egocentric_angle_deg(a, b, (-1, -1)), 135.0)  # back-left
    assert approx(egocentric_angle_deg(a, b, (1, -1)), -135.0)  # back-right
    assert egocentric_angle_deg(a, a, (1, 1)) is None
    # heading form
    assert approx(heading_angle_deg((0, 1), (-1, 0)), 90.0)   # left
    assert approx(heading_angle_deg((0, 1), (1, 0)), -90.0)   # right
    assert approx(abs(heading_angle_deg((0, 1), (0, -1))), 180.0)  # back


def test_direction_words():
    mem = _dummy_mem()
    mapping = {"a": ["a"], "b": ["b"], "c": ["c"]}
    ctx = {"llm_fallback": False, "client": None, "absdist_policy": "surface"}

    def ask(qt, cpos, options):
        mem.layout.boxes[2].cx, mem.layout.boxes[2].cy = cpos
        q = {"question_type": qt, "question": "", "options": options}
        parsed = {"a": "a", "b": "b", "c": "c"}
        return afm.handle_rel_direction(q, parsed, mem, mapping, ctx)

    # easy: A at origin faces B at (0,1); C at (-1, 0.5) is left
    pred, det = ask("object_rel_direction_easy", (-1, 0.5),
                    ["A. right", "B. left"])
    assert pred == "B", det
    # medium: C behind (0.3, -2) -> back
    pred, det = ask("object_rel_direction_medium", (0.3, -2),
                    ["A. left", "B. back", "C. right"])
    assert pred == "B", det
    # hard: C at (1, -1) -> back-right
    pred, det = ask("object_rel_direction_hard", (1, -1),
                    ["A. front-right", "B. back-left", "C. back-right",
                     "D. front-left"])
    assert pred == "C", det


def _dummy_mem():
    mem = object.__new__(afm.SceneMemory)
    mem.scene_dir = "/nonexistent"
    mem.scene = "dummy"
    from spatialmem.spatial_memory import Layout
    mem.layout = Layout()
    mem.layout.boxes = [
        Obj("a", 0, 0, 0.5, 0, 0.5, 0.5, 1, index=0),
        Obj("b", 0, 1, 0.5, 0, 0.5, 0.5, 1, index=1),
        Obj("c", 1, 1, 0.5, 0, 0.5, 0.5, 1, index=2),
    ]
    mem._ply = None
    mem._ply_loaded = True
    mem._evidence = {"a": [3], "b": [1], "c": [7]}
    mem._sim_counts = {"a": 1, "b": 1, "c": 2}
    mem._track_firsts = {}
    mem._descriptions = {}
    mem._transform_note = None
    return mem


# ------------------------------------------------------------ extraction ----

def test_extraction_templates():
    cases = [
        ({"question_type": "object_counting",
          "question": "How many table(s) are in this room?"},
         {"name": "table"}),
        ({"question_type": "object_size_estimation",
          "question": "What is the length of the longest dimension (length, "
                      "width, or height) of the refrigerator, measured in "
                      "centimeters?"},
         {"name": "refrigerator"}),
        ({"question_type": "object_abs_distance",
          "question": "Measuring from the closest point of each object, what "
                      "is the distance between the washer and the "
                      "refrigerator (in meters)?"},
         {"a": "washer", "b": "refrigerator"}),
    ]
    for q, want in cases:
        got = afm.extract_entities(q)
        assert got == want, (q, got)

    q = {"question_type": "object_rel_distance",
         "question": "Measuring from the closest point of each object, which "
                     "of these objects (laptop, door, chair, trash can) is "
                     "the closest to the bed?",
         "options": ["A. laptop", "B. door", "C. chair", "D. trash can"]}
    got = afm.extract_entities(q)
    assert got["target"] == "bed"
    assert got["candidates"]["D"] == "trash can"

    q = {"question_type": "object_rel_direction_hard",
         "question": "If I am standing by the refrigerator and facing the "
                     "washer, is the sofa to my front-left, front-right, "
                     "back-left, or back-right?\nThe directions refer to..."}
    got = afm.extract_entities(q)
    assert got == {"a": "refrigerator", "b": "washer", "c": "sofa"}

    q = {"question_type": "obj_appearance_order",
         "question": "What will be the first-time appearance order of the "
                     "following categories in the video: chair, bed, "
                     "microwave, pan?"}
    got = afm.extract_entities(q)
    assert got == {"categories": ["chair", "bed", "microwave", "pan"]}


def test_route_extraction():
    text = ("You are a robot beginning at the bed facing the tv. You want "
            "to navigate to the toilet. You will perform the following "
            "actions (Note: for each [please fill in], choose either 'turn "
            "back,' 'turn left,' or 'turn right.'): 1. Go forward until the "
            "TV 2. [please fill in] 3. Go forward until the shower 4. "
            "[please fill in] 5. Go forward until the toilet. You have "
            "reached the final destination.")
    got = afm.extract_route(text)
    assert got is not None
    assert got["a"] == "bed" and got["b"] == "tv"
    assert got["steps"] == [("FWD", "tv"), "FILL", ("FWD", "shower"),
                            "FILL", ("FWD", "toilet")]
    # single-fill variant + positional stop + typo tolerance
    text2 = ("You are a robot beginning at the sink and facing the heater. "
             "You want to navigate to the doorframe. You will perform the "
             "following actions (Note: for each [please fill in], choose "
             "either 'turn back,' 'turn left,' or 'turn right.'): 1. "
             "[please fill in] 2. Go foward until the trash bin is on your "
             "right. You have reached the final destination.")
    got2 = afm.extract_route(text2)
    assert got2 is not None
    assert got2["steps"] == ["FILL", ("FWD", "trash bin")]
    ents = afm.entities_of({"question_type": "route_planning"}, got2)
    assert set(ents) == {"sink", "heater", "trash bin"}


def test_route_geometry():
    mem = _dummy_mem()
    # a at (0,0), b at (0,1), c at (1,1): start at a facing b;
    # 1. fill; 2. forward until c  -> c is 45deg right of heading -> right
    mapping = {"a": ["a"], "b": ["b"], "c": ["c"]}
    ctx = {"llm_fallback": False, "client": None, "absdist_policy": "surface"}
    parsed = {"a": "a", "b": "b", "back_to": None,
              "steps": ["FILL", ("FWD", "c")]}
    q = {"question_type": "route_planning", "question": "",
         "options": ["A. Turn Back", "B. Turn Left", "C. Turn Right"]}
    pred, det = afm.handle_route(q, parsed, mem, mapping, ctx)
    assert pred == "C", det
    assert det["turns"] == ["right"], det

    # two-fill route: a->b (heading +y), turn to c (right), then from c turn
    # back to a: heading at c is (1,0); a-c = (-1,-1) -> +/-135 -> back
    parsed2 = {"a": "a", "b": "b", "back_to": None,
               "steps": ["FILL", ("FWD", "c"), "FILL", ("FWD", "a")]}
    q2 = {"question_type": "route_planning", "question": "",
          "options": ["A. Turn Right, Turn Back", "B. Turn Left, Turn Left",
                      "C. Turn Back, Turn Right"]}
    pred2, det2 = afm.handle_route(q2, parsed2, mem, mapping, ctx)
    assert det2["turns"] == ["right", "back"], det2
    assert pred2 == "A", det2

    # back_to variant: standing at a with back to b -> heading (0,-1);
    # c at (1,1) is 45+90=135 back-left => classified back
    parsed3 = {"a": "a", "b": None, "back_to": "b",
               "steps": ["FILL", ("FWD", "c")]}
    pred3, det3 = afm.handle_route(q, parsed3, mem, mapping, ctx)
    assert det3["turns"] == ["back"], det3


def test_classify_turn():
    assert afm.classify_turn(90.0) == "left"
    assert afm.classify_turn(-90.0) == "right"
    assert afm.classify_turn(179.0) == "back"
    assert afm.classify_turn(-140.0) == "back"
    assert afm.classify_turn(10.0) == "left"
    assert afm.classify_turn(-10.0) == "right"
    assert afm.parse_turn_option("Turn Back, Turn Left") == ["back", "left"]


def test_norm_variants_and_trivial_match():
    assert "table" in afm._norm_variants("table(s)")
    assert "trash_can" in afm._norm_variants("trash can")
    assert "curtain" in afm._norm_variants("curtains")
    m = afm.EntityMatcher(None, tempfile.mkdtemp())
    got = m.map_scene("t1", ["sofa", "curtains", "spaceship", "chair", "tv"],
                      ["sofa", "curtain", "tv_cabinet", "dining_chair",
                       "bar_chair"])
    assert got["sofa"] == ["sofa"]
    assert got["curtains"] == ["curtain"]
    assert got["spaceship"] == []  # no client -> unmatched, no crash
    # head-noun compound match: chair -> *_chair but tv NOT-> tv_cabinet
    assert got["chair"] == ["bar_chair", "dining_chair"]
    assert got["tv"] == []


# ------------------------------------------------------------ appearance ----

def test_appearance_ordering():
    mem = _dummy_mem()  # first frames: a=3, b=1, c=7
    ctx = {"llm_fallback": False, "client": None, "absdist_policy": "surface"}
    mapping = {"a": ["a"], "b": ["b"], "c": ["c"], "zz": []}
    q = {"question_type": "obj_appearance_order", "question": "",
         "options": ["A. a, b, c", "B. b, a, c", "C. c, b, a"]}
    parsed = {"categories": ["a", "b", "c"]}
    pred, det = afm.handle_appearance(q, parsed, mem, mapping, ctx)
    assert pred == "B", det
    # unknown category still picks best partial agreement (b before a)
    q2 = {"question_type": "obj_appearance_order", "question": "",
          "options": ["A. a, zz, b, c", "B. b, a, zz, c", "C. c, zz, b, a"]}
    parsed2 = {"categories": ["a", "b", "c", "zz"]}
    pred2, det2 = afm.handle_appearance(q2, parsed2, mem, mapping, ctx)
    assert pred2 == "B", det2
    # track firsts participate: track says c earlier than evidence
    mem2 = _dummy_mem()
    mem2._track_firsts = {"c": 0}
    pred3, det3 = afm.handle_appearance(q, parsed, mem2, mapping, ctx)
    assert det3["first_frames"]["c"] == 0, det3


# --------------------------------------------------------------- counting ---

def test_counting_uses_sim_and_evidence():
    mem = _dummy_mem()  # c: 1 layout box but 2 simultaneous detections
    assert mem.count(["c"]) == 2
    assert mem.count(["a", "b"]) == 2  # two layout boxes
    # label with describe evidence only (no layout box)
    mem._evidence["ghost"] = [5]
    assert mem.count(["ghost"]) == 1


# ------------------------------------------------------------ room size -----

def test_room_size_policy():
    mem = _dummy_mem()
    calls = {}

    def fake_area():
        return dict(hull=10.0, hull_raw=10.5, grid=8.0, walls=12.0,
                    allpts=14.0, n_floor_pts=1000)

    mem.room_area = fake_area
    pred, det = afm.handle_room_size({}, mem, {})
    assert pred == "14.0", (pred, det)
    assert det["source"] == "allpts"

    def fake_area2():
        return dict(hull=9.0, hull_raw=None, grid=None, walls=None,
                    allpts=None, n_floor_pts=200)

    mem.room_area = fake_area2
    pred2, det2 = afm.handle_room_size({}, mem, {})
    assert pred2 == "9.0" and det2["source"] == "floor_hull"


def test_text_mention_evidence():
    mem = _dummy_mem()
    mem._describe_texts = {"a": {3: "a wooden thing with a small pillow"}}
    assert mem.mention_first_frame(["pillow"]) == 3
    assert mem.mention_first_frame(["pillows"]) == 3  # plural tolerated
    assert mem.mention_first_frame(["micro_wave"]) is None
    assert mem.mention_labels(["pillow"]) == ["a"]
    ctx = {"llm_fallback": False, "client": None, "absdist_policy": "surface"}
    mapping = {"a": ["a"], "b": ["b"], "pillow": []}
    q = {"question_type": "obj_appearance_order", "question": "",
         "options": ["A. b, pillow, a", "B. pillow, a, b", "C. a, b, pillow"]}
    parsed = {"categories": ["a", "b", "pillow"]}
    pred, det = afm.handle_appearance(q, parsed, mem, mapping, ctx)
    # observed: b@1, a@3, pillow@3(text) -> b before a; b before pillow
    assert det["evidence_src"]["pillow"] == "text", det
    assert pred == "A", det


# ------------------------------------------------------------ formatting ----

def test_scorer_compat():
    import metrics
    # our numeric formats parse under official first-token rules
    assert metrics.score_record("room_size_estimation", "12.0", "12.0") == 1.0
    assert metrics.score_record("object_size_estimation", "100", "95") > 0.5
    assert metrics.score_record("object_rel_distance", "C", "C") == 1.0
    # official fuzzy_matching keeps the first token and strips the period,
    # so "A. Turn Back" also parses to the letter A
    assert metrics.score_record("route_planning", "A", "A. Turn Back") == 1.0
    assert metrics.score_record("route_planning", "A", "A") == 1.0
    # counting: pred 0 when gt>0 scores 0 (documented honest-absence policy)
    assert metrics.score_record("object_counting", "3", "0") == 0.0


def test_reldist_center_tiebreak():
    mem = _dummy_mem()
    mem.layout.boxes = [
        Obj("t", 0, 0, 0.5, 0, 2.0, 2.0, 1, index=0),
        Obj("near", 1.2, 0, 0.5, 0, 1.0, 1.0, 1, index=1),
        Obj("far", 0, 1.4, 0.5, 0, 1.0, 1.0, 1, index=2),
    ]
    parsed = {"target": "t", "candidates": {"A": "far", "B": "near"}}
    mapping = {"t": ["t"], "near": ["near"], "far": ["far"]}
    ctx = {"llm_fallback": False, "client": None, "absdist_policy": "surface"}
    q = {"question_type": "object_rel_distance", "question": "",
         "options": ["A. far", "B. near"]}
    pred, det = afm.handle_rel_distance(q, parsed, mem, mapping, ctx)
    # both candidates touch the target -> surface saturates at 0.0
    assert det["per_candidate"]["A"]["surface_m"] == 0.0
    assert det["per_candidate"]["B"]["surface_m"] == 0.0
    # center distance breaks the tie toward the nearer candidate
    assert pred == "B", det


def run_all():
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"all {len(fns)} tests passed")


if __name__ == "__main__":
    run_all()
