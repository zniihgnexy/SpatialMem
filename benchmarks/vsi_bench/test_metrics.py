"""Unit tests for the vendored official VSI-Bench scorer (metrics.py).

Run with either:
    python -m pytest test_metrics.py -v
    python test_metrics.py            (plain-assert fallback, no pytest needed)

All expected values are hand-computed against the official implementation
(thinking-in-space @ 51e089c, lmms_eval/tasks/vsibench/utils.py).
Threshold grid: theta in {0.50, 0.55, ..., 0.95}; tolerance 1-theta in
{0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05}; pass iff
|pred-gt|/gt <= 1-theta (note: <=, not <).
"""

import math

import numpy as np

from metrics import (
    CANONICAL_TASKS,
    MCA_QUESTION_TYPES,
    NA_QUESTION_TYPES,
    aggregate,
    exact_match,
    extract_number,
    fuzzy_matching,
    mean_relative_accuracy,
    score_record,
    to_float,
)

APPROX = 1e-9


def _close(a, b, tol=APPROX):
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


# ----------------------------- MRA grid ---------------------------------

def test_mra_threshold_grid_has_exactly_ten_points():
    # official: num_pts = (end-start)/interval + 2 -> int(...) == 10 due to
    # IEEE-754 (0.95-0.5 == 0.44999999999999996), NOT 11.
    num_pts = int((0.95 - 0.5) / 0.05 + 2)
    assert num_pts == 10
    grid = np.linspace(0.5, 0.95, num_pts)
    assert len(grid) == 10
    assert _close(grid[0], 0.50)
    assert _close(grid[-1], 0.95)
    # uniform 0.05 spacing
    assert all(_close(d, 0.05, tol=1e-12) for d in np.diff(grid))


# ------------------------- MRA hand-computed ----------------------------

def test_mra_exact_prediction_scores_one():
    # rel err 0 passes all 10 thresholds
    assert _close(mean_relative_accuracy(26.4, 26.4, 0.5, 0.95, 0.05), 1.0)


def test_mra_twelve_percent_error_scores_point_eight():
    # gt=100, pred=112 -> rel err 0.12; passes tolerances
    # {0.50,0.45,0.40,0.35,0.30,0.25,0.20,0.15} = 8 of 10 -> 0.8
    assert _close(mean_relative_accuracy(112.0, 100.0, 0.5, 0.95, 0.05), 0.8)


def test_mra_fifty_percent_error_passes_only_theta_half():
    # gt=100, pred=150 -> rel err exactly 0.5; official comparison is <=,
    # so theta=0.5 (tolerance 0.5) still passes -> 1/10 = 0.1.
    # (With strict < this would be 0.0 -- documents the official semantics.)
    assert _close(mean_relative_accuracy(150.0, 100.0, 0.5, 0.95, 0.05), 0.1)


def test_mra_four_percent_error_scores_one():
    # rel err 0.04 <= 0.05 passes even the tightest threshold -> 1.0
    assert _close(mean_relative_accuracy(104.0, 100.0, 0.5, 0.95, 0.05), 1.0)


def test_mra_gross_error_scores_zero():
    # rel err 3.0 fails everything
    assert _close(mean_relative_accuracy(400.0, 100.0, 0.5, 0.95, 0.05), 0.0)


def test_mra_is_asymmetric_normalized_by_gt():
    # underestimate: gt=4, pred=2 -> rel err |2-4|/4 = 0.5 -> 0.1
    assert _close(mean_relative_accuracy(2.0, 4.0, 0.5, 0.95, 0.05), 0.1)


def test_mra_ten_percent_error_float_boundary():
    # gt=10, pred=11 -> rel err float(0.1); the theta=0.9 grid point is
    # 0.8999999999999999 in float64, so tolerance 1-theta = 0.10000000000000009
    # and 0.1 <= it -> passes; only theta=0.95 fails -> 9/10 = 0.9.
    # Pinned empirically to the official implementation's float behavior.
    assert _close(mean_relative_accuracy(11.0, 10.0, 0.5, 0.95, 0.05), 0.9)


# ---------------------- extraction: MCQ (official) ----------------------

def test_mcq_letter_with_trailing_period_and_text():
    # fuzzy_matching("A. 3.5 m") -> "A." -> rstrip(".") -> "A"
    assert fuzzy_matching("A. 3.5 m") == "A"
    assert _close(score_record("object_rel_distance", "A", "A. 3.5 m"), 1.0)


def test_mcq_case_insensitive():
    assert _close(exact_match("b", "B"), 1.0)
    assert _close(score_record("route_planning", "B", "b."), 1.0)


def test_mcq_wrong_letter_scores_zero():
    assert _close(score_record("obj_appearance_order", "A", "B"), 0.0)


def test_mcq_option_text_has_no_fallback():
    # official code compares first token only -- answering with option text
    # instead of its letter scores 0.  Mirrored deliberately.
    assert _close(score_record("object_rel_direction_easy", "A", "front-left"), 0.0)


# ------------------- extraction: numbers (official) ---------------------

def test_number_first_token_with_unit_suffix():
    # "62 cm" -> first token "62" -> 62.0 (no unit conversion anywhere)
    assert to_float(fuzzy_matching("62 cm")) == 62.0
    assert _close(score_record("object_size_estimation", "62", "62 cm"), 1.0)
    assert _close(score_record("object_abs_distance", "0.62", "0.62 m"), 1.0)
    assert _close(score_record("room_size_estimation", "26.4", "26.4"), 1.0)


def test_number_prose_fails_under_official_mode():
    # official parser only reads the FIRST token: "about" -> None -> 0.0
    assert to_float(fuzzy_matching("about 62 centimeters")) is None
    assert _close(score_record("object_size_estimation", "62", "about 62 centimeters"), 0.0)


def test_number_unparseable_worst_case_zero():
    assert _close(score_record("object_counting", "4", "several"), 0.0)
    assert _close(score_record("object_counting", "4", ""), 0.0)


def test_counting_scored_with_mra_not_exact_match():
    # per official code object_counting is in NA_QUESTION_TYPES -> MRA.
    assert "object_counting" in NA_QUESTION_TYPES
    # gt=8, pred=9 -> rel err 0.125 -> passes 8 tolerances -> 0.8 partial credit
    assert _close(score_record("object_counting", "8", "9"), 0.8)
    assert _close(score_record("object_counting", "4", "4"), 1.0)


# ---------------------- extraction: lenient (lmms-eval) -----------------

def test_lenient_extract_number():
    assert extract_number("about 62 centimeters") == 62.0
    assert extract_number("three") == 3.0
    assert extract_number("There are 3 boxes.") == 3.0
    assert extract_number("one apple, room 2") == 1.0  # first mention wins
    assert extract_number("no idea") is None


def test_lenient_mode_scores_prose():
    assert _close(
        score_record("object_size_estimation", "62", "about 62 centimeters", mode="lenient"),
        1.0,
    )
    # official mode must stay strict
    assert _close(
        score_record("object_size_estimation", "62", "about 62 centimeters", mode="official"),
        0.0,
    )


# ----------------------------- aggregation ------------------------------

def _rec(qt, gt, pred):
    return {"question_type": qt, "ground_truth": gt, "prediction": pred}


def test_rel_direction_merge_is_split_averaged_not_question_weighted():
    # easy: 1 question, correct        -> split acc 1.0
    # medium: 3 questions, all wrong   -> split acc 0.0
    # hard: 2 questions, one correct   -> split acc 0.5
    records = (
        [_rec("object_rel_direction_easy", "A", "A")]
        + [_rec("object_rel_direction_medium", "A", "B")] * 3
        + [_rec("object_rel_direction_hard", "A", "A"), _rec("object_rel_direction_hard", "A", "B")]
    )
    agg = aggregate(records)
    # official: (1.0 + 0.0 + 0.5) / 3 = 0.5.  Question-weighted pooling would
    # give 2/6 = 0.333... -- the official code does NOT do that.
    assert _close(agg["object_rel_direction"], 0.5)
    assert not _close(agg["object_rel_direction"], 2.0 / 6.0, tol=1e-3)


def test_overall_is_macro_average_over_eight_tasks():
    records = [
        _rec("object_counting", "4", "4"),            # 1.0
        _rec("object_abs_distance", "2.0", "20.0"),   # rel err 9.0 -> 0.0
        _rec("object_size_estimation", "62", "62"),   # 1.0
        _rec("room_size_estimation", "26.4", "300"),  # rel err >10 -> 0.0
        _rec("object_rel_distance", "A", "A"),        # 1.0
        _rec("object_rel_direction_easy", "A", "A"),  # split 1.0
        _rec("object_rel_direction_medium", "A", "B"),# split 0.0
        _rec("object_rel_direction_hard", "A", "B"),  # split 0.0 -> merged 1/3
        _rec("route_planning", "C", "C"),             # 1.0
        _rec("obj_appearance_order", "A", "D"),       # 0.0
    ]
    agg = aggregate(records)
    assert len([t for t in CANONICAL_TASKS if t in agg]) == 8
    expected = (1.0 + 0.0 + 1.0 + 0.0 + 1.0 + 1.0 / 3.0 + 1.0 + 0.0) / 8.0  # = 13/24
    assert _close(agg["overall"], expected)
    assert _close(agg["overall"], 13.0 / 24.0)


def test_aggregate_honors_precomputed_scores():
    records = [
        {"question_type": "object_counting", "ground_truth": "4", "prediction": "junk", "score": 0.7},
        {"question_type": "route_planning", "ground_truth": "A", "prediction": "junk", "score": 1.0},
    ]
    agg = aggregate(records)
    assert _close(agg["object_counting"], 0.7)
    assert _close(agg["route_planning"], 1.0)
    assert _close(agg["overall"], (0.7 + 1.0) / 2.0)


def test_all_ten_question_types_covered_by_official_lists():
    assert set(MCA_QUESTION_TYPES) | set(NA_QUESTION_TYPES) == {
        "object_rel_direction_easy",
        "object_rel_direction_medium",
        "object_rel_direction_hard",
        "object_rel_distance",
        "route_planning",
        "obj_appearance_order",
        "object_abs_distance",
        "object_counting",
        "object_size_estimation",
        "room_size_estimation",
    }


# --------------------------- plain runner -------------------------------

def main():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
