"""Vendored official VSI-Bench metrics (scoring + aggregation).

PRIMARY SOURCE (canonical -- this is the benchmark authors' code that produced
every number in the published VSI-Bench table, "Thinking in Space",
arXiv:2412.14171):

    repo:   https://github.com/vision-x-nyu/thinking-in-space
    file:   lmms_eval/tasks/vsibench/utils.py
    commit: 51e089c3ae69b9435e9489058610f5b3964c56a8
    licence: Apache-2.0

SECONDARY SOURCE (optional lenient number extraction only; NOT used for the
published numbers -- upstream lmms-eval later added a word/number-aware parser):

    repo:   https://github.com/EvolvingLMMs-Lab/lmms-eval
    file:   lmms_eval/tasks/vsibench/utils.py
    commit: 75571cfe0fa36ca5ec2e6aa2bb268f9d38295af3
    licence: Apache-2.0 for the task code (the lmms-eval pipeline is MIT)

Verified behaviors of the official implementation (each vendored verbatim below):

1.  MCQ tasks (object_rel_direction_{easy,medium,hard}, object_rel_distance,
    route_planning, obj_appearance_order):
    score = exact_match(fuzzy_matching(pred), ground_truth), case-insensitive.
    fuzzy_matching keeps ONLY the first whitespace token and strips a trailing
    period, so "A. 3.5 m" -> "A".  There is NO fallback that matches option
    *text* ("front-left" against option "A. front-left" scores 0).  Ground
    truths are single letters A-D.

2.  Numerical tasks (object_counting, object_abs_distance,
    object_size_estimation, room_size_estimation) -- object_counting included:
    score = Mean Relative Accuracy (MRA).
    MRA = mean over confidence thresholds theta of 1[ |pred-gt|/gt <= 1-theta ].
    The threshold grid comes from
        np.linspace(start=.5, end=.95, num=int((end-start)/interval + 2))
    where int((.95-.5)/.05 + 2) == 10 in IEEE-754 double precision
    (0.95-0.5 = 0.44999999999999996), i.e. EXACTLY the 10 thresholds
    {0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95}.
    NOTE: the comparison is `<=` (not strict `<`), so a relative error of
    exactly 0.5 still passes the theta=0.5 threshold (score 0.1).

3.  Number extraction (official): to_float(fuzzy_matching(pred)) -- i.e. parse
    the FIRST whitespace token as a float.  "62 cm" -> 62.0; "0.62 m" -> 0.62;
    but "about 62 centimeters" -> None -> worst-case score 0.0.
    UNITS: the official code performs NO unit conversion.  Each question states
    its unit explicitly (object size in centimeters, absolute distance in
    meters, room size in square meters) and the ground truth is stored in that
    unit; the model's first numeric token is compared raw against it.
    A model answering "0.62 m" to a centimeter question is scored as 0.62 cm.
    We mirror this exactly (mode="official").  mode="lenient" additionally
    applies upstream lmms-eval's extract_number (first digit-run or English
    number-word run anywhere in the string) -- provided for analysis only.

4.  Aggregation: the three object_rel_direction splits are merged by an
    UNWEIGHTED mean of the three split accuracies,
        (easy + medium + hard) / 3
    (split-averaged, NOT question-count weighted -- easy has 217 questions,
    medium 378, hard 373 in our copy, so this differs from pooling).
    The overall score is the unweighted macro average over the 8 canonical
    task scores (again not question-count weighted).

Only the code between the VENDORED BEGIN/END markers is copied from the
sources above; everything else is thin driver glue for our JSONL records.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

import numpy as np

# =========================================================================
# VENDORED BEGIN -- thinking-in-space lmms_eval/tasks/vsibench/utils.py
# commit 51e089c3ae69b9435e9489058610f5b3964c56a8 (verbatim except comments)
# =========================================================================

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]

WORST_CASE_FOR_METRICS = {
    "accuracy": 0.0,
    "MRA:.5:.95:.05": 0.0,
}


def fuzzy_matching(pred):
    return pred.split(" ")[0].rstrip(".").strip()


def exact_match(pred, target):
    return 1.0 if pred.lower() == target.lower() else 0.0


def abs_dist_norm(pred, target):
    return abs(pred - target) / target


def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()


def to_float(pred):
    try:
        pred = float(pred)
    except BaseException:
        pred = None
    return pred


# =========================================================================
# VENDORED END -- thinking-in-space
# =========================================================================

# =========================================================================
# VENDORED BEGIN -- lmms-eval lmms_eval/tasks/vsibench/utils.py
# commit 75571cfe0fa36ca5ec2e6aa2bb268f9d38295af3 (verbatim except comments)
# Lenient number extraction ONLY.  NOT part of the official published scoring.
# =========================================================================

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
}
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_number(text):
    """Pull the first numeric value out of a model response.

    Handles bare digits ("3", "3.0"), digits embedded in a sentence
    ("There are 3 boxes"), and English number words ("three", "Three boxes.",
    "twenty-one", "three hundred and twenty-one"). Returns None if nothing
    numeric is found.

    Ordering matters: whichever number token (digit or word) appears first
    in the string wins.
    """
    if text is None:
        return None
    s = str(text).strip().lower()
    if not s:
        return None

    digit_match = _NUM_RE.search(s)
    word_run_start = None
    word_run_tokens = []
    for m in re.finditer(r"[a-z]+", s):
        tok = m.group(0)
        if word_run_start is None:
            if tok in _NUMBER_WORDS:
                word_run_start = m.start()
                word_run_tokens.append(tok)
        else:
            if tok == "and":
                continue
            if tok in _NUMBER_WORDS:
                word_run_tokens.append(tok)
            else:
                break

    digit_first = digit_match is not None and (word_run_start is None or digit_match.start() < word_run_start)
    if digit_first:
        try:
            return float(digit_match.group(0))
        except ValueError:
            pass

    if word_run_start is None:
        return None

    total, current = 0, 0
    for tok in word_run_tokens:
        val = _NUMBER_WORDS[tok]
        if val == 100:
            current = max(current, 1) * 100
        elif val == 1000:
            total += max(current, 1) * 1000
            current = 0
        else:
            current += val
    return float(total + current)


# =========================================================================
# VENDORED END -- lmms-eval
# =========================================================================


# ------------------------- driver glue (ours) ---------------------------

MRA_KWARGS = dict(start=0.5, end=0.95, interval=0.05)

#: canonical task order used by the official tabulation
CANONICAL_TASKS = [
    "object_counting",
    "object_abs_distance",
    "object_size_estimation",
    "room_size_estimation",
    "object_rel_distance",
    "object_rel_direction",
    "route_planning",
    "obj_appearance_order",
]

_REL_DIR_SPLITS = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
]


def score_record(question_type: str, ground_truth: str, prediction: str,
                 mode: str = "official") -> float:
    """Score one benchmark record exactly like vsibench_process_results.

    mode="official": thinking-in-space behavior (first-token parsing).
    mode="lenient":  same MCQ scoring, but NA parsing falls back to upstream
                     lmms-eval extract_number (analysis only, off by default).
    """
    if prediction is None:
        prediction = ""
    prediction = str(prediction)

    if question_type in MCA_QUESTION_TYPES:
        return exact_match(fuzzy_matching(prediction), ground_truth)

    if question_type in NA_QUESTION_TYPES:
        if mode == "official":
            pred_val = to_float(fuzzy_matching(prediction))
        elif mode == "lenient":
            pred_val = extract_number(prediction)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        try:
            return float(mean_relative_accuracy(pred_val, to_float(ground_truth), **MRA_KWARGS))
        except TypeError:
            return WORST_CASE_FOR_METRICS["MRA:.5:.95:.05"]

    raise ValueError(f"Unknown question type: {question_type}")


def aggregate(records: Iterable[dict], mode: str = "official") -> Dict[str, float]:
    """Aggregate scored records exactly like vsibench_aggregate_results.

    `records` are dicts with keys question_type, ground_truth, prediction
    (a precomputed "score" key is honored if present, else we score here).

    Returns {task: score_in_[0,1]} for each canonical task present, plus
    "overall" = unweighted mean over the (present) canonical task scores.
    object_rel_direction = unweighted mean of its (present) easy/medium/hard
    split accuracies, mirroring the official (easy+medium+hard)/3.  On the
    full benchmark all splits/tasks are present, matching the official code
    path exactly; partial-run handling (missing tasks skipped) is ours.
    """
    per_type_scores: Dict[str, List[float]] = {}
    for rec in records:
        qt = rec["question_type"]
        score = rec.get("score")
        if score is None:
            score = score_record(qt, rec["ground_truth"], rec.get("prediction", ""), mode=mode)
        per_type_scores.setdefault(qt, []).append(float(score))

    per_type_mean = {qt: sum(v) / len(v) for qt, v in per_type_scores.items()}

    output: Dict[str, float] = {}
    for task in CANONICAL_TASKS:
        if task == "object_rel_direction":
            splits = [per_type_mean[s] for s in _REL_DIR_SPLITS if s in per_type_mean]
            if splits:
                # official: (easy + medium + hard) / 3  -- split-averaged
                output[task] = sum(splits) / len(splits)
        elif task in per_type_mean:
            output[task] = per_type_mean[task]

    if output:
        output["overall"] = sum(output.values()) / len(output)
    return output


def tabulate(agg: Dict[str, float]) -> str:
    """Render an aggregate dict as the official x100 table row."""
    keys = ["overall"] + CANONICAL_TASKS
    lines = [f"{k:28s} {agg[k] * 100.:7.3f}" for k in keys if k in agg]
    return "\n".join(lines)


def score_jsonl(path: str, mode: str = "official") -> Dict[str, float]:
    """Score a results JSONL with fields question_type/ground_truth/prediction."""
    import json

    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return aggregate(records, mode=mode)


if __name__ == "__main__":
    import argparse
    import json as _json

    ap = argparse.ArgumentParser(description="Score a VSI-Bench predictions JSONL")
    ap.add_argument("jsonl")
    ap.add_argument("--mode", choices=["official", "lenient"], default="official")
    args = ap.parse_args()
    agg = score_jsonl(args.jsonl, mode=args.mode)
    print(_json.dumps({k: round(v * 100.0, 3) for k, v in agg.items()}, indent=2))
    print()
    print(tabulate(agg))
