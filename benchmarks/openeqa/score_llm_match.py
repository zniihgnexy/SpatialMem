#!/usr/bin/env python3
"""Score OpenEQA predictions with LLM-Match, plus bootstrap intervals.

LLM-Match, as defined by the benchmark: a judge rates each open-vocabulary
prediction against the human reference on a 1-5 scale, and the score is
normalised as s = (r - 1) / 4, reported on 0-100. The judge prompt below is
verbatim from prompts/mmbench.txt in the OpenEQA repository, so our scores are
computed the same way the published ones are; the judge model is recorded in
the output and must be identical across every row we compare.

Overall is the mean over questions (the benchmark's convention), not a macro
mean over categories -- those are reported separately.

Runs on the remote host. No GPU. Needs the API tunnel for the judge.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
from spatialmem import paths  # noqa: E402


import argparse
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from spatialmem.llm_client import LLMClient  # noqa: E402

JUDGE_PROMPT = """You are an AI assistant who will help me to evaluate the response given the question and the correct answer.
To mark a response, you should output a single integer between 1 and 5 (including 1, 5).
5 means that the response perfectly matches the answer.
1 means that the response is completely different from the answer.

Example 1:
Question: Is it overcast?
Answer: no
Response: yes
Your mark: 1

Example 2:
Question: Who is standing at the table?
Answer: woman
Response: Jessica
Your mark: 3

Example 3:
Question: Are there drapes to the right of the bed?
Answer: yes
Response: yes
Your mark: 5

Your Turn:
Question: {question}
Answer: {answer}
Response: {prediction}"""

CATEGORIES = [
    "object recognition", "attribute recognition", "object state recognition",
    "object localization", "spatial understanding", "functional reasoning",
    "world knowledge",
]
BOOTSTRAP_N = 1000
SEED = 42


def parse_mark(text: str) -> Optional[int]:
    """First integer 1-5 in the judge's reply, else None (counted, not hidden)."""
    for tok in re.findall(r"\d+", text or ""):
        v = int(tok)
        if 1 <= v <= 5:
            return v
    return None


def judge_one(rec: dict, client: LLMClient, model: str) -> Optional[int]:
    prompt = JUDGE_PROMPT.format(
        question=rec.get("question", ""),
        answer=rec.get("answer", ""),
        prediction=rec.get("prediction", "") or "(no answer)",
    )
    text = client.chat([{"role": "user", "content": prompt}],
                       model=model, max_tokens=8)
    return parse_mark(text)


def bootstrap_ci(scores: List[float], n: int = BOOTSTRAP_N) -> List[float]:
    if not scores:
        return [0.0, 0.0]
    rng = random.Random(SEED)
    k = len(scores)
    means = []
    for _ in range(n):
        means.append(sum(scores[rng.randrange(k)] for _ in range(k)) / k)
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[min(int(0.975 * n), n - 1)]
    return [round(100 * lo, 2), round(100 * hi, 2)]


def summarize(marked: List[dict]) -> dict:
    scored = [r for r in marked if r.get("mark") is not None]
    per_q = [(r["mark"] - 1) / 4.0 for r in scored]
    out = {
        "n_records": len(marked),
        "n_scored": len(scored),
        "n_unparsed": len(marked) - len(scored),
        "overall": round(100 * sum(per_q) / len(per_q), 2) if per_q else None,
        "overall_ci": bootstrap_ci(per_q),
        "by_category": {},
    }
    for cat in CATEGORIES:
        vals = [(r["mark"] - 1) / 4.0 for r in scored
                if r.get("category") == cat]
        if not vals:
            continue
        out["by_category"][cat] = {
            "n": len(vals),
            "score": round(100 * sum(vals) / len(vals), 2),
            "ci": bootstrap_ci(vals),
        }
    cats = [v["score"] for v in out["by_category"].values()]
    out["macro_over_categories"] = (round(sum(cats) / len(cats), 2)
                                    if cats else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("predictions", help="jsonl from answer_openeqa.py "
                                       "or run_baselines_openeqa.py")
    ap.add_argument("--judge", default="openai/gpt-4o",
                    help="judge model; MUST be identical across compared rows")
    ap.add_argument("--out", default="",
                    help="summary json (default: <predictions>.score.json)")
    ap.add_argument("--marks-out", default="",
                    help="per-question marks (default: <predictions>.marks.jsonl)")
    ap.add_argument("--restrict-to", default="",
                    help="jsonl/json of question_ids to score, for a matched set")
    args = ap.parse_args()

    out_path = args.out or args.predictions + ".score.json"
    marks_path = args.marks_out or args.predictions + ".marks.jsonl"

    recs = []
    with open(args.predictions) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    if args.restrict_to:
        with open(args.restrict_to) as f:
            blob = f.read().strip()
        ids = (set(json.loads(blob)) if blob.startswith("[")
               else {json.loads(l)["question_id"]
                     for l in blob.split("\n") if l.strip()})
        recs = [r for r in recs if r["question_id"] in ids]

    done: Dict[str, int] = {}
    if os.path.isfile(marks_path):
        with open(marks_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("mark") is not None:
                        done[r["question_id"]] = r["mark"]
        print(f"[score] resuming: {len(done)} already judged", flush=True)

    client = LLMClient(cache_dir=os.path.join(paths.CACHE, "openeqa"),
                       model=args.judge)
    marked = []
    with open(marks_path, "a") as mf:
        for i, rec in enumerate(recs, 1):
            qid = rec["question_id"]
            if qid in done:
                mark = done[qid]
            else:
                mark = judge_one(rec, client, args.judge)
                mf.write(json.dumps({
                    "question_id": qid, "category": rec.get("category"),
                    "mark": mark, "judge": args.judge,
                }) + "\n")
                if i % 50 == 0:
                    mf.flush()
                    print(f"[score] {i}/{len(recs)} judged", flush=True)
            marked.append({**rec, "mark": mark})

    summary = summarize(marked)
    summary["judge"] = args.judge
    summary["predictions"] = os.path.abspath(args.predictions)
    summary["variant"] = marked[0].get("variant") if marked else None
    summary["answer_model"] = marked[0].get("model") if marked else None
    summary["n_scenes"] = len({r.get("scene") for r in marked})
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: summary[k] for k in
                      ("n_records", "n_scored", "n_unparsed", "overall",
                       "overall_ci", "macro_over_categories", "n_scenes")},
                     indent=2))
    for cat, v in summary["by_category"].items():
        print(f"  {cat:<28} n={v['n']:<4} {v['score']:.2f} {v['ci']}")
    print(f"[score] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
