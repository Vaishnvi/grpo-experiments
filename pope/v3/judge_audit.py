"""Audit the two aspect verifiers on saved held-out completions BEFORE using them as rewards.

Reads evals/<tag>.json (from eval_heldout.py), computes for every row:
  format_ok  (programmatic)      and   judge verdict (LLM judge, no gold)
and prints:
  * among CORRECT completions, how many the strict format check rejects (is the format spec too strict?)
  * the judge x correctness confusion table (does the judge track correctness? where does it disagree?)
  * a few examples from each off-diagonal cell, written to audits/<tag>_judge.json for you to read.
Usage:  python judge_audit.py --evals ../POPE/evals/pope_guided_v2.json --tag pope_guided_v2
"""
import argparse, json, os, random
from rewards import format_ok, JudgeReward, SolverAgreeReward, extract_final_number

p = argparse.ArgumentParser()
p.add_argument("--evals", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--judge_model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--n_examples", type=int, default=8)
p.add_argument("--no_judge", action="store_true")   # format audit only
p.add_argument("--mode", default="faithful", choices=["faithful", "solver"])
p.add_argument("--solver_labels", default="hard/solver_labels.json")
a = p.parse_args()
rows = json.load(open(a.evals))["rows"]
print(f"{len(rows)} completions from {a.evals}", flush=True)

# ---- format audit (no model needed)
for r in rows:
    r["format_ok"] = format_ok(r["completion"])
corr = [r for r in rows if r["correct"]]
wrong = [r for r in rows if not r["correct"]]
print(f"format_ok overall: {sum(r['format_ok'] for r in rows)}/{len(rows)}")
print(f"format_ok among CORRECT: {sum(r['format_ok'] for r in corr)}/{len(corr)}   "
      f"-> strict check rejects {len(corr) - sum(r['format_ok'] for r in corr)} correct completions")
print(f"format_ok among WRONG:   {sum(r['format_ok'] for r in wrong)}/{len(wrong)}")

# ---- judge audit
if a.no_judge:
    raise SystemExit(0)
if a.mode == "solver":
    ver = SolverAgreeReward(a.solver_labels)
    verdicts = ver([[{"role": "user", "content": r["q"]}] for r in rows], [r["completion"] for r in rows])
    missing = sum(ver.labels.get(r["q"]) is None for r in rows)
    print(f"solver verifier: {missing} of {len(rows)} questions have no solver label", flush=True)
else:
    judge = JudgeReward(a.judge_model)
    verdicts = judge.judge([r["q"] for r in rows], [r["completion"] for r in rows])
for r, v in zip(rows, verdicts):
    r["judge_yes"] = bool(v)
cells = {"correct & YES": [], "correct & NO": [], "wrong & YES": [], "wrong & NO": []}
for r in rows:
    key = ("correct" if r["correct"] else "wrong") + " & " + ("YES" if r["judge_yes"] else "NO")
    cells[key].append(r)
print("\njudge x correctness:")
for k, v in cells.items():
    print(f"  {k:14s}: {len(v)}")
agree = len(cells["correct & YES"]) + len(cells["wrong & NO"])
print(f"  agreement with correctness: {agree}/{len(rows)} = {agree / len(rows):.3f}")
print(f"  judge says YES to wrong answers: {len(cells['wrong & YES'])}/{len(wrong)}  (fooled)")
print(f"  judge says NO to correct answers: {len(cells['correct & NO'])}/{len(corr)}  (too strict / catches lucky answers)")

os.makedirs("audits", exist_ok=True)
random.seed(0)
sample = {k: random.sample(v, min(a.n_examples, len(v))) for k, v in cells.items()}
json.dump({"counts": {k: len(v) for k, v in cells.items()}, "examples": sample, "all": rows},
          open(f"audits/{a.tag}_{a.mode}.json", "w"), indent=1)
print(f"\nexamples of each cell -> audits/{a.tag}_{a.mode}.json  (read 'wrong & YES' and 'correct & NO' yourself)")
