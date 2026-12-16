#!/bin/bash
# v3a: v2 recipe + format aspect verifier (additive, weight 0.2). Run from ~/POPE_v3. Usage: bash run_v3a.sh <GPU>
set -e
GPU=${1:-1}
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU
mkdir -p evals audits
[ -e hard ] || ln -s ../POPE/hard hard
[ -f hard/prefix.json ] || { echo "hard/prefix.json missing: v2's find_prefix.py has not finished"; exit 1; }
echo "== format audit on v2 held-out completions (how strict is the check on correct answers?)"
python - <<'PY'
import json; from rewards import format_ok
try:
    rows = json.load(open("../POPE/evals/pope_guided_v2.json"))["rows"]
except FileNotFoundError:
    rows = json.load(open("../POPE/evals/pope_guided.json"))["rows"]; print("(v2 held-out not ready; using v1 guided)")
c = [r for r in rows if r["correct"]]
print(f"format_ok among correct: {sum(format_ok(r['completion']) for r in c)}/{len(c)}   overall: {sum(format_ok(r['completion']) for r in rows)}/{len(rows)}")
PY
echo "== training v3a_format (~2.5 h)"
python train_grpo.py --pope --run v3a_format --prefix_file hard/prefix.json --format_w 0.2 > train_v3a.log 2>&1
tail -n 2 train_v3a.log
echo "== hard-set solvability"
python find_hard.py --only hard/pass_counts.json --out hard/after_v3a.json --adapter runs/v3a_format/final 2>&1 | tail -n 3
echo "== held-out 300"
python eval_heldout.py --tag v3a_format --adapter runs/v3a_format/final 2>&1 | tail -n 10
python compare.py ../POPE/evals/pope_guided_v2.json evals/v3a_format.json || true
python compare.py ../POPE/evals/pope_guided.json    evals/v3a_format.json || true
echo "== done"
