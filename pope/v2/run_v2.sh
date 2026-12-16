#!/bin/bash
# POPE v2: paper's prefix-selection rule + paper's system instruction. Run from ~/pope, env active.
# Usage: bash run_v2.sh <GPU index>
set -e
GPU=${1:-0}
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU
mkdir -p hard evals
echo "== 1/4 prefix selection (base model, ~10 min)"
python find_prefix.py --hard_file hard/pass_counts.json --out hard/prefix.json 2>&1 | tee prefix_v2.log | tail -n 6
echo "== 2/4 training pope_guided_v2 (~2.5 h)"
python train_grpo.py --pope --run pope_guided_v2 --prefix_file hard/prefix.json > train_v2.log 2>&1
tail -n 2 train_v2.log
echo "== 3/4 hard-set solvability (trained policy, 8 samples)"
python find_hard.py --only hard/pass_counts.json --out hard/after_guided_v2.json --adapter runs/pope_guided_v2/final 2>&1 | tail -n 3
echo "== 4/4 held-out 300, greedy"
python eval_heldout.py --tag pope_guided_v2 --adapter runs/pope_guided_v2/final 2>&1 | tail -n 8
echo "== paired vs v1 guided arm and vs unguided arm"
python compare.py evals/pope_guided.json   evals/pope_guided_v2.json || true
python compare.py evals/pope_unguided.json evals/pope_guided_v2.json || true
echo "== done"
