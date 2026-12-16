#!/bin/bash
# v3b: v2 recipe + format verifier + second-opinion verifier (agreement with a 7B solver's precomputed answer).
# Run from ~/POPE_v3 AFTER solver_labels.py and the solver audit. Usage: bash run_v3b.sh <GPU>
set -e
GPU=${1:-5}
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU
mkdir -p evals audits
[ -e hard ] || ln -s ../POPE/hard hard
[ -f hard/solver_labels.json ] || { echo "hard/solver_labels.json missing: run solver_labels.py first"; exit 1; }
echo "== training v3b_format_solver (~2.5 h; the solver verifier is a dict lookup, no extra model in the loop)"
python train_grpo.py --pope --run v3b_format_solver --prefix_file hard/prefix.json --format_w 0.2 --judge_w 0.2 --judge_mode solver > train_v3b.log 2>&1
tail -n 2 train_v3b.log
echo "== hard-set solvability"
python find_hard.py --only hard/pass_counts.json --out hard/after_v3b.json --adapter runs/v3b_format_solver/final 2>&1 | tail -n 3
echo "== held-out 300"
python eval_heldout.py --tag v3b_format_solver --adapter runs/v3b_format_solver/final 2>&1 | tail -n 10
python compare.py ../POPE/evals/pope_guided_v2.json evals/v3b_format_solver.json || true
python compare.py evals/v3a_format.json             evals/v3b_format_solver.json || true
echo "== done"
