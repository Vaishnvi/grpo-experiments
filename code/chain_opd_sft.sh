#!/bin/bash
# wait for OPD -> eval it (GPU 4); wait for traces -> SFT at OPD's teacher-token budget -> eval (GPU 6)
source ~/grpo_efficiency/env.sh; cd ~/grpo_efficiency
opd=$(cat run_opd.pid); tr=$(cat traces.pid)
while kill -0 $opd 2>/dev/null; do sleep 60; done
echo "$(date) OPD finished"
if [ -d runs/opd/final ]; then
  CUDA_VISIBLE_DEVICES=4 nohup python eval_heldout.py --tag opd --adapter runs/opd/final > eval_opd.log 2>&1 &
  evpid=$!
else echo "runs/opd/final missing -> OPD failed"; fi
while kill -0 $tr 2>/dev/null; do sleep 60; done
echo "$(date) traces finished: $(cat data/sft_traces_stats.json | tr -d '\n ')"
budget=$(python -c "import json;print(json.load(open('runs/opd/teacher_budget.json'))['teacher_tokens_scored'])" 2>/dev/null)
echo "SFT teacher-token budget = $budget"
if [ -n "$budget" ] && [ "$budget" != "None" ]; then
  CUDA_VISIBLE_DEVICES=6 python train_sft_traces.py --tag sft_traces --max_teacher_tokens $budget > runs_sft_traces.log 2>&1
else
  CUDA_VISIBLE_DEVICES=6 python train_sft_traces.py --tag sft_traces > runs_sft_traces.log 2>&1
fi
echo "$(date) SFT done: $(cat runs/sft_traces/teacher_budget.json | tr -d '\n ')"
[ -d runs/sft_traces/final ] && CUDA_VISIBLE_DEVICES=6 python eval_heldout.py --tag sft_traces --adapter runs/sft_traces/final > eval_sft_traces.log 2>&1
[ -n "$evpid" ] && wait $evpid
for t in opd sft_traces; do [ -f evals/$t.json ] && echo "$t: $(python -c "import json;print(json.load(open('evals/$t.json'))['summary'])")"; done
echo "$(date) chain done"
