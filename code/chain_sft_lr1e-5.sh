#!/bin/bash
source ~/grpo_efficiency/env.sh; cd ~/grpo_efficiency
CUDA_VISIBLE_DEVICES=6 python train_sft_traces.py --tag sft_traces_lr1e-5 --lr 1e-5 --max_teacher_tokens 929694 > runs_sft_traces_lr1e-5.log 2>&1
echo "$(date) SFT lr1e-5 done"
[ -d runs/sft_traces_lr1e-5/final ] && CUDA_VISIBLE_DEVICES=6 python eval_heldout.py --tag sft_traces_lr1e-5 --adapter runs/sft_traces_lr1e-5/final > eval_sft_traces_lr1e-5.log 2>&1
echo "$(date) eval done: $(python -c "import json;print(json.load(open('evals/sft_traces_lr1e-5.json'))['summary'])")"
