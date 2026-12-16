#!/bin/bash
# usage: chain_eval.sh <pidfile> <tag> <gpu>   -- wait for training pid, then run held-out eval on same GPU
source ~/grpo_efficiency/env.sh; cd ~/grpo_efficiency
pid=$(cat $1); tag=$2; gpu=$3
while kill -0 $pid 2>/dev/null; do sleep 60; done
echo "$(date) training pid $pid finished; starting eval $tag on GPU $gpu"
if [ -d runs/$tag/final ]; then
  CUDA_VISIBLE_DEVICES=$gpu python eval_heldout.py --tag $tag --adapter runs/$tag/final > eval_$tag.log 2>&1
  echo "$(date) eval $tag done: $(python -c "import json;print(json.load(open('evals/$tag.json'))['summary'])")"
else
  echo "$(date) runs/$tag/final missing -> training failed, no eval"
fi
