# GRPO efficiency-penalty reproduction (GSM8K, Qwen2.5-1.5B-Instruct, LoRA)

Question: does correctness-only RL let completion length / truncation creep up and hurt accuracy,
and does adding a token + truncation penalty fix it? (the "efficiency pressure matters" claim.)

## 0. Box
One A100/H100 (40-80 GB). `pip install -r requirements.txt`. `huggingface-cli login` not needed (public model/data).

## 1. Smoke test (5 min)
python train_grpo.py --run correctness_only --max_steps 3 --n_train 64 --num_generations 4 --batch 4 --max_completion 128
Expect: a few logged lines with rewards/correctness_reward/mean, completions/mean_length, loss.

## 2. Baseline eval (10 min)
python eval_heldout.py --tag base

## 3. The two runs (2-4 h each; add --use_vllm if vllm installs cleanly, ~2x faster)
python train_grpo.py --run correctness_only
python train_grpo.py --run with_penalty --lam 0.5 --trunc_penalty 0.5

## 4. Held-out evals
python eval_heldout.py --tag correctness_only --adapter runs/correctness_only/final
python eval_heldout.py --tag with_penalty    --adapter runs/with_penalty/final

## 5. Plots
python plot.py

## What to look at
- train correctness reward: both should rise.
- mean completion tokens + truncation rate: correctness_only tends to drift up; with_penalty should stay flat/fall.
- held-out accuracy (evals/*.json): the claim being tested is that with_penalty is >= correctness_only at fewer tokens.
- clip fraction / KL: sanity. With num_iterations=1 the ratio is ~1 so clip fraction should be ~0; if not, something is off-policy.

## Knobs to mention if asked
G (num_generations) 8; LoRA r16 all-linear; lr 1e-5 constant; beta 0 (no KL, R1-style) -> try 0.01 if drift;
loss_type dapo (no per-sequence length normalisation -> avoids Dr.GRPO's length bias); scale_rewards group.
Zero-variance groups (all 8 correct or all 8 wrong) give zero advantage: watch the fraction of such groups; if high, raise G or filter prompts by base-model difficulty.
