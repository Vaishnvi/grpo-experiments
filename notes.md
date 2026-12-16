# GRPO efficiency experiment — run notes (<gpu-host>)

## 2026-11-22 — Step 0: copy + inspect

Commands:
    scp grpo_efficiency.zip <gpu-host>:~/
    ssh <gpu-host> "unzip -o ~/grpo_efficiency.zip -d ~"

Findings:
- <gpu-host> = single shared box, NOT a working Slurm cluster. sbatch/srun/sinfo exist but
  `scontrol ping` -> "Slurmctld(primary) at <gpu-host> is DOWN"; sinfo cannot contact controller.
  => GPU jobs will be launched directly (nohup), not via srun/sbatch.
- GPUs: 8x NVIDIA PCI device 20b2 (= A100-SXM4-80GB), driver 535.154.05 (CUDA 12.2 driver).
- 96 CPUs, 1007 GB RAM, load average ~246 (heavily shared).
- Internet: curl https://huggingface.co -> HTTP/2 200 (HF downloads should work).
- conda: /usr/local/anaconda3 (system, initialised in ~/.bashrc, hence "(base)" at login);
  also ~/miniconda3. Non-interactive ssh does not source .bashrc -> must `source ~/.bashrc`
  or call /usr/local/anaconda3/bin/conda explicitly.
- Disk: $HOME is on / (15T, 100% used, 85G free). ~ uses 43G.
  a data drive 14T 98% (402G free) has $SCRATCH (120G used; existing hf_cache dir there).
  a second data drive 7T 96% (312G free) has $SCRATCH (empty).
  Plan: HF_HOME -> $SCRATCH/hf_cache (root disk too full to trust).

## BLOCKER found in step 0: GPU driver wedged
- `nvidia-smi` hangs in uninterruptible D state for every user; oldest stuck nvidia-smi
  processes are from ~01:19 today (several users).
- Reading /proc/driver/nvidia/gpus/*/information also hangs.
- `timeout 60 python -c "torch.cuda.is_available()"` (system anaconda torch 2.4.1+cu121)
  does not return even after the timeout -> CUDA context creation blocks in the kernel.
- 91 processes in D state on the box. Already-running training jobs of other users still hold
  their contexts; NEW CUDA processes cannot start.
- No fix possible from a user account; needs admin (driver reset / reboot). Nothing deleted,
  nothing changed on the machine.

Deviations from scripts so far: none (no code run yet).

## 2026-11-23 — back to <gpu-host>
- Delta batch queue did not move (jobs 24383367/24383368 still PENDING at 10:55 CST, ~1006 ahead, est. start
  2026-12-02). Checked <gpu-host>: rebooted ~2026-11-22 15:15, nvidia-smi responds, driver 535.154.05, no D-state procs.
- All 8 A100-80GB are shared with other users at 90-100% util; several have 45-60 GB free. Will run here anyway.
- Delta base eval + smoke results (evals/base.json, notes) remain on Delta; copies to be pulled later.

## Step 1 on <gpu-host> — environment
- Driver 535.154.05 supports CUDA <= 12.x. Default pip torch wheel is CUDA 13.2 -> would NOT work here.
  Fix: install torch from https://download.pytorch.org/whl/cu128 (CUDA 12.x minor-version compatible with 535).
- Root disk / at 100% (70G free), so env placed at $SCRATCH/envs/grpo and HF_HOME=$SCRATCH/hf_cache.
    source /usr/local/anaconda3/etc/profile.d/conda.sh
    conda create -p $SCRATCH/envs/grpo -y python=3.11 && conda activate $SCRATCH/envs/grpo
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    pip install transformers trl peft datasets accelerate matplotlib
Result: torch 2.11.0+cu128, trl 1.18.2, transformers 5.24.0, peft 0.22.0, datasets 5.2.0. CUDA available on A100-80GB.

## Step 2 on <gpu-host> — smoke test (GPU 5, shared with 1 other process, ~48G free)
    CUDA_VISIBLE_DEVICES=5 python train_grpo.py --run correctness_only --max_steps 3 --n_train 64 --num_generations 4 --batch 4 --max_completion 128
Result: exit ok, 3/3 steps, 14.1 s/step (vs 9.4 on a dedicated Delta A100-40GB -> shared-GPU slowdown ~1.5x), 0.7 min total.
Metrics identical to Delta run (same seed): correctness_reward/mean=0.125, mean_length=128, clipped_ratio=1.0,
frac_reward_zero_std=0.5, clip_ratio/region_mean=0.0. Same diagnosis: all completions truncated at the 128-token smoke budget.
Smoke output kept in runs/smoke_correctness_only/.

## Steps 3+4 on <gpu-host> — launched (2026-11-23 ~15:35)
    CUDA_VISIBLE_DEVICES=5 nohup python train_grpo.py --run correctness_only > runs_correctness_only.log 2>&1 &
    CUDA_VISIBLE_DEVICES=3 nohup python eval_heldout.py --tag base > eval_base.log 2>&1 &

## Step 3 on <gpu-host> — base eval (GPU 3, 2026-11-23 15:19-15:24)
Result: {"accuracy": 0.6667, "mean_tokens": 278.5, "trunc_rate": 0.10} — identical to the Delta A100-40GB run. -> evals/base.json

## Step 4 — run 1 (correctness_only), GPU 5 shared, started 2026-11-23 15:19 EST, pid 2462511
First 10 steps: 5m10s -> ~31 s/step (38 s/step for step 1 incl. warmup). ETA for 300 steps ~2h35m. Under the 5h budget, so max_steps kept at 300.
GPU memory of our process: 9.25 GB (nvidia-smi compute-apps). Warning in log: kernel 5.4.0 < recommended 5.5.0 (accelerate; benign).

## Step 5 — run 2 (with_penalty --lam 0.5 --trunc_penalty 0.5), GPU 3 shared, launched 2026-11-23 ~15:27 EST
Launched immediately on a second GPU (per plan) rather than waiting for run 1.
    CUDA_VISIBLE_DEVICES=3 nohup python train_grpo.py --run with_penalty --lam 0.5 --trunc_penalty 0.5 > runs_with_penalty.log 2>&1 &
At 15:30 EST: run1 step 21/300, now ~25 s/step (ETA ~2h total); run2 step 6/300, ~38 s/step (GPU 3 is more loaded; ETA ~3h).
GPU memory: run1 9.25 GB, run2 9.09 GB (nvidia-smi compute-apps). Both GPUs otherwise at 100% util from other users.
First logged metrics (logging_steps=5, G=8, 2 prompts/step):
  run1 step 5 : correctness 0.7125, mean_length 253.3, clipped_ratio 0.125, frac_reward_zero_std 0.30, clip_ratio 0
  run1 step 10: correctness 0.7375, mean_length 258.9 ; step 15: 0.775 / 247.1 ; step 20: 0.65 / 279.7
  run2 step 5 : correctness 0.7125, length_penalty -0.379 (std 0.226), total reward 0.333, mean_length 253.3,
                clipped_ratio 0.125, frac_reward_zero_std 0 (penalty breaks ties in all-correct groups), clip_ratio 0
  Step-5 numbers match across runs because both use seed 0 and the same first rollouts; they diverge after step 5.

## Training finished (2026-11-23)
- run1 correctness_only: 300/300 steps, done in 169.5 min (train_runtime 10170 s -> 33.9 s/step avg; GPU 5 shared, 100% util from others).
- run2 with_penalty:     300/300 steps, done in 102.1 min (train_runtime 6128 s -> 20.4 s/step avg). Faster mainly because
  the penalty shrank completions (mean_length 253 -> 60 tokens), so generation got cheaper over training.
- GPU memory of our processes (nvidia-smi compute-apps samples, not a tracked peak): run1 9.25 GB, run2 9.09 GB.
- Training curves (mean of steps 5-50 vs 255-300), from runs/*/log_history.json:
    correctness_only: correctness 0.688 -> 0.766 (max 0.938); mean_length 273 -> 253; clipped_ratio 0.134 -> 0.074;
                      frac_reward_zero_std 0.33 -> 0.46; clip_ratio/region_mean 0 throughout (on-policy OK); no kl (beta=0).
    with_penalty:     correctness 0.649 -> 0.568; length_penalty -0.304 -> -0.076; total reward 0.344 -> 0.492;
                      mean_length 217 -> 60 (!); clipped_ratio 0.066 -> 0.000; frac_reward_zero_std 0 throughout.

## Step 6 — held-out evals (n=300 GSM8K test, greedy, max_new=400) and plot
    CUDA_VISIBLE_DEVICES=5 python eval_heldout.py --tag correctness_only --adapter runs/correctness_only/final
    CUDA_VISIBLE_DEVICES=3 python eval_heldout.py --tag with_penalty    --adapter runs/with_penalty/final
    python plot.py  -> curves.png
| run              | accuracy | mean_tokens | trunc_rate |
| base             | 0.6667   | 278.5       | 0.1000     |
| correctness_only | 0.7067   | 259.2       | 0.0733     |
| with_penalty     | 0.5267   | 61.3        | 0.0033     |
Interpretation: correctness-only RL did NOT show length creep here (length and truncation fell slightly, accuracy +4 pts).
The lam=0.5/trunc=0.5 penalty collapsed length ~4.5x but cost 14 accuracy points vs base — penalty too strong for this
budget/model; the "with_penalty >= correctness_only at fewer tokens" claim is not supported at these settings.
Results copied off the cluster: curves.png, base.json, correctness_only.json, with_penalty.json.

## Deviations from the scripts as written
- None to the experimental design (rewards, beta, loss_type, scale_rewards, num_iterations, lr, model, max_steps all as given).
- Infrastructure only: torch installed from the cu128 wheel index (driver 535 cannot run the default cu132 wheel);
  env on a data drive and HF_HOME on a data drive because / is full; runs pinned to GPUs via CUDA_VISIBLE_DEVICES on a shared box;
  run 2 started in parallel on a second GPU instead of after run 1. Smoke-test output moved to runs/smoke_correctness_only/.
- Delta jobs 24383367/24383368 still pending in gpuA100x4 at last check; to be cancelled (needs a live Delta login).

## 2026-11-24 — round 2 launched (2026-11-24 14:17 EST). Three GRPO ablations + on-policy distillation vs SFT-on-traces
All on <gpu-host>, all via CUDA_VISIBLE_DEVICES pinning; GPUs 4 and 6 were free, GPU 0 shared with one other 13 GB process.
Code edits (originals kept as train_grpo.py.v1 / plot.py.v1):
- train_grpo.py: added `--tag` (output dir runs/<run>_<tag>) and `--scale_rewards {group,batch,none}` (default group,
  passed straight to GRPOConfig.scale_rewards; TRL 1.18 accepts the string "none" = subtract group mean, no std division).
  No other change; defaults reproduce the earlier runs exactly.
- plot.py: dropped the KL and PPO-clip panels (empty by construction: beta=0 -> no reference model, num_iterations=1 ->
  ratio == 1). Docstring says so.
- New scripts (written on the cluster): train_opd.py, make_sft_traces.py,
  train_sft_traces.py. Design choices made by me, flagged for review:
  * train_opd.py: TRL 1.18 `DistillationTrainer` (stable API), on-policy: student samples 1 completion/prompt (temp 1.0,
    max 400 tok), loss = generalized JSD with beta=1.0 = reverse KL(student||teacher) per token over the full vocab,
    no verifier. Student Qwen2.5-1.5B-Instruct + fresh LoRA r16 (same modules as GRPO), lr 1e-5 constant_with_warmup(10),
    batch 8 x accum 2 = 16 completions/step, 200 steps, bf16, activation checkpointing. Same 2000 prompts/seed as GRPO.
    Teacher Qwen/Qwen2.5-7B-Instruct bf16, frozen. Vocab fix: 7B lm_head has 152064 rows vs 151936 for 1.5B (same
    tokenizer, md5-identical tokenizer.json, 151665 real tokens; extra rows are untrained padding). Sliced the teacher head
    to 151936 rows and set config.vocab_size so TRL's shared-vocab check passes. Writes runs/opd/teacher_budget.json
    (teacher tokens scored = steps*16*mean completion length) for budget matching.
  * make_sft_traces.py: teacher samples 2 solutions per prompt on the same 2000 prompts (temp 0.7, top_p 0.95, 400 tok,
    bs 32); every sample (correct or not) is written to data/sft_traces.jsonl with its token count; verifier = same
    extract_final_number as the reward. Smoke: teacher accuracy 57/64 on the first 32 prompts.
  * train_sft_traces.py: TRL SFTTrainer, prompt-completion conversational format, completion_only_loss=True (loss on the
    assistant turn only), LoRA r16 same modules, lr 1e-4 cosine warmup 10, 2 epochs, batch 8 x accum 2, max_length 1024.
    `--max_teacher_tokens` consumes traces in generation order counting ALL generated tokens (kept or not) so the budget is
    the teacher cost actually paid; only correct, non-truncated traces are kept for training.
Smoke tests (all passed, outputs in smoke/): make_sft_traces 8 prompts; train_opd 2 steps (4x64 tok) 7.5 s/step;
  train_sft_traces 1 step. One error: SFTConfig rejected warmup_ratio (removed in transformers 5) -> warmup_steps=10.
Launch commands:
    CUDA_VISIBLE_DEVICES=4 nohup python train_grpo.py --run with_penalty --lam 0.1  --trunc_penalty 0.5 --tag lam0.1  > runs_with_penalty_lam0.1.log 2>&1 &
    CUDA_VISIBLE_DEVICES=6 nohup python train_grpo.py --run with_penalty --lam 0.25 --trunc_penalty 0.5 --tag lam0.25 > runs_with_penalty_lam0.25.log 2>&1 &
    CUDA_VISIBLE_DEVICES=0 nohup python train_grpo.py --run with_penalty --lam 0.5  --trunc_penalty 0.5 --scale_rewards none --tag nostd > runs_with_penalty_nostd.log 2>&1 &
    CUDA_VISIBLE_DEVICES=6 nohup python make_sft_traces.py --samples 2 > traces.log 2>&1 &
    CUDA_VISIBLE_DEVICES=4 nohup python train_opd.py --tag opd > runs_opd.log 2>&1 &
    ./chain_eval.sh <pidfile> <tag> <gpu>   x3  -> runs eval_heldout.py --adapter runs/<tag>/final when training exits (logs chain_*.log)
    ./chain_opd_sft.sh  -> after OPD: eval opd (GPU 4); after traces: train_sft_traces --max_teacher_tokens <OPD budget>, eval (GPU 6)
Purpose: lam0.1 / lam0.25 = accuracy-vs-tokens frontier with lam0 (=correctness_only) and lam0.5 (=with_penalty);
  nostd = mechanism test: if the lam=0.5 length collapse softens without std-normalised advantages, the
  "zero-variance-correctness groups amplify the length penalty" explanation is supported.
  opd vs sft_traces = on-policy distillation vs SFT on teacher traces at matched teacher tokens (RL-then-distil recipe).
Speed with GPU sharing (3 jobs/GPU incl. other users): lam0.1 ~28 s/step, lam0.25 ~31 s/step, nostd ~33 s/step (ETA ~2.3-2.6 h
  each + ~1-2.5 h eval); OPD ~37 s/step (ETA ~2.1 h); teacher traces ~30 min. Memory: GRPO runs ~9 GB each, OPD ~25 GB, traces ~20 GB.

## Round 2 finished (2026-11-24 evening; all chains done 18:06 EST, no errors)
Wall-clock (shared GPUs): lam0.1 train 2h57m (incl. slowdown from sharing GPU 4 with OPD), eval 15 min; lam0.25 train 1h28m,
  eval ~15 min; nostd train 1h54m, eval ~15 min; OPD 200 steps 209.6 min (62.9 s/step avg, 97 s/step while sharing);
  teacher traces 29.2 min; SFT 320 steps 5.6 min; OPD/SFT evals ~16 min each. Evals were fast this time (GPUs less loaded).
Teacher-token matching: OPD scored 3200 completions x 290.5 mean tokens = 929,694 teacher tokens. SFT consumed traces in
  generation order up to 929,655 generated teacher tokens -> 2,582 correct non-truncated traces (teacher accuracy 86.2%),
  2 epochs = 320 steps. Budgets match to 0.004%.
Held-out results (n=300 GSM8K test, greedy, max_new=400):
| run                              | accuracy | mean_tokens | trunc_rate | '####' used |
| base                             | 0.6667   | 278.5       | 0.1000     |  25/300 |
| correctness_only (lam=0)         | 0.7067   | 259.2       | 0.0733     |   2/300 |
| with_penalty_lam0.1              | 0.6067   |  86.6       | 0.0067     | 276/300 |
| with_penalty_lam0.25             | 0.5367   |  74.2       | 0.0000     |  94/300 |
| with_penalty (lam=0.5)           | 0.5267   |  61.3       | 0.0033     | 295/300 |
| with_penalty_nostd (lam=0.5)     | 0.6333   | 110.6       | 0.0033     | 138/300 |
| opd (7B teacher, reverse KL)     | 0.7100   | 289.3       | 0.1400     |   0/300 |
| sft_traces (7B traces, matched)  | 0.7100   | 288.4       | 0.1267     |   1/300 |
Training curves (mean of logged steps <=50 -> >=255):
  correctness_only     corr 0.688->0.766  len 273->253  trunc 0.134->0.074  zero-std groups 0.33->0.46
  with_penalty_lam0.1  corr 0.660->0.715  len 232-> 86  trunc 0.074->0.000  zero-std 0
  with_penalty_lam0.25 corr 0.650->0.523  len 229-> 65  trunc 0.080->0.000  zero-std 0
  with_penalty (0.5)   corr 0.649->0.568  len 217-> 60  trunc 0.066->0.000  zero-std 0
  with_penalty_nostd   corr 0.684->0.799  len 251->120  trunc 0.082->0.003  zero-std 0
  OPD: reverse-KL loss 0.18 (step 5) -> 0.087 (step 50) -> 0.068 (step 200); student entropy 0.35 -> 0.11; completion
       length ~274 -> ~296 (teacher-like length, no shortening); clipped_ratio 0.06-0.19 throughout.
  SFT: loss 0.143 -> 0.107, token accuracy 0.945 -> 0.957.
Readings:
- Frontier (lam sweep, group-std GRPO): every lam>0 collapses length to 60-90 tokens; accuracy falls monotonically
  0.707 (lam 0) -> 0.607 (0.1) -> 0.537 (0.25) -> 0.527 (0.5). No knee: on GSM8K the tokens are the computation.
- Mechanism test: lam=0.5 without std-normalised advantages recovers 10.6 accuracy points (0.527 -> 0.633) at 111 tokens,
  and train correctness RISES (0.68->0.80) instead of falling. Supports the explanation that dividing by the group std
  turns the (small) length-penalty differences in all-correct groups into full-size advantages. The penalty still costs
  ~3 points vs base even without scaling.
- OPD vs SFT-on-traces at matched teacher tokens: identical held-out accuracy (0.710 vs 0.710; 95% CI ~ +-5 pts), identical
  length (~289); both +4 pts over base, same as correctness-only GRPO. Neither beat RL; OPD's advantage from the
  published OPD-over-SFT result did not show up at this scale/budget (one seed, 200 steps, 1.5B student, GSM8K may be in pretraining).
  Both distilled models dropped the '####' format (0-1/300), i.e. they imitate the teacher's \boxed{} style; truncation
  rose to 0.13-0.14 (teacher-length answers against the 400-token cap).
Plots: curves.png (5 GRPO runs, 4 panels), frontier.png (accuracy vs tokens, all 8 evals). plot_frontier.py added.
Not run: optional OPD-from-GRPO-adapter arm (train_opd.py --init_adapter runs/correctness_only/final).

## 2026-11-25 02:11-02:28 EST — SFT-on-traces rerun at the original scripts' learning rate
Compared against the original planned scripts (train_opd.py / make_sft_traces.py / train_sft_traces.py as first drafted). Their OPD
design matches what I ran (reverse KL beta=1, 16 completions/step, 200 steps, lr 1e-5, LoRA r16, temp 1.0). Differences:
their train_opd.py passes the teacher by name (would hit the 152064-vs-151936 vocab check) and uses torch_dtype (renamed
dtype in transformers 5); their make_sft_traces.py has no explicit top_p (mine 0.95) and no token-budget cut; their
train_sft_traces.py uses lr 1e-5, batch 4x4 (mine lr 1e-4, batch 8x2, same effective 16). Reran SFT at lr 1e-5 to cover both:
    CUDA_VISIBLE_DEVICES=6 python train_sft_traces.py --tag sft_traces_lr1e-5 --lr 1e-5 --max_teacher_tokens 929694
    CUDA_VISIBLE_DEVICES=6 python eval_heldout.py --tag sft_traces_lr1e-5 --adapter runs/sft_traces_lr1e-5/final
Train loss 0.143 -> 0.131 (vs 0.107 at lr 1e-4): under-trained, as expected for 320 LoRA steps at 1e-5.
| sft_traces_lr1e-5 (matched budget) | 0.6867 | 291.0 | 0.1600 | 1/300 |
vs sft_traces lr 1e-4: 0.7100 / 288.4 / 0.1267; OPD: 0.7100 / 289.3 / 0.1400; base 0.6667.
Reading: at the originally planned lr the SFT baseline lands 2 pts above base and 2.3 pts below OPD — inside the +-5 pt band, so the
OPD-vs-SFT comparison is "tie" at lr 1e-4 and "OPD slightly ahead" at lr 1e-5. The fair baseline is the better-tuned one (1e-4).
frontier.png regenerated with the extra point.
