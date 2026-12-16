# Efficiency pressure in GRPO, and on-policy distillation vs SFT: small-scale tests of two published post-training findings

## Repository layout

| Path | What it is |
|---|---|
| `code/train_grpo.py` | GRPO training (TRL 1.18 `GRPOTrainer`), `--run {correctness_only,with_penalty}`, `--lam`, `--scale_rewards {group,batch,none}` |
| `code/rewards.py` | the verifier (`correctness_reward`) and the token/truncation penalty (`make_length_penalty`) |
| `code/data.py` | GSM8K prompts with the `#### <number>` answer convention |
| `code/eval_heldout.py` | greedy evaluation on 300 held-out problems → `results/<tag>.json` (summary + every per-problem row) |
| `code/train_opd.py` | on-policy distillation, TRL `DistillationTrainer`, reverse KL (β = 1.0), 7B teacher → 1.5B student |
| `code/make_sft_traces.py`, `code/train_sft_traces.py` | teacher-trace sampling with verifier filtering, and SFT on the kept traces under a matched teacher-token budget |
| `code/plot.py`, `code/plot_frontier.py` | training curves and the accuracy-vs-tokens frontier |
| `code/RUN.md`, `code/chain_*.sh`, `code/env*.sh` | how the runs were launched (shared A100 cluster; `$SCRATCH` is a data drive) |
| `results/*.json` | the nine evaluations, one file per run, with all 300 per-problem completions |
| `runs/<run>/args.json`, `log_history.json` | exact arguments and TRL metrics behind every curve |
| `plots/` | `curves.png`, `frontier.png` |
| `notes.md` | the complete lab notebook as the runs happened: environment failures, smoke tests, timings, deviations from the scripts |
| `pope/` | small-scale POPE reproduction (hard problems + guided prefixes), v1/v2/v3, results and audits. See `pope/README.md` |
| `code/toy_grpo.py` | a 9x9-table GRPO that prints every number (probabilities, rewards, advantages, gradients) for one step; run with `python code/toy_grpo.py` |

## Reproduce

```bash
pip install -r code/requirements.txt          # torch for your CUDA, transformers, trl, peft, datasets
cd code
python train_grpo.py --run correctness_only --tag correctness_only
python train_grpo.py --run with_penalty --lam 0.5 --tag with_penalty
python train_grpo.py --run with_penalty --lam 0.5 --scale_rewards none --tag with_penalty_nostd
python eval_heldout.py --adapter runs/with_penalty_nostd/final --tag with_penalty_nostd
python plot_frontier.py
```
Each GRPO run is 300 steps (~2–3 h on a shared A100-80GB); OPD is 200 steps (~3.5 h). See `code/RUN.md` for the full sequence and `notes.md` for what broke.


*Vaishnavi Khindkar · Nov 2026 · shared A100s on a CMU cluster, ~20 GPU-hours · all runs complete*

## Questions

1. A recent report on RL post-training of web-research agents found that RL with a correctness-only reward let completions grow and truncate, lowering accuracy (0.453 → 0.350), while a reward that also charges for tokens and truncation kept accuracy and cut cost. Does that hold on a plain verifiable task — grade-school maths — with a 1.5B model, and what happens as the penalty weight changes?
2. The same report found that, for its smallest model, SFT on a trained teacher's trajectories did not transfer the teacher's gains, but on-policy distillation did (0.564 → 0.593). Does OPD beat SFT-on-traces on the same task at a matched teacher-token budget?

## Setup (identical across runs; only the reward or the training signal differs)

| | |
|---|---|
| Student / policy | Qwen2.5-1.5B-Instruct + LoRA r16 (q k v o gate up down), base frozen |
| Task | GSM8K; 2,000 train prompts; 300 held-out test problems |
| Verifier | extract the final number (`#### n` or last number) and compare to the key → 1/0 |
| GRPO (TRL 1.18) | G = 8 samples/prompt, T = 1.0, ≤ 400 tokens; A_i = (r_i − mean_G)/std_G unless stated; clip ε = 0.2; one update per rollout batch (ρ ≡ 1); β = 0; token-level loss aggregation; 300 steps, 16 prompts × 8 per step, lr 1e-5 |
| OPD (TRL `DistillationTrainer`) | student samples 1 completion per prompt (T = 1.0, ≤ 400 tokens); teacher Qwen2.5-7B-Instruct scores the same tokens; per-token loss = reverse KL(student‖teacher) over the full vocab (β = 1.0); 200 steps × 16 completions; lr 1e-5; no verifier |
| SFT on traces | teacher samples 2 solutions × 2,000 prompts (T = 0.7, top-p 0.95); verifier keeps correct, non-truncated traces (86.2% correct); traces consumed in generation order until the teacher-token cost equals OPD's; SFT with loss on the assistant turn only, 2 epochs = 320 steps, lr 1e-4 (and a rerun at 1e-5) |
| Teacher budget | OPD scored 929,694 teacher tokens; SFT consumed 929,655 generated teacher tokens → 2,582 kept traces. Match to 0.004% |
| Eval | greedy decoding, 300 problems: accuracy, mean completion tokens, truncation rate |

Rewards for GRPO: **correctness only** r = 1[correct]; **with penalty** r = 1[correct] − λ·(tokens/400) − 0.5·1[truncated].

## Results

| run | accuracy | mean tokens | truncated | uses `####` |
|---|---|---|---|---|
| base, no training | 0.667 | 278 | 10.0% | 25/300 |
| GRPO, correctness only | **0.707** | 259 | 7.3% | 2/300 |
| GRPO, λ = 0.1, std-scaled A | 0.607 | 87 | 0.7% | 276/300 |
| GRPO, λ = 0.25, std-scaled A | 0.537 | 74 | 0.0% | 94/300 |
| GRPO, λ = 0.5, std-scaled A | 0.527 | **61** | 0.3% | 295/300 |
| GRPO, λ = 0.5, **mean-only A** | 0.633 | 111 | 0.3% | 138/300 |
| OPD from 7B | **0.710** | 289 | 14.0% | 0/300 |
| SFT on 7B traces, lr 1e-4 | **0.710** | 288 | 12.7% | 1/300 |
| SFT on 7B traces, lr 1e-5 | 0.687 | 291 | 16.0% | — |

Paired on the same 300 problems, against base: correctness-only fixes 36 / breaks 24; λ = 0.1 fixes 34 / breaks 52; λ = 0.5 mean-only fixes 31 / breaks 41; OPD fixes 33 / breaks 20; SFT-on-traces fixes 39 / breaks 26. OPD vs SFT: both right on 187, OPD-only 26, SFT-only 26.

Noise: 300 problems gives roughly ±5 points (95%); one seed per run.

## Findings

**1. No length drift under a correctness-only reward on this task.** 278 → 259 tokens, truncation 10% → 7%, accuracy +4. A truncated answer has no final number and scores 0, so the 400-token cap is already an implicit length penalty and RL learns to finish inside it. In the agentic-search setting the context budget was large relative to typical episodes, so nothing bounded growth. This half of the claim depends on the budget being loose; mine was tight.

**2. No knee on the λ frontier.** Every λ > 0 collapses length to 60–90 tokens, and accuracy falls monotonically: λ = 0.1 already costs 10 points, 0.25 costs 17, 0.5 costs 18. On GSM8K the tokens are the computation; on search, many tokens are overhead. Shorter answers are also more format-compliant (`####` use jumps from 2/300 to 276–295/300): the penalty taught the format, not better maths.

**3. The penalty works only with mean-only advantages — mechanism confirmed.** Same λ = 0.5, same everything else, std division on vs off: 0.527 vs 0.633 (+10.6 points), 61 vs 111 tokens; train correctness fell 0.65 → 0.57 with std and rose 0.68 → 0.80 without. In an all-correct group the only variance is length, so dividing by that small std turns tiny length differences into unit-scale advantages, and the strongest "be shorter" push lands on prompts the model already solves. Mean-only advantages and filtering of negligible-variance groups, as used in that report, both avoid this. With that recipe the penalty costs 3 points for 2.5× fewer tokens: a real trade rather than a collapse.

**4. OPD tied SFT-on-traces at a matched teacher budget.** 0.710 vs 0.710, both +4 over base and equal to GRPO with a verifier (0.707). OPD trained properly (reverse-KL loss 0.18 → 0.068, student entropy 0.35 → 0.11, clipped ratio 0.06–0.19). At the lower SFT learning rate (1e-5, 320 steps) the baseline is under-trained (train loss 0.131 vs 0.107) and lands 2.3 points below OPD, still inside the band; the fair comparison is the better-tuned baseline. The published OPD-over-SFT advantage did not appear here; candidates: the student's own tool-use behaviour in an agentic task, more than 200 steps, or GSM8K being partly in pretraining. Both distilled models abandoned the `####` format for the teacher's `\boxed{}` style, which is why truncation rose.

**5. GSM8K is easy for this model.** 30–60% of correctness-only groups have zero reward variance and contribute no gradient: DAPO's dynamic-sampling argument, observed directly.

## Caveats

One seed; 300 eval problems (±5); one model size; greedy eval; GSM8K may overlap Qwen's pretraining; λ was not tuned before the first penalty run; the OPD-from-GRPO-adapter arm (RL first, then distil) was not run.

## What broke, and the fixes

- Cluster GPU driver hang: `nvidia-smi` and every new CUDA context stuck in D state for all users; needed an admin reboot. Waited; no workaround from a user account.
- Driver 535 cannot run the default CUDA-13 torch wheel → installed from the cu128 index. Root disk full → env and HF cache on a data drive.
- TRL/transformers 5 API drift: `gradient_checkpointing` → `activation_checkpointing`; `warmup_ratio` removed from `SFTConfig` → `warmup_steps`; `torch_dtype` → `dtype`.
- OPD vocab mismatch: the 7B teacher's lm_head has 152,064 rows vs 151,936 for the 1.5B student (same tokenizer; extra rows are untrained padding). Sliced the teacher head and set `vocab_size` so TRL's shared-vocab check passes.
- Shared GPUs at 90–100% utilisation from other users: 20–38 s/step for GRPO (9 GB), 63–97 s/step for OPD (25 GB); all runs pinned with `CUDA_VISIBLE_DEVICES`.

## Next

- OPD initialised from the correctness-only GRPO adapter (RL first, then distil), ~3.5 h.
- λ frontier with mean-only advantages, where a knee may exist.
- Penalty target: all tokens vs truncation-only vs reasoning-tokens-only.
- Price the unpriced channel: in an agentic setting, charge search calls and re-sent context directly.

## Summary

Two claims about RL post-training were tested on GSM8K with a 1.5B model. First, the efficiency penalty in GRPO. Correctness-only RL gave +4 points and did not get longer: a 400-token cap already scores truncation as zero, so it acts as an implicit penalty. An explicit token penalty shortened answers in every run, but there was no knee; even λ = 0.1 cost 10 points, because on maths the tokens are the computation. The collapse was so severe because TRL's default divides group advantages by their std. In all-correct groups the only variance is length, so the normalisation turns a small penalty into the dominant signal on exactly the prompts the model already solves; switching it off at the same λ recovered 10.6 points. The penalty works, but only with mean-only advantages. Second, on-policy distillation from a 7B teacher against SFT on its verified traces at a matched teacher-token budget: they tied at 0.710, both +4 over base, the same as RL with a verifier.
