# POPE v2: paper's prefix rule + paper's instruction

Drop these files into `~/pope` (they replace `data.py`, `train_grpo.py`, `find_hard.py`, `eval_heldout.py`
and add `find_prefix.py`, `compare.py`, `run_v2.sh`). `rewards.py` is unchanged. Nothing in `hard/`, `runs/` or
`evals/` is touched; v1 results stay comparable.

## What changed from v1 (the two arms you already ran)

| | v1 (`pope_guided`) | v2 (`pope_guided_v2`) | paper (Section 4) |
|---|---|---|---|
| prefix length | fixed: first 50% of solution lines | per problem: shortest of {25%, 50%, 75%} of lines under which the **base model** gets >= 1 of 8 correct; else a random prefix < 1/4 of the solution | shortest of coarse uniformly spaced prefixes that yields a success under the base model; else random prefix < 1/4 |
| instruction | own wording, "Do not start over" | paper's system instruction verbatim, `\boxed{}` -> `#### <number>` | paper's |
| mixture | 1:1 unguided : guided | same | same |
| everything else | identical to arms A/B | identical to arms A/B | see below |

So v2 vs v1 isolates exactly two things: the prefix-selection rule and the instruction wording.

## What still differs from the paper (say these out loud when reporting)

Model Qwen2.5-1.5B-Instruct + LoRA r16 (paper: Qwen3-4B-Instruct-2507, full fine-tune) · completion cap 400 tokens
(paper: 16,384 train / 32,768 eval) · hard = 0/8 at 400 tokens (paper: 0/128 at 32k) · temperature 1.0 (paper 0.8) ·
clip 0.2 symmetric, TRL 1.18 synchronous (paper: 0 / 5.0, pipeline-rl asynchronous) · 300 steps x 16 completions
(paper: 1,000 steps x 32 prompts x 8) · candidate prefixes at 3 fractions with 8 samples each (paper does not state
the grid size or samples per candidate) · solvability measured with n = k = 8 (paper: n >> k estimator) · GSM8K
(paper: DAPO-17K / OmniMath 5-8 / AceReason).

## Run

```bash
# ssh into the GPU machine
source ~/grpo_efficiency/env.sh && cd ~/pope
# copy the files from this zip into ~/pope first
nohup bash run_v2.sh 0 > run_v2.log 2>&1 &        # 0 = GPU index; whole chain ~3 h
tail -f run_v2.log
```

The chain: `find_prefix.py` (base model, ~10 min; prints how many problems succeed at 25% / 50% / 75% and how many
fall back) -> `train_grpo.py --pope --prefix_file hard/prefix.json` (~2.5 h) -> `find_hard.py --adapter` on the 226
-> `eval_heldout.py` on the 300 -> `compare.py` against v1 guided and v1 unguided.

Files produced: `hard/prefix.json`, `prefix_v2.log`, `train_v2.log`, `runs/pope_guided_v2/`,
`hard/after_guided_v2.json`, `evals/pope_guided_v2.json`.

## Numbers to read afterwards

- `prefix_v2.log` last line: distribution of chosen prefixes and mean lines. If most problems need 75% or fall back,
  the base model needs a lot of help on this set; if most succeed at 25%, the v1 prefixes were longer than necessary.
- hard set: `solved (>=1 correct)` and `mean pass@1` vs v1 guided (152/226, 0.209), v1 unguided (138/226, 0.172),
  base resample (97/226, 0.098).
- held-out: accuracy and the paired fixes/breaks vs v1 guided (0.737) and v1 unguided (0.677).

## Reference numbers from v1 (for the write-up)

| | still 0/8 | solved | mean pass@1 | trunc / 8 | held-out acc | vs base fixes/breaks |
|---|---|---|---|---|---|---|
| base, resampled | 129 | 97 | 0.098 | 3.23 | 0.667 | - |
| hard set, unguided | 88 | 138 | 0.172 | 2.74 | 0.677 | 25 / 22 |
| hard set + guided (v1, 50%) | 74 | 152 | 0.209 | 3.03 | 0.737 | 43 / 22 |
