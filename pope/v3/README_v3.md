# POPE v3: aspect verifiers on top of the v2 recipe

Own folder. Unzip to `~/POPE_v3`. It reads the hard set from `~/POPE/hard/` through a symlink the run
scripts create, and writes its own `runs/`, `evals/`, `audits/`. Nothing in `~/POPE` is modified.

## The ablation grid

| arm | folder | reward | isolates |
|---|---|---|---|
| v2 `pope_guided_v2` | ~/POPE | correctness | baseline: paper's prefix rule + paper's instruction |
| v3a `v3a_format` | ~/POPE_v3 | correctness + 0.2 · format | the programmatic aspect verifier |
| v3b `v3b_format_judge` | ~/POPE_v3 | correctness + 0.2 · format + 0.2 · judge | the LLM-judge aspect verifier on top |

Everything else (hard set, prefixes from `hard/prefix.json`, instruction, LoRA, GRPO config, 300 steps) is identical
across the three, so each row differs from the one above it by exactly one reward term.
TRL combines them as r = Σ_k w_k · r_k before computing group advantages (`reward_weights` in `GRPOConfig`).

## The two verifiers (`rewards.py`)

**format_reward** (programmatic): 1.0 iff the completion has exactly one `####` marker, it is on the last non-empty
line, and that line is `#### <one number>` and nothing else. Catches no-marker answers (which `correctness_reward`
still accepts through its last-number fallback), double answers, and answer-then-keep-talking.

**JudgeReward** (LLM, Qwen2.5-7B-Instruct, greedy, 3 tokens): asked, given the problem and the student solution and
NOT the gold, "do the steps written correctly derive the final answer on the last line? YES or NO". It checks whether
the reasoning supports the answer, not whether the answer is right. Loaded once inside the training process, on the
training GPU (~15 GB extra), called once per step on the 16 completions.

## Order of operations

1. **Wait for v2 to finish** (`~/POPE/run_v2.log` ends with `== done`). v3 needs `hard/prefix.json` and, for the
   audits, `~/POPE/evals/pope_guided_v2.json`.
2. **Start v3a** on a free GPU: `cd ~/POPE_v3 && nohup bash run_v3a.sh 1 > run_v3a.log 2>&1 &`
   It first prints the format audit (how many of v2's *correct* held-out completions the strict check rejects), then
   trains, then evaluates and compares against v2 and v1.
3. **Judge audit, before v3b**: `python judge_audit.py --evals ../POPE/evals/pope_guided_v2.json --tag pope_guided_v2`
   (needs a GPU with ~15 GB free; takes a few minutes). It prints the judge x correctness table and writes
   `audits/pope_guided_v2_judge.json`. Read the "wrong & YES" examples (judge fooled) and the "correct & NO" examples
   (judge too strict, or it caught a lucky last number). Rule of thumb: agreement >= 0.90 and sensible disagreements
   -> run v3b; judge says YES to a large share of wrong answers -> fix the prompt or the judge model first.
4. **Start v3b** when the audit passes: `nohup bash run_v3b.sh 1 > run_v3b.log 2>&1 &` (~3.5 h).

## Predictions, written before the runs

- v3a: held-out `format_rate` rises from v2's level toward 1.0; accuracy within ±3 points of v2; on the hard set the
  format term gives gradient to otherwise zero-variance groups, so format adoption is fastest on the all-wrong groups.
- v3b: `correct_and_format` at least as high as v3a; the judge term should reduce "right number, unsupported steps"
  completions, which the audit measures as the size of the "correct & NO" cell before vs after.

## Files

`rewards.py` (+ `format_ok`, `format_reward`, `JudgeReward`) · `train_grpo.py` (+ `--format_w`, `--judge_w`,
`--judge_model`, `reward_weights`) · `eval_heldout.py` (+ `format_rate`, `correct_and_format`) · `judge_audit.py` ·
`find_hard.py`, `find_prefix.py`, `data.py`, `compare.py` (same as v2) · `run_v3a.sh`, `run_v3b.sh` ·
`v1/` (the data.py and train_grpo.py texts the first two arms used, for lineage).

## Update (Dec 14, 00:50): the faithfulness judge failed its audit; v3b now uses a second-opinion verifier

Audit of `JudgeReward` on v2's 300 held-out completions: agreement with correctness 0.833, NO on 2/216 correct,
**YES on 48/84 wrong**. A judge told to grade only the solution's internal logic passes wrong GSM8K solutions that are
internally consistent misreadings. As a reward it would add a constant to correct answers and reward coherent wrong
ones, so it is not used.

v3b now uses `SolverAgreeReward`: Qwen2.5-7B-Instruct solves each question once (`solver_labels.py`, greedy, no gold),
and the reward is 1.0 iff the student's final number equals the solver's. Different aspect (agreement with a stronger
solver), zero training-time cost (dict lookup), auditable the same way. Steps:

```bash
CUDA_VISIBLE_DEVICES=4 python solver_labels.py                       # ~5 min; prints the solver's accuracy vs gold = this verifier's ceiling
CUDA_VISIBLE_DEVICES=4 python judge_audit.py --mode solver --evals ../POPE/evals/pope_guided_v2.json --tag pope_guided_v2
# if 'wrong & YES' is small (< ~20% of wrong) and 'correct & NO' is roughly the solver's own error rate:
nohup bash run_v3b.sh 5 > run_v3b.log 2>&1 &
```
`--judge_mode faithful` still selects the original LLM judge if you want to run it as a negative control.
