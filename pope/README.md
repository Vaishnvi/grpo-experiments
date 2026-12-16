# POPE at small scale: learning from hard problems with guided prefixes

A small-scale reproduction of the central experiment in *POPE: Learning to Reason on Hard Problems via Privileged On-Policy Exploration*
(Qu, Setlur, Smith, Salakhutdinov, Kumar; arXiv 2601.18779), built on top of the GRPO setup in `../code/`.

The question the paper asks: when a problem is so hard that the model never solves it (0 successes out of many samples),
GRPO gets no gradient on it, because every rollout in the group has the same reward. POPE's fix is to give the model a
*prefix* of the reference solution as part of the prompt (a "guided copy" of the problem), so some rollouts succeed and a
gradient appears, and to train on a 1:1 mixture of guided and unguided copies. At test time no prefix is given.

This folder reproduces that comparison on GSM8K with a 1.5B model, then adds two extensions the paper does not have.

## What is here

| folder | arm(s) | what it isolates |
|---|---|---|
| `v1/` | `pope_unguided`, `pope_guided` | the two original arms: hard problems alone vs hard problems + guided copies (own prefix rule: fixed 50% of solution lines) |
| `v2/` | `pope_guided_v2` | the paper's prefix-selection rule (shortest of 25/50/75% under which the base model succeeds at least once, else a random prefix < 1/4) and the paper's instruction wording, everything else identical to v1 |
| `v3/` | `v3a_format`, `v3b_format_solver` | aspect verifiers added to the v2 reward: a programmatic format check (v3a), and a second-opinion solver-agreement verifier (v3b). An LLM faithfulness judge was built, audited, and rejected; the audit is in `v3/judge_audit.py` |
| `results/` | | eval and audit JSONs copied from the GPU machine (see `results/README.md`) |

Each version folder is self-contained: `data.py`, `rewards.py`, `train_grpo.py`, `find_hard.py`, `find_prefix.py`,
`eval_heldout.py`, `compare.py`, and a `run_*.sh` chain. The version READMEs (`v2/README_v2.md`, `v3/README_v3.md`)
describe the exact changes between versions and the order of operations.

## Setup

Same as the top-level project: Qwen2.5-1.5B-Instruct, LoRA r=16 alpha=32 on all attention and MLP projections, TRL 1.18
GRPO with 8 rollouts per prompt, 2 prompts per step, 300 steps, 400-token completion cap, temperature 1.0, beta=0.
Reward is binary correctness of the final number (`rewards.py`), extracted from `#### <number>`, then "answer is",
then the last number in the completion.

The hard set: `find_hard.py` samples the base model 8 times on each GSM8K training problem and keeps the ones with 0/8
correct. That gave 226 problems. The held-out set is 300 GSM8K test problems, greedy decoding.

## Results

Held-out accuracy (300 problems, greedy). "Corrected" re-scores every completion with an extractor that also parses
`\boxed{}`; the original extractor missed those and under-counted every arm by 1 to 2 points. Pairs are fixes/breaks
against the arm named.

| arm | held-out acc | corrected | pairs vs base | pairs vs unguided |
|---|---|---|---|---|
| base model | 0.667 | 0.673 | | |
| hard set, unguided | 0.677 | 0.687 | 25 / 22 | |
| hard set + guided, v1 | 0.737 | 0.750 | 43 / 22 | 35 / 17 |
| hard set + guided, v2 (paper's prefix rule) | 0.720 | 0.737 | | 31 / 18 |
| v3a: v2 + 0.2 x format reward | 0.693 | | | |

On the 226 hard problems, resampled 8 times after training:

| arm | still 0/8 | solved (>= 1/8) | mean pass@1 | truncations / 8 |
|---|---|---|---|---|
| base, resampled | 129 | 97 | 0.098 | 3.23 |
| unguided | 88 | 138 | 0.172 | 2.74 |
| guided v1 | 74 | 152 | 0.209 | 3.03 |
| guided v2 | 78 | 148 | 0.199 | 2.46 |
| v3a | 64 | 162 | 0.247 | 1.49 |

The paper's ordering holds at this scale: training on hard problems alone mostly rescues the problems that were nearly
solvable, and the guided copies are what move the problems with no successes at all, with the gain transferring to held-out
problems where no guide is shown. The v2 prefix rule (the paper's) chose shorter prefixes than v1 (102 of 226 problems
succeeded at 25%, 38 at 50%, 40 at 75%, 46 fell back to a random short prefix; mean 1.66 lines) and came out slightly
below v1 on held-out accuracy, within what two runs of this size can distinguish.

The format aspect verifier (v3a) raised format adherence to 0.96 and shortened completions (206 tokens mean, truncations
down to 1.49/8) but did not raise accuracy. Before adding an LLM judge as a second aspect, it was audited against the
v2 held-out completions: agreement with correctness 0.833, NO on 2/216 correct answers, YES on 48/84 wrong ones. Reading
the disagreements, 2 of 8 sampled "wrong" answers were verifier false negatives (`\boxed{}` followed by a trailing
number), 3 were truncations, and the rest were arithmetic slips or misreadings the judge passed because the steps were
internally consistent. A faithfulness judge rewards coherent wrong answers, so it was not used as a reward; v3b replaces it
with agreement against a stronger solver's answer (`solver_labels.py`), which is cheaper and auditable the same way.

## What differs from the paper

Say these out loud when reporting. Model Qwen2.5-1.5B-Instruct + LoRA (paper: Qwen3-4B-Instruct-2507, full fine-tune).
Completion cap 400 tokens (paper: 16,384 train / 32,768 eval). Hard = 0/8 at 400 tokens (paper: 0/128 at 32k).
Temperature 1.0 (paper 0.8). Symmetric clip 0.2, synchronous TRL (paper: clip 0 / 5.0, asynchronous pipeline-RL).
300 steps x 16 completions (paper: 1,000 steps x 32 prompts x 8). GSM8K (paper: DAPO-17K, OmniMath, AceReason).
Solvability measured with n = k = 8 (paper: n much larger than k). This is a reproduction of the mechanism, not of the
numbers.

## Running

```bash
source ../code/env.sh            # the project env: torch 2.11 cu128, trl 1.18.2, transformers 5.24, peft 0.22
cd v2 && bash run_v2.sh 0        # GPU index; find_prefix -> train -> find_hard --adapter -> eval_heldout -> compare
cd ../v3 && bash run_v3a.sh 0    # format audit -> train v3a -> evals -> compare
python solver_labels.py && python judge_audit.py --mode solver --evals ../v2/evals/pope_guided_v2.json --tag pope_guided_v2
bash run_v3b.sh 0
```

The chains expect `hard/pass_counts.json` from `find_hard.py` on the base model first; `v2/README_v2.md` has the full
order.
