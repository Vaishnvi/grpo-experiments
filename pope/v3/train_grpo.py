"""GRPO on GSM8K: correctness-only vs correctness + efficiency penalty, and POPE (hard problems + guided copies).

Usage (one GPU):
  python train_grpo.py --run correctness_only
  python train_grpo.py --run with_penalty --lam 0.5 --trunc_penalty 0.5
  python train_grpo.py --pope --no_guide --run pope_unguided                                  # arm A: hard set only
  python train_grpo.py --pope            --run pope_guided                                    # arm B: fixed 50% prefix
  python train_grpo.py --pope            --run pope_guided_v2 --prefix_file hard/prefix.json  # arm B, paper's prefix rule
  python train_grpo.py --pope --run v3a_format --prefix_file hard/prefix.json --format_w 0.2               # + format verifier
  python train_grpo.py --pope --run v3b_format_judge --prefix_file hard/prefix.json --format_w 0.2 --judge_w 0.2  # + judge
"""
import argparse, json, os, time
import torch
from transformers import AutoTokenizer
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from data import build, build_pope
from rewards import correctness_reward, make_length_penalty, format_reward, JudgeReward, SolverAgreeReward

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)                          # any name; "with_penalty" still turns the penalty on
p.add_argument("--penalty", action="store_true")                # explicit switch for the length penalty
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--out", default="runs")
p.add_argument("--n_train", type=int, default=2000)
p.add_argument("--max_steps", type=int, default=300)
p.add_argument("--num_generations", type=int, default=8)        # G
p.add_argument("--batch", type=int, default=8)                  # prompts*G per device per step must be divisible by G
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--max_completion", type=int, default=400)
p.add_argument("--beta", type=float, default=0.0)               # KL coef; 0 -> no reference model loaded
p.add_argument("--lam", type=float, default=0.5)                # efficiency penalty weight
p.add_argument("--trunc_penalty", type=float, default=0.5)
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--use_vllm", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--scale_rewards", default="group", choices=["group", "batch", "none"])  # none = (r - mean) only (Dr. GRPO)
p.add_argument("--tag", default=None)                           # optional suffix: output dir runs/<run>_<tag>
# ---- POPE ----
p.add_argument("--pope", action="store_true")                   # train on the hard set instead of build("train")
p.add_argument("--hard_file", default="hard/pass_counts.json")
p.add_argument("--threshold", type=int, default=0)              # n_correct <= threshold counts as hard
p.add_argument("--prefix_frac", type=float, default=0.5)        # used only when --prefix_file is not given
p.add_argument("--prefix_file", default=None)                   # hard/prefix.json from find_prefix.py (paper's rule)
p.add_argument("--no_guide", action="store_true")               # arm A: hard problems, unguided only
# ---- aspect verifiers (v3) ----
p.add_argument("--format_w", type=float, default=0.0)           # weight of the format aspect verifier (0 = off)
p.add_argument("--judge_w", type=float, default=0.0)            # weight of the LLM-judge aspect verifier (0 = off)
p.add_argument("--judge_model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--judge_mode", default="solver", choices=["faithful", "solver"])   # faithful = LLM judge of steps; solver = agreement with precomputed 7B answers
p.add_argument("--solver_labels", default="hard/solver_labels.json")
a = p.parse_args()

out_dir = os.path.join(a.out, a.run if a.tag is None else f"{a.run}_{a.tag}")
os.makedirs(out_dir, exist_ok=True)
json.dump(vars(a), open(os.path.join(out_dir, "args.json"), "w"), indent=2)

tok = AutoTokenizer.from_pretrained(a.model)
if a.pope:
    train = build_pope(a.hard_file, a.threshold, a.prefix_frac, guided=not a.no_guide, prefix_file=a.prefix_file)
else:
    train = build("train", a.n_train, a.seed)
n_guided = sum(train["guided"]) if "guided" in train.column_names else 0
print(f"train rows: {len(train)}  guided rows: {n_guided}  unguided rows: {len(train) - n_guided}", flush=True)

reward_funcs, reward_weights = [correctness_reward], [1.0]
if a.run == "with_penalty" or a.penalty:
    reward_funcs.append(make_length_penalty(a.lam, a.max_completion, a.trunc_penalty, tok)); reward_weights.append(1.0)
if a.format_w > 0:
    reward_funcs.append(format_reward); reward_weights.append(a.format_w)
if a.judge_w > 0:
    reward_funcs.append(JudgeReward(a.judge_model) if a.judge_mode == "faithful" else SolverAgreeReward(a.solver_labels))
    reward_weights.append(a.judge_w)
print("rewards:", [getattr(f, "__name__", type(f).__name__) for f in reward_funcs], "weights:", reward_weights, flush=True)

cfg = GRPOConfig(
    output_dir=out_dir,
    seed=a.seed,
    # ---- rollout ----
    num_generations=a.num_generations,
    max_completion_length=a.max_completion,
    temperature=1.0,
    use_vllm=a.use_vllm,
    **({"vllm_mode": "colocate", "vllm_gpu_memory_utilization": 0.3} if a.use_vllm else {}),
    # ---- optimisation ----
    per_device_train_batch_size=a.batch,
    gradient_accumulation_steps=a.grad_accum,
    learning_rate=a.lr,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=10,
    max_steps=a.max_steps,
    bf16=True,
    activation_checkpointing=True,
    # ---- GRPO specifics ----
    beta=a.beta,                      # KL to reference
    epsilon=0.2,                      # PPO clip
    num_iterations=1,                 # 1 = strictly on-policy; >1 reuses rollouts (ratio != 1)
    loss_type="dapo",                 # token-level aggregation, no per-sequence length normalisation
    scale_rewards=a.scale_rewards,    # "group": advantage = (r - mean_G) / std_G ; "none": r - mean_G
    reward_weights=reward_weights,    # r = sum_k w_k * r_k  (TRL multiplies before summing)
    mask_truncated_completions=False, # keep truncated ones so the penalty can see them
    # ---- logging ----
    logging_steps=5,
    save_steps=50,
    save_total_limit=3,
    log_completions=True,
    num_completions_to_print=2,
    report_to="none",
    remove_unused_columns=False,      # keep `answer` (and `guided`) so reward funcs receive them
)

lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
                  task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

trainer = GRPOTrainer(model=a.model, reward_funcs=reward_funcs, args=cfg,
                      train_dataset=train, processing_class=tok, peft_config=lora)

t0 = time.time()
trainer.train()
trainer.save_model(os.path.join(out_dir, "final"))
json.dump(trainer.state.log_history, open(os.path.join(out_dir, "log_history.json"), "w"))
print(f"done in {(time.time()-t0)/60:.1f} min -> {out_dir}")
