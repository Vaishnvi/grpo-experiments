"""GRPO on GSM8K: correctness-only vs correctness + efficiency penalty.

Reproduces, at toy scale, the reported lesson that correctness-only RL lets length/truncation creep up
and can lower accuracy, while a combined penalty keeps accuracy and cuts tokens.

Usage (one GPU):
  python train_grpo.py --run correctness_only
  python train_grpo.py --run with_penalty --lam 0.5 --trunc_penalty 0.5
"""
import argparse, json, os, time
import torch
from transformers import AutoTokenizer
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from data import build
from rewards import correctness_reward, make_length_penalty

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, choices=["correctness_only", "with_penalty"])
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
p.add_argument("--scale_rewards", default="group", choices=["group", "batch", "none"])  # advantage normalisation; none = (r - mean) only (Dr. GRPO)
p.add_argument("--tag", default=None)                        # optional suffix: output dir runs/<run>_<tag>
a = p.parse_args()

out_dir = os.path.join(a.out, a.run if a.tag is None else f"{a.run}_{a.tag}")
os.makedirs(out_dir, exist_ok=True)
json.dump(vars(a), open(os.path.join(out_dir, "args.json"), "w"), indent=2)

tok = AutoTokenizer.from_pretrained(a.model)
train = build("train", a.n_train, a.seed)

reward_funcs = [correctness_reward]
if a.run == "with_penalty":
    reward_funcs.append(make_length_penalty(a.lam, a.max_completion, a.trunc_penalty, tok))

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
    mask_truncated_completions=False, # keep truncated ones so the penalty can see them
    # ---- logging ----
    logging_steps=5,
    save_steps=50,
    save_total_limit=3,
    log_completions=True,
    num_completions_to_print=2,
    report_to="none",
    remove_unused_columns=False,      # keep `answer` so reward funcs receive it
)

lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
                  task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

trainer = GRPOTrainer(model=a.model, reward_funcs=reward_funcs, args=cfg,
                      train_dataset=train, processing_class=tok, peft_config=lora)

t0 = time.time()
trainer.train()
trainer.save_model(os.path.join(out_dir, "final"))
# dump the full log history for plotting
json.dump(trainer.state.log_history, open(os.path.join(out_dir, "log_history.json"), "w"))
print(f"done in {(time.time()-t0)/60:.1f} min -> {out_dir}")
