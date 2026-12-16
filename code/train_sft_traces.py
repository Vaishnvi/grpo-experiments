"""SFT the 1.5B student on verified-correct teacher traces (off-policy distillation), loss on the assistant turn only.

Teacher-token budget: traces are consumed in generation order; ALL generated tokens (kept or discarded) count against
--max_teacher_tokens, so the budget is the teacher cost actually paid, comparable to OPD's teacher_tokens_scored.

  python train_sft_traces.py --tag sft_traces --max_teacher_tokens 800000
"""
import argparse, json, os, time
from datasets import Dataset
from transformers import AutoTokenizer
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--traces", default="data/sft_traces.jsonl")
p.add_argument("--max_teacher_tokens", type=int, default=None)
p.add_argument("--out", default="runs")
p.add_argument("--tag", default="sft_traces")
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--max_length", type=int, default=1024)
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

out_dir = os.path.join(a.out, a.tag); os.makedirs(out_dir, exist_ok=True)
json.dump(vars(a), open(os.path.join(out_dir, "args.json"), "w"), indent=2)

rows, spent, kept = [], 0, 0
for line in open(a.traces):
    r = json.loads(line)
    if a.max_teacher_tokens is not None and spent + r["tokens"] > a.max_teacher_tokens:
        break
    spent += r["tokens"]
    if r["correct"] and not r["truncated"]:
        rows.append({"prompt": r["prompt"], "completion": [{"role": "assistant", "content": r["completion"]}]}); kept += 1
print(f"teacher tokens used {spent} -> {kept} correct traces for SFT")
json.dump({"teacher_tokens_used": spent, "sft_examples": kept}, open(os.path.join(out_dir, "teacher_budget.json"), "w"), indent=2)
ds = Dataset.from_list(rows).shuffle(seed=a.seed)

tok = AutoTokenizer.from_pretrained(a.model)
lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
cfg = SFTConfig(
    output_dir=out_dir, seed=a.seed,
    model_init_kwargs={"dtype": "bfloat16"},
    max_length=a.max_length,
    completion_only_loss=True,            # prompt-completion format: loss only on the assistant completion tokens
    num_train_epochs=a.epochs,
    per_device_train_batch_size=a.batch,
    gradient_accumulation_steps=a.grad_accum,
    learning_rate=a.lr,
    lr_scheduler_type="cosine", warmup_steps=10,
    bf16=True,
    logging_steps=5, save_strategy="no", report_to="none",
)
trainer = SFTTrainer(model=a.model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
t0 = time.time(); trainer.train()
trainer.save_model(os.path.join(out_dir, "final"))
json.dump(trainer.state.log_history, open(os.path.join(out_dir, "log_history.json"), "w"))
print(f"done in {(time.time()-t0)/60:.1f} min -> {out_dir}")
