"""On-policy distillation (OPD) of Qwen2.5-1.5B-Instruct from a 7B teacher on GSM8K prompts.

Student samples a completion per prompt; the teacher scores every completion token; the loss is the per-token
reverse KL  KL(student || teacher)  (TRL DistillationTrainer, beta=1.0). No verifier is involved: the teacher is
the whole learning signal: distilling a small student from a larger model on a public task.

Usage:
  python train_opd.py --tag opd                                   # from the base student
  python train_opd.py --tag opd_from_grpo --init_adapter runs/correctness_only/final   # RL then distil

Teacher/student vocab note: Qwen2.5-7B's lm_head has 152064 rows, the 1.5B's 151936; both tokenizers are identical
(151665 real tokens) and the extra rows are untrained padding. We slice the teacher head to the student's size so
TRL's shared-vocabulary check passes; the sliced rows can never be produced by the tokenizer.
"""
import argparse, dataclasses, json, os, time
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel
from trl import DistillationConfig, DistillationTrainer

from data import build

p = argparse.ArgumentParser()
p.add_argument("--student", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--init_adapter", default=None, help="optional LoRA adapter to start the student from (e.g. the GRPO run)")
p.add_argument("--out", default="runs")
p.add_argument("--tag", default="opd")
p.add_argument("--n_train", type=int, default=2000)
p.add_argument("--max_steps", type=int, default=200)
p.add_argument("--batch", type=int, default=8)                  # prompts (=completions) per device per micro-step
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--max_completion", type=int, default=400)
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--beta", type=float, default=1.0)               # 1.0 = reverse KL (on-policy distillation); 0.0 = forward KL
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

out_dir = os.path.join(a.out, a.tag)
os.makedirs(out_dir, exist_ok=True)
json.dump(vars(a), open(os.path.join(out_dir, "args.json"), "w"), indent=2)

tok = AutoTokenizer.from_pretrained(a.student)
train = build("train", a.n_train, a.seed)            # same 2000 prompts (same seed) as the GRPO runs

# ---- teacher: bf16, lm_head sliced to the student's vocab size (see module docstring) ----
student_vocab = AutoConfig.from_pretrained(a.student).vocab_size
teacher = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16, device_map="cuda")
teacher.eval(); teacher.requires_grad_(False)
head = teacher.get_output_embeddings()
if head.weight.shape[0] != student_vocab:
    assert head.weight.shape[0] > student_vocab and head.bias is None
    new_head = torch.nn.Linear(head.in_features, student_vocab, bias=False, device=head.weight.device, dtype=head.weight.dtype)
    new_head.weight = torch.nn.Parameter(head.weight.data[:student_vocab], requires_grad=False)
    teacher.set_output_embeddings(new_head)
    teacher.config.vocab_size = student_vocab
    print(f"teacher lm_head sliced {head.weight.shape[0]} -> {student_vocab} rows (padding rows only)")

# ---- student: base + fresh LoRA, or continue training an existing adapter ----
lora = None
if a.init_adapter:
    base = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.bfloat16, device_map="cuda")
    student = PeftModel.from_pretrained(base, a.init_adapter, is_trainable=True)
    student.print_trainable_parameters()
else:
    student = a.student
    lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

cfg_fields = {f.name for f in dataclasses.fields(DistillationConfig)}
ckpt_kw = {"activation_checkpointing": True} if "activation_checkpointing" in cfg_fields else {"gradient_checkpointing": True}
cfg = DistillationConfig(
    output_dir=out_dir,
    seed=a.seed,
    model_init_kwargs={"dtype": "bfloat16"},
    # ---- on-policy rollout from the student ----
    max_completion_length=a.max_completion,
    temperature=a.temperature,
    # ---- distillation loss ----
    beta=a.beta,                      # 1.0 -> KL(student || teacher), per token, over the full vocab
    # ---- optimisation (mirrors the GRPO runs) ----
    per_device_train_batch_size=a.batch,
    gradient_accumulation_steps=a.grad_accum,
    learning_rate=a.lr,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=10,
    max_steps=a.max_steps,
    bf16=True,
    **ckpt_kw,
    # ---- logging ----
    logging_steps=5,
    save_steps=50,
    save_total_limit=2,
    log_completions=True,
    num_completions_to_print=2,
    report_to="none",
)

trainer = DistillationTrainer(model=student, teacher_model=teacher, args=cfg, train_dataset=train,
                              processing_class=tok, peft_config=lora)

t0 = time.time()
trainer.train()
trainer.save_model(os.path.join(out_dir, "final"))
hist = trainer.state.log_history
json.dump(hist, open(os.path.join(out_dir, "log_history.json"), "w"))
# teacher-token budget actually consumed: completions scored by the teacher = steps * batch * grad_accum, times mean length
lens = [e["completions/mean_length"] for e in hist if "completions/mean_length" in e]
completions = a.max_steps * a.batch * a.grad_accum
budget = {"completions_scored": completions,
          "mean_completion_tokens": sum(lens) / len(lens) if lens else None,
          "teacher_tokens_scored": int(completions * sum(lens) / len(lens)) if lens else None,
          "minutes": (time.time() - t0) / 60}
json.dump(budget, open(os.path.join(out_dir, "teacher_budget.json"), "w"), indent=2)
print(f"done in {budget['minutes']:.1f} min -> {out_dir}; teacher tokens scored ~{budget['teacher_tokens_scored']}")
