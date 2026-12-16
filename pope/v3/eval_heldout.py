"""Held-out accuracy + mean tokens + truncation rate for a base model or a saved LoRA, greedy decoding."""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from data import build
from rewards import extract_final_number, gsm8k_gold, format_ok

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default=None)
p.add_argument("--n", type=int, default=300)
p.add_argument("--max_new", type=int, default=400)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--tag", default="base")
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
if a.adapter:
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

ds = build("test", a.n, seed=1)
correct, toks, trunc, fmt, rows = 0, 0, 0, 0, []
for i in range(0, len(ds), a.bs):
    batch = ds[i:i + a.bs]
    texts = [tok.apply_chat_template(pr, tokenize=False, add_generation_prompt=True) for pr in batch["prompt"]]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
    for j in range(len(texts)):
        comp_ids = gen[j, enc["input_ids"].shape[1]:]
        comp_ids = comp_ids[comp_ids != tok.pad_token_id]
        n = int(comp_ids.numel()); toks += n; trunc += int(n >= a.max_new)
        text = tok.decode(comp_ids, skip_special_tokens=True)
        ok = extract_final_number(text) == gsm8k_gold(batch["answer"][j]); correct += int(ok)
        f_ok = format_ok(text); fmt += int(f_ok)
        rows.append({"q": batch["prompt"][j][-1]["content"], "completion": text, "correct": ok, "tokens": n, "format_ok": f_ok})

res = {"tag": a.tag, "n": len(ds), "accuracy": correct / len(ds), "mean_tokens": toks / len(ds), "trunc_rate": trunc / len(ds),
       "format_rate": fmt / len(ds), "correct_and_format": sum(r["correct"] and r["format_ok"] for r in rows) / len(ds)}
print(json.dumps(res, indent=2))
os.makedirs("evals", exist_ok=True)
json.dump({"summary": res, "rows": rows}, open(f"evals/{a.tag}.json", "w"), indent=1)
