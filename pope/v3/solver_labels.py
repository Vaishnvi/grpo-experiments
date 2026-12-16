"""Precompute a stronger solver's answer to every question we train or evaluate on (no gold used in the label).

Writes hard/solver_labels.json  {question_text: answer_number_or_null}
and prints the solver's own accuracy against gold on each set, which is the ceiling of this verifier.
Usage: python solver_labels.py        (needs ~16 GB GPU for Qwen2.5-7B-Instruct, a few minutes)
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from data import build, SYSTEM
from rewards import extract_final_number, gsm8k_gold

p = argparse.ArgumentParser()
p.add_argument("--solver", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--hard_file", default="hard/pass_counts.json")
p.add_argument("--threshold", type=int, default=0)
p.add_argument("--n_test", type=int, default=300)
p.add_argument("--max_tokens", type=int, default=512)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--out", default="hard/solver_labels.json")
a = p.parse_args()

hard = [r for r in json.load(open(a.hard_file)) if r["n_correct"] <= a.threshold]
test = build("test", a.n_test, seed=1)
sets = {"hard_train": [(r["question"], r["answer"]) for r in hard],
        "heldout_test": [(r["prompt"][1]["content"], r["answer"]) for r in test]}

tok = AutoTokenizer.from_pretrained(a.solver); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(a.solver, dtype=torch.bfloat16).cuda().eval()

labels = {}
for name, items in sets.items():
    qs = [q for q, _ in items]
    for s in range(0, len(qs), a.bs):
        msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] for q in qs[s:s + a.bs]]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, max_new_tokens=a.max_tokens, pad_token_id=tok.pad_token_id)
        for q, g in zip(qs[s:s + a.bs], tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            labels[q] = extract_final_number(g)
        print(f"{name}: {min(s + a.bs, len(qs))}/{len(qs)}", flush=True)
    acc = sum(labels[q] == gsm8k_gold(ans) for q, ans in items) / len(items)
    none = sum(labels[q] is None for q, _ in items)
    print(f"solver accuracy vs gold on {name}: {acc:.3f}   (no answer parsed: {none})", flush=True)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(labels, open(a.out, "w"), indent=1)
print("wrote", a.out, "with", len(labels), "questions")
