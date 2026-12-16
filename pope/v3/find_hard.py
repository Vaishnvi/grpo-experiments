"""Sample g completions per GSM8K training problem and count how many are correct (HF generate, no vLLM).

Default            : all 2000 training prompts, base model          -> hard/pass_counts.json
--only F           : restrict to the problems in F with n_correct <= --only_thr  (re-evaluate the hard set)
--adapter D        : load a LoRA adapter from D on top of the base model          (evaluate a trained policy)
--sample_seed S    : sampling seed separate from the data-shuffle seed (--seed), for base-model resample controls
"""
import argparse, json, os
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from data import build
from rewards import extract_final_number, gsm8k_gold

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default=None)
p.add_argument("--n_train", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)               # data shuffle seed: must stay 0 to match training
p.add_argument("--sample_seed", type=int, default=None)     # sampling seed; defaults to --seed
p.add_argument("--g", type=int, default=8)
p.add_argument("--max_tokens", type=int, default=400)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--only", default=None)
p.add_argument("--only_thr", type=int, default=0)
p.add_argument("--out", default="hard/pass_counts.json")
a = p.parse_args()
torch.manual_seed(a.seed if a.sample_seed is None else a.sample_seed)

ds = build("train", a.n_train, seed=a.seed)
orig_idx = list(range(len(ds)))                  # position in the shuffled 2000 = the idx used everywhere
if a.only:
    keep = sorted({r["idx"] for r in json.load(open(a.only)) if r["n_correct"] <= a.only_thr})
    ds = ds.select(keep)
    orig_idx = keep
print(f"problems: {len(ds)}   adapter: {a.adapter}   sample_seed: {a.sample_seed}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()

rows = []
for s in range(0, len(ds), a.bs):
    chunk = ds[s:s + a.bs]
    texts = [tok.apply_chat_template(pr, tokenize=False, add_generation_prompt=True) for pr in chunk["prompt"]]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                             max_new_tokens=a.max_tokens, num_return_sequences=a.g,
                             pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    comps = tok.batch_decode(gen, skip_special_tokens=True)
    for j in range(len(texts)):
        gold = gsm8k_gold(chunk["answer"][j])
        mine = comps[j * a.g:(j + 1) * a.g]
        n_correct = sum(extract_final_number(c) == gold for c in mine)
        n_trunc = sum(len(tok(c)["input_ids"]) >= a.max_tokens for c in mine)
        rows.append({"idx": orig_idx[s + j], "question": chunk["prompt"][j][1]["content"],
                     "answer": chunk["answer"][j], "n_correct": n_correct, "n_trunc": n_trunc})
    print(f"{s + len(texts)}/{len(ds)}  running 0/{a.g} count: {sum(r['n_correct'] == 0 for r in rows)}", flush=True)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(rows, open(a.out, "w"), indent=1)
hist = Counter(r["n_correct"] for r in rows)
print("n_correct out of", a.g, "->", dict(sorted(hist.items())))
print(f"0/{a.g}: {hist[0]}   <=1/{a.g}: {hist[0] + hist[1]}   <=2/{a.g}: {hist[0] + hist[1] + hist[2]}")
print(f"solved (>=1 correct): {len(rows) - hist[0]}/{len(rows)}   "
      f"mean pass@1: {sum(r['n_correct'] for r in rows) / (a.g * len(rows)):.3f}   "
      f"mean truncated per problem: {sum(r['n_trunc'] for r in rows) / len(rows):.2f}/{a.g}")
