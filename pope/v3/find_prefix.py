"""POPE prefix selection (paper Section 4, "Formal description").

For every hard problem, try coarse uniformly spaced prefixes of the human solution (default 25%, 50%, 75% of its
lines), shortest first. Under each prefix, sample the BASE model g times with the POPE instruction; the first
(shortest) prefix that yields >= 1 correct rollout is kept. Problems where no candidate works get a random prefix
shorter than 1/4 of the solution (at least one line), as in the paper.

Output: hard/prefix.json  {"<idx>": {"k": <lines>, "frac": <fraction or "fallback">, "succ": <correct of g>}}
"""
import argparse, json, os, random
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from data import SYSTEM, GUIDED, solution_lines
from rewards import extract_final_number, gsm8k_gold

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--hard_file", default="hard/pass_counts.json")
p.add_argument("--threshold", type=int, default=0)
p.add_argument("--fracs", default="0.25,0.5,0.75")
p.add_argument("--g", type=int, default=8)
p.add_argument("--max_tokens", type=int, default=400)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="hard/prefix.json")
a = p.parse_args()
torch.manual_seed(a.seed)
random.seed(a.seed)
fracs = sorted(float(f) for f in a.fracs.split(","))

hard = [r for r in json.load(open(a.hard_file)) if r["n_correct"] <= a.threshold]
print(f"hard problems: {len(hard)}   candidate fractions: {fracs}   samples per candidate: {a.g}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()


def n_success(user_msgs, golds):
    """Sample g completions per user message; return number correct per message."""
    counts = []
    for s in range(0, len(user_msgs), a.bs):
        msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}] for u in user_msgs[s:s + a.bs]]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                 max_new_tokens=a.max_tokens, num_return_sequences=a.g,
                                 pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        comps = tok.batch_decode(gen, skip_special_tokens=True)
        for j, gold in enumerate(golds[s:s + a.bs]):
            counts.append(sum(extract_final_number(c) == gold for c in comps[j * a.g:(j + 1) * a.g]))
    return counts


result = {}
remaining = list(range(len(hard)))
for f in fracs:                                   # shortest first; a problem leaves `remaining` once it succeeds
    users, golds, ks = [], [], []
    for i in remaining:
        lines = solution_lines(hard[i]["answer"])
        k = max(1, int(len(lines) * f))
        users.append(GUIDED.format(question=hard[i]["question"], prefix="\n".join(lines[:k])))
        golds.append(gsm8k_gold(hard[i]["answer"]))
        ks.append(k)
    counts = n_success(users, golds)
    still = []
    for i, k, c in zip(remaining, ks, counts):
        if c >= 1:
            result[str(hard[i]["idx"])] = {"k": k, "frac": f, "succ": c}
        else:
            still.append(i)
    print(f"frac {f}: {len(remaining) - len(still)} succeeded, {len(still)} remain", flush=True)
    remaining = still

for i in remaining:                               # fallback: random prefix shorter than 1/4 of the solution, >= 1 line
    L = len(solution_lines(hard[i]["answer"]))
    k = random.randint(1, max(1, L // 4))
    result[str(hard[i]["idx"])] = {"k": k, "frac": "fallback", "succ": 0}

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(result, open(a.out, "w"), indent=1)
print("chosen prefix:", dict(Counter(str(v["frac"]) for v in result.values())),
      "  mean lines used:", round(sum(v["k"] for v in result.values()) / len(result), 2),
      "  (fallback = no candidate prefix produced a success)")
