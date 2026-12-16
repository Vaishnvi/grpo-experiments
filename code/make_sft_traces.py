"""Off-policy distillation data: sample the 7B teacher on the same GSM8K train prompts, keep verified-correct solutions.

Writes data/sft_traces.jsonl (one line per teacher sample, correct or not, with token counts) so that a later SFT run
can be cut at any teacher-token budget. Prints total teacher tokens generated.

  python make_sft_traces.py --samples 2
"""
import argparse, json, os, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from data import build
from rewards import extract_final_number, gsm8k_gold

p = argparse.ArgumentParser()
p.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--n_train", type=int, default=2000)
p.add_argument("--samples", type=int, default=2)       # teacher samples per prompt
p.add_argument("--temperature", type=float, default=0.7)
p.add_argument("--top_p", type=float, default=0.95)
p.add_argument("--max_new", type=int, default=400)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="data/sft_traces.jsonl")
a = p.parse_args()

torch.manual_seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.teacher, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16, device_map="cuda").eval()
ds = build("train", a.n_train, a.seed)               # identical prompt set to the GRPO / OPD runs
os.makedirs(os.path.dirname(a.out), exist_ok=True)

t0 = time.time(); n_tok = n_ok = n_all = 0
with open(a.out, "w") as f:
    for i in range(0, len(ds), a.bs):
        batch = ds[i:i + a.bs]
        texts = [tok.apply_chat_template(pr, tokenize=False, add_generation_prompt=True) for pr in batch["prompt"]]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, temperature=a.temperature,
                                 top_p=a.top_p, num_return_sequences=a.samples)
        for j in range(len(texts)):
            gold = gsm8k_gold(batch["answer"][j])
            for s in range(a.samples):
                comp_ids = gen[j * a.samples + s, enc["input_ids"].shape[1]:]
                comp_ids = comp_ids[comp_ids != tok.pad_token_id]
                n = int(comp_ids.numel()); n_tok += n; n_all += 1
                text = tok.decode(comp_ids, skip_special_tokens=True)
                ok = extract_final_number(text) == gold; n_ok += int(ok)
                f.write(json.dumps({"idx": i + j, "prompt": batch["prompt"][j], "completion": text,
                                    "correct": bool(ok), "tokens": n, "truncated": n >= a.max_new}) + "\n")
        if (i // a.bs) % 5 == 0:
            print(f"{i + len(texts)}/{len(ds)} prompts | teacher tokens {n_tok} | kept {n_ok}/{n_all} | {(time.time()-t0)/60:.1f} min", flush=True)

stats = {"prompts": len(ds), "samples_per_prompt": a.samples, "teacher_tokens_generated": n_tok, "samples": n_all,
         "correct_samples": n_ok, "teacher_accuracy": n_ok / n_all, "minutes": (time.time() - t0) / 60,
         "temperature": a.temperature, "top_p": a.top_p}
json.dump(stats, open(a.out.replace(".jsonl", "_stats.json"), "w"), indent=2)
print(json.dumps(stats, indent=2))
