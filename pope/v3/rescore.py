"""Re-score saved held-out evals with a \\boxed{}-aware extractor; no GPU, no re-generation."""
import json, re, sys, glob
from data import build
from rewards import extract_final_number, gsm8k_gold, _norm
_BOX = re.compile(r"\\boxed\{([^{}]*)\}")

def extract_v2(text):
    if "####" in text:
        return extract_final_number(text)              # explicit answer line wins
    m = _BOX.findall(text)
    if m:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", m[-1])
        if nums:
            return _norm(nums[-1])
    return extract_final_number(text)                  # 'answer is' then last-number fallback, as before

test = build("test", 300, seed=1); gold = [gsm8k_gold(r["answer"]) for r in test]
for f in sorted(sys.argv[1:]):
    rows = json.load(open(f))["rows"]
    old = sum(r["correct"] for r in rows)
    new_ok = [(extract_v2(r["completion"]) == g) for r, g in zip(rows, gold)]
    up = sum((not r["correct"]) and n for r, n in zip(rows, new_ok)); down = sum(r["correct"] and (not n) for r, n in zip(rows, new_ok))
    print(f"{f:55s} old {old/300:.3f}  new {sum(new_ok)/300:.3f}   +{up} -{down}")