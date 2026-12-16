"""Paired comparison of two eval_heldout.py outputs on the same held-out problems (same order, seed=1)."""
import json, sys
a = json.load(open(sys.argv[1]))["rows"]
b = json.load(open(sys.argv[2]))["rows"]
assert len(a) == len(b), "different number of rows"
fix = sum((not x["correct"]) and y["correct"] for x, y in zip(a, b))
brk = sum(x["correct"] and (not y["correct"]) for x, y in zip(a, b))
both = sum(x["correct"] and y["correct"] for x, y in zip(a, b))
acc_a = sum(x["correct"] for x in a) / len(a); acc_b = sum(y["correct"] for y in b) / len(b)
print(f"{sys.argv[2]} vs {sys.argv[1]}: acc {acc_b:.3f} vs {acc_a:.3f}   fixes {fix}  breaks {brk}  both right {both}  n={len(a)}")
