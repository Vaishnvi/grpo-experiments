from data import build_pope, make_prefix
import json

rows = json.load(open("hard/pass_counts.json"))
hard = [r for r in rows if r["n_correct"] == 0]
nlines = [len([l for l in r["answer"].split("\n") if l.strip() and not l.startswith("####")]) for r in hard]
print("hard problems:", len(hard), " solution lines min/median/max:", min(nlines), sorted(nlines)[len(nlines)//2], max(nlines))
print("one-line solutions (no guided row):", sum(n == 1 for n in nlines))
ds = build_pope("hard/pass_counts.json", threshold=0, frac=0.5, guided=True)
print("rows:", len(ds), " guided:", sum(ds["guided"]), " unguided:", len(ds) - sum(ds["guided"]))
g = [r for r in ds if r["guided"] == 1][0]
print("\n=== one guided prompt (user turn) ===\n" + g["prompt"][1]["content"])
print("\n=== its gold ===\n" + g["answer"])