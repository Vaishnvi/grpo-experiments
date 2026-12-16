"""Plot reward, completion length, truncation and zero-variance fraction per run from TRL's log_history.

KL and PPO-clip panels are omitted: with beta=0 there is no reference model (no KL), and with num_iterations=1
the importance ratio is identically 1 so the clip never fires. Both are expected to be empty/zero."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = sys.argv[1:] or ["runs/correctness_only", "runs/with_penalty"]
keys = [("rewards/correctness_reward/mean", "correctness reward (train)"),
        ("completions/mean_length", "mean completion tokens"),
        ("completions/clipped_ratio", "truncation rate"),
        ("frac_reward_zero_std", "zero-variance groups (frac)")]
fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.2))
for r in runs:
    h = json.load(open(os.path.join(r, "log_history.json")))
    for ax, (k, title) in zip(axes, keys):
        xs = [e["step"] for e in h if k in e]; ys = [e[k] for e in h if k in e]
        if xs: ax.plot(xs, ys, label=os.path.basename(r))
        ax.set_title(title, fontsize=9); ax.set_xlabel("step")
axes[0].legend(fontsize=8); plt.tight_layout(); plt.savefig("curves.png", dpi=150); print("curves.png")
