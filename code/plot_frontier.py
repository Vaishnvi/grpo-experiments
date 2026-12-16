"""Held-out accuracy vs mean completion tokens, one point per eval json (the accuracy-cost frontier)."""
import glob, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

files = sys.argv[1:] or sorted(glob.glob("evals/*.json"))
label = {"base": "base (no RL)", "correctness_only": "GRPO λ=0", "with_penalty_lam0.1": "GRPO λ=0.1",
         "with_penalty_lam0.25": "GRPO λ=0.25", "with_penalty": "GRPO λ=0.5", "with_penalty_nostd": "GRPO λ=0.5, no std",
         "opd": "OPD from 7B", "sft_traces": "SFT on 7B traces", "sft_traces_lr1e-5": "SFT on 7B traces, lr 1e-5"}
offset = {"opd": (-110, 26), "sft_traces": (-150, -34), "sft_traces_lr1e-5": (-60, -50), "correctness_only": (-78, 2),
          "base": (-62, -16), "with_penalty": (6, -10)}
arrow = {"opd", "sft_traces", "sft_traces_lr1e-5"}
fig, ax = plt.subplots(figsize=(6.4, 4.2))
fx, fy = [], []
for f in files:
    s = json.load(open(f))["summary"]; t = s["tag"]
    mk = "s" if t in ("opd", "sft_traces") else ("D" if t == "with_penalty_nostd" else "o")
    ax.scatter(s["mean_tokens"], s["accuracy"], marker=mk, s=60, zorder=3)
    ax.annotate(label.get(t, t), (s["mean_tokens"], s["accuracy"]), textcoords="offset points", xytext=offset.get(t, (6, 4)), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.6) if t in arrow else None)
    if t in ("correctness_only", "with_penalty_lam0.1", "with_penalty_lam0.25", "with_penalty"):
        fx.append(s["mean_tokens"]); fy.append(s["accuracy"])
pts = sorted(zip(fx, fy)); ax.plot([p[0] for p in pts], [p[1] for p in pts], "--", color="gray", lw=1, zorder=2, label="λ sweep (group-std GRPO)")
ax.set_xlabel("mean completion tokens (held-out, greedy)"); ax.set_ylabel("held-out accuracy (n=300)")
ax.set_title("GSM8K, Qwen2.5-1.5B-Instruct + LoRA: accuracy vs cost", fontsize=10)
ax.set_xlim(45, 330); ax.set_ylim(0.51, 0.74); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.savefig("frontier.png", dpi=150); print("frontier.png")
