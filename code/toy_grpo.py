"""Toy GRPO, fully printed. Same structure as TRL's GRPOTrainer, tiny enough to read every number.

Policy = bigram table theta[prev, next] (a real LLM conditions on the whole prefix; the maths is identical).
Two prompts: <q7> (correct answer "7") and <q5> (correct answer "5").
"""
import torch, torch.nn.functional as F, sys
torch.manual_seed(1); torch.set_printoptions(precision=3, sci_mode=False)
LAM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0      # length penalty weight (0 = run 1, >0 = run 2)
NUM_ITER = int(sys.argv[2]) if len(sys.argv) > 2 else 1     # gradient steps per batch of rollouts
USE_STD = (sys.argv[3] != "nostd") if len(sys.argv) > 3 else True
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
QUIET = len(sys.argv) > 5

vocab = ["<q7>", "<q5>", "7", "5", "8", "The", "answer", "is", "<eos>"]
V = len(vocab); ix = {w: i for i, w in enumerate(vocab)}
GOLD = {ix["<q7>"]: "7", ix["<q5>"]: "5"}
MAX_LEN = 5; G = 8; LR = 0.5

theta = torch.nn.Parameter(torch.zeros(V, V))
with torch.no_grad():                       # an "SFT prior": plausible but imperfect habits
    for q in ("<q7>", "<q5>"):
        theta[ix[q], ix["7"]] = 0.6; theta[ix[q], ix["5"]] = 0.6; theta[ix[q], ix["8"]] = 0.3; theta[ix[q], ix["The"]] = 0.6
    for d in ("7", "5", "8"):
        theta[ix[d], ix["<eos>"]] = 1.5
    theta[ix["The"], ix["answer"]] = 2.0; theta[ix["answer"], ix["is"]] = 2.0
    theta[ix["is"], ix["7"]] = 0.6; theta[ix["is"], ix["5"]] = 0.6; theta[ix["is"], ix["8"]] = 0.3
    theta[:, ix["<q7>"]] = -9; theta[:, ix["<q5>"]] = -9      # never emit prompt tokens
opt = torch.optim.SGD([theta], lr=LR)

def dist(prev, th=None):                   # pi(. | state); state summarised by prev token
    th = theta if th is None else th
    return F.softmax(th[prev], dim=0)

# ------------------------------------------------------------------ SAMPLING PHASE
@torch.no_grad()
def sample(prompt_tok):
    toks = [prompt_tok]
    for _ in range(MAX_LEN):
        a = torch.multinomial(dist(toks[-1]), 1).item()
        toks.append(a)
        if a == ix["<eos>"]: break
    return toks[1:]

def checker(prompt_tok, comp):             # the verifier: last digit token == gold digit?
    digits = [vocab[t] for t in comp if vocab[t] in ("7", "5", "8")]
    return 1.0 if digits and digits[-1] == GOLD[prompt_tok] else 0.0

def length_pen(comp):                      # run-2 extra reward
    return -LAM * (len(comp) / MAX_LEN)

# ------------------------------------------------------------------ TRAINING PHASE helpers
def token_logprobs(prompt_tok, comp, th=None):
    prev, out = prompt_tok, []
    for a in comp:
        out.append(torch.log(dist(prev, th)[a])); prev = a
    return torch.stack(out)                # one log-prob per completion token

def show_first_token_probs(label):
    for q in ("<q7>", "<q5>"):
        p = dist(ix[q]).detach()
        print(f"   {label}  P(first | {q}) : 7={p[ix['7']]:.3f}  5={p[ix['5']]:.3f}  8={p[ix['8']]:.3f}  The={p[ix['The']]:.3f}")

print(f"CONFIG: G={G}  lambda={LAM}  num_iterations={NUM_ITER}  std_normalise={USE_STD}  lr={LR}\n")
show_first_token_probs("init")

for step in range(STEPS):
    if not QUIET: print(f"\n{'='*30} STEP {step} {'='*30}")
    # ============================ SAMPLING PHASE (no gradients) ============================
    if not QUIET: print("--- SAMPLING PHASE: 2 prompts x G=8 completions, from the CURRENT weights ---")
    batch = []
    for q in ("<q7>", "<q5>"):
        comps = [sample(ix[q]) for _ in range(G)]
        rs = torch.tensor([checker(ix[q], c) + length_pen(c) for c in comps])
        mean, std = rs.mean(), rs.std(unbiased=False)
        adv = (rs - mean) / (std + 1e-4) if USE_STD else (rs - mean)
        if not QUIET: print(f"prompt {q}  (gold {GOLD[ix[q]]})")
        for i, (c, r, a) in enumerate(zip(comps, rs, adv)):
            txt = " ".join(vocab[t] for t in c)
            if not QUIET: print(f"   y{i}: {txt:<28} len={len(c)}  r={r.item():+.3f}  A={a.item():+.3f}")
        if not QUIET: print(f"   mean r={mean:.3f}  std r={std:.3f}  -> A = (r-mean){'/std' if USE_STD else ''}   (same A on every token of that completion)")
        batch.append((ix[q], comps, adv))
    # freeze a copy of the weights as pi_old (what the completions were sampled from)
    theta_old = theta.detach().clone()

    # ============================ TRAINING PHASE ============================
    for it in range(NUM_ITER):
        if not QUIET: print(f"--- TRAINING PHASE, iteration {it} (num_iterations={NUM_ITER}) ---")
        total_loss, n_tok, n_clipped = 0.0, 0, 0
        for q, comps, adv in batch:
            for i, (c, A) in enumerate(zip(comps, adv)):
                lp_new = token_logprobs(q, c)                      # log pi_theta  (current weights, has grad)
                lp_old = token_logprobs(q, c, theta_old).detach()  # log pi_old    (frozen)
                ratio = torch.exp(lp_new - lp_old)                 # rho_t, one per token
                unclipped = ratio * A
                clipped = torch.clamp(ratio, 0.8, 1.2) * A
                per_tok = -torch.min(unclipped, clipped)           # PPO/GRPO per-token loss
                total_loss = total_loss + per_tok.sum(); n_tok += len(c)
                n_clipped += int(((ratio > 1.2) | (ratio < 0.8)).sum())
                if (not QUIET) and it == 0 and i < 2 and q == ix["<q7>"]:           # print two completions in full
                    print(f"   y{i} ({' '.join(vocab[t] for t in c)}):  A={A:+.3f}")
                    for t, (lp, rt) in enumerate(zip(lp_new, ratio)):
                        print(f"      tok {t} '{vocab[c[t]]}'  log pi={lp.item():+.3f}  rho={rt.item():.3f}  loss_t = -(rho*A) = {per_tok[t].item():+.3f}")
        loss = total_loss / n_tok                                   # 'dapo': average over ALL tokens in the batch
        opt.zero_grad(); loss.backward()
        g7 = theta.grad[ix["<q7>"]]
        if not QUIET: print(f"   loss={loss.item():+.4f}   tokens in batch={n_tok}   clipped tokens={n_clipped}")
        if not QUIET: print(f"   grad on theta[<q7>, :]  7={g7[ix['7']]:+.4f}  5={g7[ix['5']]:+.4f}  8={g7[ix['8']]:+.4f}  The={g7[ix['The']]:+.4f}   (negative grad -> logit goes UP)")
        opt.step()
        if (not QUIET) or step % 10 == 9: show_first_token_probs(f"after step {step}.{it}")
