# %% [markdown]
# # Lecture 19 — Solved problems: when to interrupt, what to believe, what to predict
#
# Offline, numpy + stdlib. Users and agents are **simulated**; all parameters are
# *assumptions* chosen to illustrate mechanisms from the lecture.
#
# 1. The mixed-initiative interrupt rule, its threshold, and the cost of miscalibration
# 2. State-aware interruption: focus vs stuck
# 3. Scoring timing when the ground truth is fuzzy
# 4. Next action prediction: per-user predictability and confidence filtering
# 5. Keeping a user model fresh: fixed window vs decay
# 6. Goodhart on acceptance rate: what an acceptance-maximising gate learns

# %%
import math, random, collections
import numpy as np
rng = np.random.default_rng(0); random.seed(0)
sig = lambda x: 1 / (1 + np.exp(-x))

# %% [markdown]
# ## Problem 1 — The interrupt rule
# EU(interrupt) = P·B − (1−P)·C_FP and EU(stay quiet) = −P·C_miss. (a) Derive the
# threshold P*. (b) With B = 3, C_FP = 2, C_miss = 1, simulate 10,000 moments where the
# true probability that a suggestion helps is p. The agent sees an estimate p̂: calibrated,
# overconfident (p̂ = sig(2·logit p + 1)), or underconfident (p̂ = sig(0.5·logit p − 0.5)).
# Compare realised utility per moment and interruptions per 100 moments.

# %%
B, CFP, CMISS = 3.0, 2.0, 1.0
p_star = CFP / (B + CFP + CMISS)
print(f"(a) interrupt iff P > C_FP / (B + C_FP + C_miss) = {p_star:.3f}")
N = 10_000
p = rng.beta(1.2, 3.0, N)                      # most moments: help unlikely to be wanted
helps = rng.random(N) < p
logit = lambda x: np.log(x / (1 - x))
estimates = {"calibrated": p,
             "overconfident": sig(2 * logit(p) + 1),
             "underconfident": sig(0.5 * logit(p) - 0.5)}
def utility(interrupt):
    return np.where(interrupt, np.where(helps, B, -CFP), np.where(helps, -CMISS, 0)).mean()
print(f"never interrupt: utility {utility(np.zeros(N, bool)):+.3f}")
print(f"always interrupt: utility {utility(np.ones(N, bool)):+.3f}")
for name, ph in estimates.items():
    act = ph > p_star
    print(f"{name:15s}: interrupts {100*act.mean():5.1f}/100, utility {utility(act):+.3f}")

# %% [markdown]
# **Answer.** (a) Interrupt when P·B − (1−P)·C_FP > −P·C_miss, i.e. P > C_FP/(B + C_FP +
# C_miss) = 1/3 here. (b) The calibrated agent gets the best utility (+0.094/moment). The
# overconfident one interrupts more (41 vs 37 per 100) and the underconfident one less
# (27), costing 5% and 13% of the utility respectively. The penalty is modest here because
# most moments are far from the threshold; it grows when many estimates sit near P*.
# Note both trivial policies are *negative*: never interrupting forfeits helpful moments,
# always interrupting drowns the user. Asking an LLM user model for P
# [24m] only works if its confidences are calibrated — something the lecture asserted
# ("conservative") rather than showed. Recalibrate on logged accept/reject data
# (e.g. isotonic regression) before trusting the threshold.

# %% [markdown]
# ## Problem 2 — State-aware interruption
# The cost of a false positive depends on the user's state: in **focus** C_FP = 5, when
# **stuck** C_FP = 0.5, otherwise 2. The benefit is larger when stuck (B = 5) than otherwise
# (B = 2). The agent's state detector is right with probability a. Compare a fixed
# threshold (computed from average costs) with a state-aware threshold, for a = 0.6, 0.8, 0.95.

# %%
N = 20_000
state = rng.choice(["focus", "stuck", "other"], N, p=[0.35, 0.15, 0.50])
Bs = {"focus": 2, "stuck": 5, "other": 2}; Cs = {"focus": 5, "stuck": 0.5, "other": 2}
pp = np.clip(rng.beta(1.5, 3, N) + 0.25 * (state == "stuck"), 0, 1)
help_ = rng.random(N) < pp
def realised(act):
    b = np.array([Bs[s] for s in state]); c = np.array([Cs[s] for s in state])
    return np.where(act, np.where(help_, b, -c), np.where(help_, -CMISS, 0)).mean()
Bavg = np.mean([Bs[s] for s in state]); Cavg = np.mean([Cs[s] for s in state])
fixed = pp > Cavg / (Bavg + Cavg + CMISS)
print(f"fixed threshold {Cavg/(Bavg+Cavg+CMISS):.2f}: utility {realised(fixed):+.3f}")
for a in [0.6, 0.8, 0.95]:
    r = np.random.default_rng(int(a * 100))
    detected = np.where(r.random(N) < a, state, r.choice(["focus", "stuck", "other"], N))
    thr = np.array([Cs[s] / (Bs[s] + Cs[s] + CMISS) for s in detected])
    print(f"state-aware, detector accuracy {a:.2f}: utility {realised(pp > thr):+.3f}")
oracle_thr = np.array([Cs[s] / (Bs[s] + Cs[s] + CMISS) for s in state])
print(f"state-aware, perfect detector:      utility {realised(pp > oracle_thr):+.3f}")

# %% [markdown]
# **Answer.** A state-aware gate only pays off with a good detector. At 60% detector
# accuracy it is *worse* than the fixed threshold (+0.115 vs +0.151), because misreading
# "focus" as "stuck" triggers costly interruptions; at 80% it wins (+0.206), and at 95% it
# nearly doubles the fixed gate (+0.277, perfect detector +0.293). This is the formal version of the lecture's "if it's urgent I
# won't mind being interrupted while writing" [44m] and of Coco's workflow analysis
# ("focused" vs "stuck") [52m]. Note the detector itself is another inference about the
# user — another privacy-sensitive proposition.

# %% [markdown]
# ## Problem 3 — Scoring timing with fuzzy ground truth
# Ground truth "needs help" moments come from a proxy: the user opening an AI tool (Tang et
# al.). Real need starts earlier: the user is stuck for a few minutes before opening it.
# An agent that fires at the *start* of being stuck is genuinely better but is scored
# against the proxy time. How do precision/recall change with the matching tolerance?

# %%
def simulate_sessions(n=400, r=np.random.default_rng(3)):
    truth, early_agent, late_agent = [], [], []
    for _ in range(n):
        t_stuck = r.uniform(5, 50)
        t_open = t_stuck + r.uniform(1, 6)            # proxy label: opens AI tool later
        truth.append(t_open)
        early_agent.append(t_stuck + r.normal(0.5, 0.5))   # helps soon after getting stuck
        late_agent.append(t_open + r.normal(0, 0.5))       # mimics the proxy
    return np.array(truth), np.array(early_agent), np.array(late_agent)
truth, early, late = simulate_sessions()
for tol in [0.5, 1, 3, 6]:
    pe = np.mean(np.abs(early - truth) <= tol); pl = np.mean(np.abs(late - truth) <= tol)
    pe_one = np.mean((truth - early >= 0) & (truth - early <= tol + 6))
    print(f"tolerance ±{tol:>3} min: early agent hit {pe:.2f}, late (proxy-mimicking) agent hit {pl:.2f}")
print(f"early agent, asymmetric window (up to 6+tol min BEFORE the proxy, tol=1): {np.mean((truth-early>=-1)&(truth-early<=7)):.2f}")

# %% [markdown]
# **Answer.** With a tight symmetric tolerance the proxy-mimicking agent wins (it fires
# when users open the tool), while the agent that helps *earlier* — the one users would
# actually prefer — scores worse. Only a wide or asymmetric window credits early help.
# Evaluation choices here decide which behaviour you train. The lecturer acknowledged the
# fuzzy boundary [50m]; the fix is to collect *ratings of interruptions at the moment*
# (experience sampling) for a subset, and to report results across tolerances.

# %% [markdown]
# ## Problem 4 — Next action prediction: predictability and confidence filtering
# Each user's actions follow a first-order Markov chain over 30 actions; users differ in
# how peaked their transitions are (habitual vs varied). A predictor estimates
# transitions from the user's first 3 weeks and predicts the most likely next action in
# week 4. (a) Accuracy vs user entropy. (b) Filtering to confident predictions: accuracy
# vs coverage (cf. LongNAP's 17.1% → 26% when filtering).

# %%
A = 30
def make_user(conc, r):
    return np.array([r.dirichlet(np.full(A, conc)) for _ in range(A)])
def simulate(P, steps, r, start=0):
    seq = [start]
    for _ in range(steps - 1): seq.append(r.choice(A, p=P[seq[-1]]))
    return seq
r = np.random.default_rng(4)
rows = []
for u in range(20):
    conc = [0.05, 0.2, 0.5, 2.0][u % 4]
    P = make_user(conc, r)
    seq = simulate(P, 4000, r)
    train, test = seq[:3000], seq[3000:]
    C = np.ones((A, A)) * 0.1
    for a, b in zip(train, train[1:]): C[a, b] += 1
    Phat = C / C.sum(1, keepdims=True)
    preds = [(Phat[a].argmax(), Phat[a].max(), b) for a, b in zip(test, test[1:])]
    ent = -np.mean([np.sum(P[i] * np.log(P[i] + 1e-12)) for i in range(A)])
    acc = np.mean([p_ == b for p_, _, b in preds])
    rows.append((conc, ent, acc, preds))
for conc in [0.05, 0.2, 0.5, 2.0]:
    sel = [x for x in rows if x[0] == conc]
    print(f"concentration {conc:4}: mean entropy {np.mean([x[1] for x in sel]):.2f} nats, top-1 accuracy {np.mean([x[2] for x in sel]):.2f}")
allp = [pr for x in rows for pr in x[3]]
conf = np.array([c for _, c, _ in allp]); hit = np.array([p_ == b for p_, _, b in allp])
for q in [0.0, 0.5, 0.8, 0.95]:
    thr = np.quantile(conf, q)
    m = conf >= thr
    print(f"keep top {100*(1-q):5.1f}% most confident: accuracy {hit[m].mean():.2f}")

# %% [markdown]
# **Answer.** (a) Habitual users (low entropy) are very predictable; varied users get 0.09 top-1
# accuracy, about three times chance (1/30) but useless for acting on — the lecture's "some people are very predictable" [36m],
# which means average NAP accuracy says little about any one user. (b) Confidence
# filtering trades coverage for accuracy, the same shape as LongNAP's 17% → 26%. For a
# proactive agent this is the right trade: act only on confident predictions, stay
# quiet otherwise. *Caveat:* real behaviour isn't first-order Markov and drifts (Problem 5).

# %% [markdown]
# ## Problem 5 — Keeping a user model fresh
# A preference (e.g. "prefers morning meetings") flips at day 40. Observations arrive
# daily with 70% reliability. Compare belief tracking with (a) all history, (b) a fixed
# 14-day window (GUM's "last two or three weeks" [28m]), (c) exponential decay with
# half-life 7 days. Measure days of wrong belief after the flip and false flips before it.

# %%
def track(method, r, days=100, flip=40, rel=0.7):
    truth = np.array([1 if d < flip else 0 for d in range(days)])
    obs = np.where(r.random(days) < rel, truth, 1 - truth)
    belief = []
    for d in range(days):
        h = obs[: d + 1]
        if method == "all": est = h.mean()
        elif method == "window14": est = h[-14:].mean()
        else:
            w = 0.5 ** (np.arange(d, -1, -1) / 7.0); est = (w * h).sum() / w.sum()
        belief.append(est > 0.5)
    belief = np.array(belief)
    wrong_after = (belief[flip:] != truth[flip:].astype(bool)).sum()
    wrong_before = (belief[5:flip] != truth[5:flip].astype(bool)).sum()
    return wrong_after, wrong_before
for m in ["all", "window14", "decay7"]:
    res = np.array([track(m, np.random.default_rng(s)) for s in range(300)])
    print(f"{m:9s}: wrong days after flip {res[:,0].mean():5.1f}, wrong days before flip {res[:,1].mean():4.1f}")

# %% [markdown]
# **Answer.** All-history belief takes a long time to notice the change; window and decay
# adapt within days but occasionally flip on noise before the change. The window is a
# blunt tool: a stable, rarely observed preference (e.g. dietary restriction) falls out of
# a 14-day window entirely. Better: keep per-proposition evidence with timestamps, decay
# rates by proposition type, and ask the user when evidence conflicts — Horvitz's
# "dialog to resolve key uncertainties".

# %% [markdown]
# ## Problem 6 — Goodhart on acceptance rate
# Suggestions have a value v (to the user) and an acceptance probability. Trivial
# suggestions ("save your file") are accepted often but worth little; ambitious ones
# ("draft the reply to your advisor") are worth a lot but accepted less often. Compare a
# gate that maximises acceptance rate with one that maximises expected value, given a
# budget of 5 suggestions per day out of 40 candidates.

# %%
r = np.random.default_rng(6)
days, K, budget = 200, 40, 5
acc_gate, val_gate = [], []
for _ in range(days):
    ambition = r.random(K)
    value = 0.2 + 4.0 * ambition ** 2
    p_accept = np.clip(0.9 - 0.6 * ambition + r.normal(0, 0.05, K), 0.05, 0.95)
    a_idx = np.argsort(-p_accept)[:budget]
    v_idx = np.argsort(-(p_accept * value))[:budget]
    acc_gate.append((p_accept[a_idx].mean(), (p_accept[a_idx] * value[a_idx]).sum()))
    val_gate.append((p_accept[v_idx].mean(), (p_accept[v_idx] * value[v_idx]).sum()))
acc_gate, val_gate = np.array(acc_gate), np.array(val_gate)
print(f"acceptance-maximising gate: acceptance {acc_gate[:,0].mean():.2f}, value/day {acc_gate[:,1].mean():.2f}")
print(f"value-maximising gate:      acceptance {val_gate[:,0].mean():.2f}, value/day {val_gate[:,1].mean():.2f}")

# %% [markdown]
# **Answer.** The acceptance-maximising gate looks better on the metric ProactiveAgent
# optimises (max E[accept]) but delivers far less value: it learns to suggest trivial
# things. A platform could also prefer suggestions that drive engagement or purchases —
# the lecture's "whose agent is it?" [60m]. Measure value (time saved, task completion,
# delayed user ratings), not just acceptance; and log what the gate *didn't* suggest.
