# %% [markdown]
# # Lecture 14 — Solved problems: the fireside chat's claims, made quantitative
#
# Offline, numpy + stdlib. These are small simulations of the *mechanisms* Andrew Ng and
# Diyi Yang argued about. All parameters are *assumptions*.
#
# 1. Quick-and-dirty vs eval-gated iteration: why teams plateau at "80% and bouncing"
# 2. Error analysis: choosing what to fix by counting failures
# 3. Verifiable vs judgment tasks: optimising against a noisy judge (Goodhart)
# 4. Sandboxing vs code review: incidents, coverage and the review bottleneck

# %%
import math, random, collections
import numpy as np
rng = np.random.default_rng(0); random.seed(0)

# %% [markdown]
# ## Problem 1 — Quick-and-dirty vs eval-gated iteration
# Each candidate change (prompt tweak, tool add/remove) has a true effect on accuracy drawn
# from N(μ, σ) that shrinks as you approach a ceiling: early changes help a lot, later ones
# are small and often negative. Two processes, 60 changes each:
# * **vibe check**: accept a change if it looks better on 8 hand-picked examples;
# * **eval-gated**: accept if a 400-example eval improves by more than its noise (one-sided
#   paired test, using a held-out dev set).
# Track true accuracy.

# %%
def true_effect(acc, r):
    head = 0.97 - acc                                  # headroom
    return r.normal(0.15 * head - 0.004, 0.02 + 0.1 * head)

def run(process, n_changes=60, seed=0):
    r = np.random.default_rng(seed); acc = 0.30; hist = []
    for _ in range(n_changes):
        d = true_effect(acc, r); new = float(np.clip(acc + d, 0, 0.97))
        if process == "vibe":
            ex = 8; seen_old = r.binomial(ex, acc); seen_new = r.binomial(ex, new)
            accept = seen_new >= seen_old            # ties accepted: "looks fine"
        else:
            n = 400; both = r.random(n)
            old_ok = both < acc; new_ok = both < new  # shared examples (paired)
            # run-to-run nondeterminism on both runs (a re-sampled outcome w.p. 0.1)
            for arr, p in ((old_ok, acc), (new_ok, new)):
                rs = r.random(n) < 0.1; arr[rs] = r.random(rs.sum()) < p
            diff = new_ok.astype(int) - old_ok.astype(int)
            se = diff.std(ddof=1) / math.sqrt(n) + 1e-9
            accept = diff.mean() / se > 1.64
        if accept: acc = new
        hist.append(acc)
    return np.array(hist)

finals = {p: [] for p in ["vibe", "eval-gated"]}
regress = {p: [] for p in finals}
for s in range(200):
    for p in finals:
        h = run(p, seed=s); finals[p].append(h[-1])
        regress[p].append(int((np.diff(h) < 0).sum()))
for p in finals:
    f = np.array(finals[p])
    print(f"{p:11s} final true acc: mean {f.mean():.3f}, 10th pct {np.percentile(f,10):.3f};  "
          f"accepted regressions per run: {np.mean(regress[p]):.1f}")
h_v, h_e = run("vibe", seed=1), run("eval-gated", seed=1)
print("trajectory (every 10 changes), vibe:      ", np.round(h_v[9::10], 2))
print("trajectory (every 10 changes), eval-gated:", np.round(h_e[9::10], 2))

# %% [markdown]
# **Reading the output.** The vibe check accepts ~16 regressions per run (small negative
# effects are invisible on 8 examples), so its accuracy wanders and plateaus below the
# ceiling (mean 0.94, and the seed-1 trajectory even slips from 0.88 to 0.86): the
# "improvements, regressions, improvements" Andrew describes `[02m]`. The eval-gated process
# accepts almost no regressions and reaches the 0.97 ceiling.
#
# I expected the vibe check to be competitive early, when changes are large. In this
# simulation it isn't: eval gating is ahead at every checkpoint. So the case for starting
# quick-and-dirty is **cost and speed**, not quality: the vibe check spends 8 examples per
# change, the gate 800 (old + new). *(my analysis)* A practical compromise: vibe-check to
# *generate* candidate changes quickly, and gate *merges* on a modest eval once the system
# is past the prototype.

# %% [markdown]
# ## Problem 2 — Error analysis: count before you fix
# An agent pipeline fails for one of five root causes. Fixing a cause takes a fixed effort
# and removes a fraction of its failures. Without error analysis, the team picks what to
# work on by intuition (here: uniformly at random, or biased toward the most "interesting"
# component). With error analysis, it labels 100 failed traces and fixes the biggest bucket.

# %%
causes = ["tool errors", "retrieval misses", "instruction following", "memory compaction", "planning"]
share = np.array([0.08, 0.41, 0.22, 0.06, 0.23])        # assumption: true share of failures
fail_rate = 0.30; fix_eff = 0.7
def gain(choice): return fail_rate * share[choice] * fix_eff
r = np.random.default_rng(2)
labels = r.choice(5, 100, p=share)
counts = collections.Counter(labels)
best = max(counts, key=counts.get)
print("labelled 100 failures:", {causes[k]: v for k, v in sorted(counts.items())})
print(f"error analysis picks '{causes[best]}': accuracy +{100*gain(best):.1f} pts")
print(f"random pick (expected): +{100*np.mean([gain(i) for i in range(5)]):.1f} pts")
interesting = 3                                           # "memory is the cool problem"
print(f"pick the 'interesting' component ({causes[interesting]}): +{100*gain(interesting):.1f} pts")
# how many labels are enough to find the top bucket reliably?
for n in [10, 20, 50, 100]:
    hits = 0
    for _ in range(2000):
        c = np.bincount(r.choice(5, n, p=share), minlength=5); hits += int(np.argmax(c) == 1)
    print(f"  {n:3d} labelled failures -> top cause identified {hits/2000:.0%} of the time")

# %% [markdown]
# **Takeaway.** Error analysis turns a ~4-point expected gain (random) or ~1-point gain
# (fixing the fashionable component) into ~9 points, and you don't need many labels: ~20
# failures already identify the top bucket most of the time. This is Andrew's "don't spend
# three months on tools when the problem is elsewhere" `[06m]` in numbers. *(my analysis)*
# The hard part in practice is the **taxonomy**: if your buckets are wrong, counting them
# precisely doesn't help. Lecture 15's AutoLibra is about inducing those buckets.

# %% [markdown]
# ## Problem 3 — Verifiable vs judgment tasks: optimising against a noisy judge
# For each prompt, sample n candidate outputs and pick the one the grader scores highest
# (best-of-n, the simplest form of optimisation pressure). True quality q ~ N(0,1). The
# grader sees q + bias + noise:
# * **verifiable** (tests): grader = q + small noise;
# * **judgment** (LLM/rubric judge): grader = ρ·q + √(1−ρ²)·ε, where ε includes things the
#   judge likes but users don't (length, style). We also add an exploitable feature: a
#   fraction of candidates are "polished but wrong" and get a judge bonus.

# %%
def best_of_n(n, kind, rho=0.6, bonus=1.5, penalty=1.0, trials=4000, seed=3):
    r = np.random.default_rng(seed); out = []
    for _ in range(trials):
        q = r.normal(0, 1, n)
        if kind == "verifiable":
            g = q + r.normal(0, 0.2, n)
        else:
            polished = r.random(n) < 0.15
            g = rho * q + math.sqrt(1 - rho**2) * r.normal(0, 1, n) + bonus * polished
            q = q - penalty * polished                         # polished-but-wrong is worse for users
        out.append(q[np.argmax(g)])
    return np.mean(out)
print("   n    verifiable   judge ρ=0.6, mild exploit   judge ρ=0.6, strong exploit")
for n in [1, 4, 16, 64, 256]:
    print(f"{n:4d}      {best_of_n(n,'verifiable'):+.2f}               {best_of_n(n,'judge'):+.2f}"
          f"                        {best_of_n(n,'judge',bonus=2.5,penalty=1.5):+.2f}")

# %% [markdown]
# **Takeaway.** With a verifiable grader, more optimisation pressure keeps paying (+2.8 SD
# at n=256). With a judge that only partly tracks quality and has a mild exploitable
# preference, gains are a fraction of that. With a **strong** exploit, best-of-n is
# *worse than no selection* over the whole range: the optimiser preferentially finds
# polished-but-wrong outputs (Goodhart). At very large n it partly recovers, because it then
# selects the best *within* the polished group; I didn't expect that non-monotonicity, and
# it's a reminder that "more pressure → worse" is not a law, just a common regime.
# This is the mechanism behind Andrew's "judgment tasks are a huge struggle" `[18m]`: the
# optimiser finds the judge's blind spots. *(my analysis)* Mitigations later in the course:
# judge ensembles, length control, calibrating the judge on human labels (Lecture 15).

# %% [markdown]
# ## Problem 4 — Sandboxing vs code review
# An agent produces N changes a week. Each change is harmful with probability h; harmful
# changes are of two kinds: **out-of-scope actions** (touching files/systems outside the
# project, deleting data) and **in-scope bugs** (security holes, logic errors in the code
# itself). Compare policies:
# * human review of every change (catches 70% of in-scope, 90% of out-of-scope; costs
#   minutes proportional to diff size);
# * deterministic sandbox (blocks 100% of out-of-scope actions, 0% of in-scope bugs);
# * sandbox + tests (tests catch 50% of in-scope bugs);
# * sandbox + tests + human review of only high-risk diffs (e.g. auth, payments: 15% of
#   changes but 50% of in-scope security bugs).

# %%
N, h = 400, 0.03
frac_out = 0.35                               # assumption: share of harms that are out-of-scope
lines_agent, lines_human = 120, 25            # agent diffs ~5× longer (Diyi's point `[40m]`)
review_min_per_line = 0.15
def policy(name):
    harmful = N * h; out = harmful * frac_out; ins = harmful * (1 - frac_out)
    if name == "review all":
        missed = out * 0.1 + ins * 0.3; minutes = N * lines_agent * review_min_per_line
    elif name == "sandbox only":
        missed = ins; minutes = 0
    elif name == "sandbox + tests":
        missed = ins * 0.5; minutes = 0
    elif name == "sandbox + tests + risky review":
        risky_ins = ins * 0.5
        missed = (ins - risky_ins) * 0.5 + risky_ins * 0.5 * 0.3   # tests then review on risky ones
        minutes = 0.15 * N * lines_agent * review_min_per_line
    return missed, minutes / 60
print(f"{'policy':32s} harmful changes shipped/week   review hours/week")
for p in ["review all", "sandbox only", "sandbox + tests", "sandbox + tests + risky review"]:
    m, hrs = policy(p); print(f"{p:32s}          {m:5.2f}                  {hrs:6.1f}")
print(f"\nreview hours if agent diffs were human-sized ({lines_human} lines): "
      f"{N * lines_human * review_min_per_line / 60:.0f} h/week vs {N * lines_agent * review_min_per_line / 60:.0f}")

# %% [markdown]
# **Takeaways.**
# * Reviewing everything is the safest single policy but costs ~120 reviewer-hours a week:
#   the bottleneck Andrew describes `[40m]`.
# * A sandbox alone removes all out-of-scope harms for free but ships every in-scope bug:
#   it bounds damage, not correctness (his own back-door incident `[36m]` is in-scope).
# * Layering sandbox + tests + **targeted** human review gets close to full review's safety
#   at a fraction of the hours. That's the middle ground the two speakers converge on.
# * If agents wrote human-sized diffs, full review would cost a fifth as much: Diyi's
#   "reviewable code as an optimisation objective" `[42m]` is a real lever.
