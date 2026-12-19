# %% [markdown]
# # Lecture 16 — Solved problems: building and trusting a SWE-bench-style benchmark
#
# Offline, numpy + stdlib. Repos, tests and agents are **simulated**; every parameter is an
# *assumption* chosen to illustrate a mechanism, not a measured SWE-bench statistic.
#
# 1. The mining funnel: why 10,000 tasks became ~2,300
# 2. Flaky tests: how much noise F2P/P2P grading adds, and what reruns buy
# 3. Test adequacy: valid alternative fixes rejected, wrong fixes accepted
# 4. Retrieval: oracle vs BM25-style retrieval under a context budget
# 5. Contamination: a naive temporal split vs a difficulty-stratified one
# 6. Harness vs model: why leaderboard gains over time are confounded
# 7. Saturation: how many tasks still separate two strong agents?

# %%
import math, random, collections
import numpy as np
rng = np.random.default_rng(0); random.seed(0)
sig = lambda x: 1 / (1 + np.exp(-x))

# %% [markdown]
# ## Problem 1 — The mining funnel
# A pipeline keeps a merged PR only if it (a) links an issue, (b) changes test files,
# (c) has ≥1 F2P test after running before/after, (d) builds in a reproducible env, and
# (e) has no flaky F2P test across 3 reruns. Stage pass rates are *assumptions*.
# How many merged PRs do you need for 2,300 tasks? For 10,000? Which stage is the best
# place to invest engineering?

# %%
stages = [("links an issue", 0.30), ("touches tests", 0.45), ("has F2P test", 0.60),
          ("env builds", 0.55), ("F2P stable over 3 runs", 0.85)]
n = 100_000
alive = n
print(f"{'stage':26s} {'kept':>8s} {'cum':>8s}")
for name, p in stages:
    alive = rng.binomial(alive, p)
    print(f"{name:26s} {p:8.2f} {alive:8d}")
y = math.prod(p for _, p in stages)
print(f"\nexpected yield = {y:.4f} -> PRs for 2,300 tasks: {2300/y:,.0f}; for 10,000: {10000/y:,.0f}")
for i, (name, p) in enumerate(stages):
    better = y / p * min(1.0, p + 0.15)
    print(f"  +15pt on '{name}': yield {y:.4f} -> {better:.4f} (x{better/y:.2f})")

# %% [markdown]
# **Answer.** The yield is the *product* of stage rates (~3.8%), so ~60k merged PRs give
# 2,300 tasks and ~260k are needed for 10,000. The popular repos with good tests are a
# limited pool, so you can't just "mine more". A fixed +15pt improvement helps most on the
# *lowest* stage (issue linking, ×1.5) — but that stage is set by maintainers' habits, not
# by your engineering. The stage you can engineer is "env builds" (×1.27), which matches
# the speakers' account that 3–4 months went into environments [16m–28m].
# *Caveat:* real stages are correlated (repos with good tests also link issues), so the
# product understates yield in good repos and overstates it in bad ones.

# %% [markdown]
# ## Problem 2 — Flaky tests
# Each task has some F2P/P2P tests; a fraction of tasks contain one flaky test that fails
# with probability q on any run, independent of the patch. A correct patch "resolves" only
# if all tests pass. Measure the resolve rate of a *perfect* agent and a 50% agent under
# 1 run, and under "rerun failures up to r times, pass if any rerun passes".

# %%
T = 500
flaky_frac, q = 0.08, 0.30          # assumptions
flaky = rng.random(T) < flaky_frac
def measured(true_solved, reruns, rng):
    res = np.zeros(T, bool)
    for t in range(T):
        if not true_solved[t]: continue
        for _ in range(reruns + 1):
            if not (flaky[t] and rng.random() < q):
                res[t] = True; break
    return res.mean()
perfect = np.ones(T, bool); half = rng.random(T) < 0.5
for r in [0, 1, 2]:
    print(f"reruns={r}: perfect agent {measured(perfect, r, np.random.default_rng(r)):.3f}, "
          f"50% agent {measured(half, r, np.random.default_rng(10+r)):.3f} (true {half.mean():.3f})")

# %% [markdown]
# **Answer.** With 8% flaky tasks failing 30% of the time, a perfect agent scores ~0.98 —
# the ceiling is below 100% and the loss is proportional to how many tasks the agent
# solves, so it hurts strong agents more in absolute points. Reruns of failures mostly
# remove it (q² ≈ 0.09 residual). **But** "pass if any rerun passes" is only safe when the
# flakiness is independent of the patch. If an agent's patch *introduces* nondeterminism,
# the same policy rewards it. The benchmark's real fix was to drop flaky tasks at
# construction time (Problem 1's last stage), which is why that stage exists.

# %% [markdown]
# ## Problem 3 — Test adequacy
# The F2P tests were written for the *gold* patch. Model each task's tests by two numbers:
# `spec` = probability that a **valid alternative fix** passes (tests check implementation
# details, e.g. an exact error message), and `strength` = probability a **plausible wrong
# fix** is caught. An agent produces: gold-like fix (p_g), valid alternative (p_a), wrong
# fix (p_w), nothing (rest). Compare measured vs true resolve rate for two agents.

# %%
T = 2000
spec = np.clip(rng.beta(6, 2, T), 0, 1)        # assumption: most tests accept alternatives
strength = np.clip(rng.beta(5, 2, T), 0, 1)    # assumption: most tests catch wrong fixes
def run(p_g, p_a, p_w, rng):
    u = rng.random(T)
    kind = np.where(u < p_g, "g", np.where(u < p_g + p_a, "a", np.where(u < p_g + p_a + p_w, "w", "n")))
    passed = ((kind == "g") |
              ((kind == "a") & (rng.random(T) < spec)) |
              ((kind == "w") & (rng.random(T) >= strength)))
    true = (kind == "g") | (kind == "a")
    return true.mean(), passed.mean(), ((kind == "a") & ~passed).mean(), ((kind == "w") & passed).mean()
for name, ps in [("A: mimics human style", (0.45, 0.10, 0.30)),
                 ("B: creative, different fixes", (0.20, 0.40, 0.15))]:
    tr, ms, fn, fp = run(*ps, np.random.default_rng(3))
    print(f"{name:30s} true {tr:.3f}  measured {ms:.3f}  valid-but-rejected {fn:.3f}  wrong-but-accepted {fp:.3f}")

# %% [markdown]
# **Answer.** The ranking flips. B truly solves more tasks (0.60 vs 0.55) but *measures*
# lower (0.55 vs 0.61): 10% of tasks are valid-but-rejected for B, because tests over-fit
# to the gold implementation, while 9% of A's wrong attempts sneak through weak tests. So F2P-only grading rewards **imitating the original developer** and
# **trying something on everything**. This is the mechanism behind the Verified screening
# ("tests check details the issue doesn't specify") and later audits. Nothing in the
# lecture quantifies this for real SWE-bench; the numbers here are illustrative.

# %% [markdown]
# ## Problem 4 — Retrieval under a context budget
# A repo has 400 files; the gold patch touches 1–3 of them. A BM25-like retriever ranks
# the gold files with noise; the model sees the top-k files. Solve probability is
# p_solve = 0.35 × (fraction of gold files in context) × (context-dilution factor
# 1/(1 + k/20)) — an *assumption* that more irrelevant context hurts. Compare oracle
# retrieval with BM25 at k = 1, 3, 5, 10, 27.

# %%
T, F = 1000, 400
n_gold = rng.integers(1, 4, T)
def bm25_recall(k, rng):
    rec = []
    for t in range(T):
        scores = rng.normal(0, 1, F)
        gold_idx = np.arange(n_gold[t])
        scores[gold_idx] += 2.2                  # assumption: gold files are moderately findable
        top = np.argsort(-scores)[:k]
        rec.append(np.isin(gold_idx, top).mean())
    return np.array(rec)
dil = lambda k: 1 / (1 + k / 20)
print(f"oracle (k = #gold files): solve {np.mean(0.35 * 1.0 * dil(n_gold)):.3f}")
for k in [1, 3, 5, 10, 27]:
    rec = bm25_recall(k, np.random.default_rng(k))
    print(f"BM25 k={k:2d}: mean recall {rec.mean():.2f}, all-gold-retrieved {np.mean(rec==1):.2f}, "
          f"solve {np.mean(0.35 * rec * dil(k)):.3f}")

# %% [markdown]
# **Answer.** Recall rises with k (0.20 → 0.77), but the solve rate peaks around k=10
# (0.133) and falls at k=27 (0.115),
# because context dilution starts to dominate. Oracle retrieval (0.319) beats every BM25 setting by more than 2×:
# it removes both the search problem and the dilution. That is why the paper's oracle
# experiments convinced reviewers the task was *hard even when you know where to look*
# [14m], and also why oracle numbers must never be compared to real agents — the oracle
# leaks the answer's location. Agents (SWE-agent onward) replaced fixed retrieval with
# interactive search, trading context dilution for steps.

# %% [markdown]
# ## Problem 5 — Contamination: naive vs stratified temporal split
# A common check: compare scores on tasks created before vs after the model's training
# cutoff. Simulate a model with a memorisation bonus `m` on pre-cutoff tasks **and** a
# drift where post-cutoff tasks are harder (newer issues in maturing repos). Does the naive
# gap recover m? Does stratifying by a difficulty proxy (e.g. gold patch size) help?

# %%
T = 3000
pre = rng.random(T) < 0.7
# difficulty proxy: patch size bucket 0..3; post-cutoff tasks skew harder (assumption)
bucket = np.where(pre, rng.choice(4, T, p=[.35, .3, .2, .15]), rng.choice(4, T, p=[.15, .25, .3, .3]))
base = np.array([0.70, 0.50, 0.30, 0.15])[bucket]
for m in [0.0, 0.08]:
    p = np.clip(base + m * pre, 0, 1)
    solved = rng.random(T) < p
    naive = solved[pre].mean() - solved[~pre].mean()
    strat = np.mean([solved[pre & (bucket == b)].mean() - solved[~pre & (bucket == b)].mean() for b in range(4)])
    print(f"true memorisation bonus {m:.2f}: naive gap {naive:+.3f}, stratified gap {strat:+.3f}")

# %% [markdown]
# **Answer.** With **no** memorisation at all, the naive split shows a ~+0.12 "contamination"
# gap — it's pure difficulty drift. With a real 0.08 bonus the naive gap overstates it.
# Stratifying by difficulty recovers the true bonus within noise. The opposite error is
# also possible: if newer tasks were *easier*, the naive split would hide memorisation.
# A post-cutoff score that matches the pre-cutoff score is not proof of cleanliness, and
# the proxy (patch size) only controls the difficulty you can observe.

# %% [markdown]
# ## Problem 6 — Harness vs model
# Score = sigmoid(capability + harness_bonus(capability)). A heavy harness with guardrails
# helps weak models a lot and constrains strong ones slightly; a light bash-only harness
# does the reverse (*assumption*, matching the speakers' story that harnesses got lighter
# [40m–44m]). Leaderboard entries mix model years and harnesses. How much of the "progress"
# between a 2024 and a 2026 entry is model vs harness?

# %%
def score(cap, harness):
    bonus = {"rag": -1.5, "heavy": 1.2 - 0.25 * cap, "light": -0.6 + 0.35 * cap}[harness]
    return sig(cap + bonus - 2.0)
caps = {"2023 model": 0.0, "2024 model": 1.5, "2026 model": 3.5}
print(f"{'':12s}" + "".join(f"{h:>8s}" for h in ["rag", "heavy", "light"]))
for name, c in caps.items():
    print(f"{name:12s}" + "".join(f"{score(c, h):8.3f}" for h in ["rag", "heavy", "light"]))
e24, e26 = score(1.5, "heavy"), score(3.5, "light")
print(f"\nleaderboard: 2024 model+heavy {e24:.3f} -> 2026 model+light {e26:.3f} (gain {e26-e24:+.3f})")
print(f"  model-only gain, heavy harness held fixed: {score(3.5,'heavy')-e24:+.3f}")
print(f"  model-only gain, light harness held fixed: {e26-score(1.5,'light'):+.3f}")

# %% [markdown]
# **Answer.** The best harness depends on the model (heavy wins for the 2024 model, light
# wins for the 2026 model), so "the model's gain" has no single answer: holding the heavy
# harness fixed attributes less of the leaderboard gain to the model than holding the
# light harness fixed (+0.28 vs +0.53 — the latter is *larger* than the +0.31 headline
# gain, because the 2024 model was badly served by the light harness). The leaderboard's headline gain is the *sum* of a model change and a
# harness change, so historical SWE-bench curves can't be read as model progress alone.
# Fix: report each model on a fixed reference harness (mini-SWE-agent's bash-only setup is
# one attempt at this) *and* on its best harness.

# %% [markdown]
# ## Problem 7 — Saturation
# Two strong agents score ~0.78 and ~0.81 on a 500-task set. Simulate per-task solve
# probabilities from a mix of "easy" tasks (both nearly always solve), "impossible/broken"
# tasks (neither can solve, e.g. bad tests), and a contested middle. How many tasks are
# actually informative, and what is the paired 95% CI on the gap?

# %%
T = 500
kind = rng.choice(["easy", "broken", "mid"], T, p=[0.68, 0.12, 0.20])
pA = np.where(kind == "easy", 0.97, np.where(kind == "broken", 0.0, 0.45))
pB = np.where(kind == "easy", 0.97, np.where(kind == "broken", 0.0, 0.60))
diffs = []
r = np.random.default_rng(7)
for _ in range(2000):
    a = r.random(T) < pA; b = r.random(T) < pB
    diffs.append(b.mean() - a.mean())
a = rng.random(T) < pA; b = rng.random(T) < pB
d = b.astype(int) - a.astype(int)
se = d.std(ddof=1) / math.sqrt(T)
print(f"one run: A {a.mean():.3f}  B {b.mean():.3f}  gap {d.mean():+.3f}  paired 95% CI ±{1.96*se:.3f}")
print(f"tasks where A and B disagree: {(d!=0).sum()} of {T}; 'mid' tasks: {(kind=='mid').sum()}")
print(f"P(observed gap <= 0 over reruns) = {np.mean(np.array(diffs) <= 0):.3f}")

# %% [markdown]
# **Answer.** The true gap is 3 points (0.20 × 0.15), carried entirely by the 96 "mid"
# tasks. In one run the observed gap was only +1.2 points with a paired CI of ±3.0, i.e.
# not significant, resting on 60 disagreeing tasks; across reruns the better agent looks
# no better or worse 4.5% of the time. The 12% "broken" tasks cap everyone below ~0.88.
# This is the saturation pattern that preceded OpenAI's 2026 decision to stop reporting
# SWE-bench Verified: near the top, the benchmark measures its own defects and a handful of
# tasks. *(Parameters are mine; I did not reproduce OpenAI's audit.)*
