# %% [markdown]
# # Lecture 13 — Solved problems: measuring agents without fooling yourself
#
# Offline, numpy + stdlib. Models and benchmarks are simulated with item response theory
# (IRT) or simple success probabilities. Parameters are *assumptions* chosen to show a
# mechanism.
#
# 1. Static accuracy vs Elo/Bradley–Terry: pool dependence and non-transitivity
# 2. Discriminative benchmarks: item difficulty, saturation and Fisher information
# 3. tinyBenchmarks: estimating a big benchmark from 100 items
# 4. Protocol matters: turn caps and cost budgets flip rankings
# 5. Transparent reporting: error bars and paired comparisons for "70% vs 67%"
# 6. Honest reporting: best-of-n runs and adaptive test-set reuse
# 7. ABC checks: null agents and mutation testing of verifiers

# %%
import math, random, itertools, collections
import numpy as np
rng = np.random.default_rng(0); random.seed(0)
sig = lambda x: 1 / (1 + np.exp(-x))

# %% [markdown]
# ## Problem 1 — Elo / Bradley–Terry vs static accuracy
# Bradley–Terry (BT): P(i beats j) = σ(θ_i − θ_j). Fit θ from pairwise votes with the MM
# algorithm, then convert to an Elo-like scale (400/ln10 per unit, anchored at 1000).
# (a) Same model, two opponent pools: does its rating change? (b) A non-transitive trio.

# %%
def fit_bt(wins, iters=500):
    """wins[i][j] = times i beat j. Returns log-strengths (mean 0)."""
    n = len(wins); p = np.ones(n)
    W = np.array(wins, float); N = W + W.T
    for _ in range(iters):
        for i in range(n):
            denom = sum(N[i, j] / (p[i] + p[j]) for j in range(n) if j != i and N[i, j] > 0)
            p[i] = max(W[i].sum(), 1e-9) / max(denom, 1e-12)
        p /= np.exp(np.log(p).mean())
    return np.log(p)
to_elo = lambda th: 1000 + th * 400 / math.log(10)

def simulate_votes(true, pairs, n_votes, r):
    n = len(true); W = [[0]*n for _ in range(n)]
    for i, j in pairs:
        k = r.binomial(n_votes, sig(true[i] - true[j])); W[i][j] += k; W[j][i] += n_votes - k
    return W
r = np.random.default_rng(1)
target = 0.5
pool_weak = [target, -1.0, -0.6, -0.2]; pool_strong = [target, 1.6, 1.2, 0.9]
for name, pool in [("weak pool", pool_weak), ("strong pool", pool_strong)]:
    pairs = list(itertools.combinations(range(4), 2))
    th = fit_bt(simulate_votes(pool, pairs, 400, r))
    print(f"{name:11s}: target model Elo {to_elo(th[0]):6.0f}   (pool Elos {[int(to_elo(t)) for t in th[1:]]})")

# non-transitive trio: A beats B 70%, B beats C 70%, C beats A 70%
W = [[0, 70, 30], [30, 0, 70], [70, 30, 0]]
print("\nnon-transitive trio Elos:", [int(to_elo(t)) for t in fit_bt(W)],
      "-> BT says they're equal; the cycle is invisible in the ratings")

# %% [markdown]
# **Takeaways.** The same model (same true strength) gets a very different Elo number
# depending on whom it played, because BT ratings are only defined up to a shift and the
# shift is fixed by the pool. Arena-style leaderboards anchor ratings, but numbers from
# different pools or different months aren't comparable. And a rock–paper–scissors cycle
# shows up as three equal ratings. *(my analysis)* "Harder to saturate" `[20m]` is true;
# "a stable measure of capability" doesn't follow.

# %% [markdown]
# ## Problem 2 — Discriminative benchmarks and saturation (2PL IRT)
# P(model with ability θ solves item i) = σ(a_i(θ − b_i)). Test information
# I(θ) = Σ a_i² p_i (1 − p_i); the standard error of an ability estimate is ≈ 1/√I(θ).
# Compare three 100-item benchmarks: all easy, all hard, spread.

# %%
thetas = np.linspace(-3, 3, 7)
benches = {"easy (b~-2)": rng.normal(-2, 0.4, 100), "hard (b~+2)": rng.normal(2, 0.4, 100),
           "spread (b~U[-3,3])": rng.uniform(-3, 3, 100)}
a = 1.5
print("ability θ:        " + "  ".join(f"{t:+5.1f}" for t in thetas))
for name, b in benches.items():
    acc = [sig(a * (t - b)).mean() for t in thetas]
    se = [1 / math.sqrt((a**2 * sig(a*(t-b)) * (1 - sig(a*(t-b)))).sum()) for t in thetas]
    print(f"{name:18s} acc  " + "  ".join(f"{x:5.2f}" for x in acc))
    print(f"{'':18s} SE(θ)" + "  ".join(f"{x:5.2f}" for x in se))

# %% [markdown]
# **Takeaways.** The easy benchmark saturates: every model above θ≈0 scores > 0.95 and
# its ability estimate has a huge SE: it can't tell strong models apart. The hard benchmark
# has the mirror problem for weak models. A spread of difficulties gives moderate SE
# everywhere. "Discriminative" in the lecture's sense = enough items **near the abilities
# you want to separate**. That's also why benchmarks get replaced (lifecycle slide): as θ
# rises, a fixed item set's information moves away from the frontier.

# %% [markdown]
# ## Problem 3 — tinyBenchmarks: 100 items instead of 2,000
# Fit item difficulties from 40 "training" models (simulated 2PL with known abilities;
# we use the true item parameters to keep the demo short, i.e. an *idealised* IRT fit).
# For 30 new models, estimate full-benchmark accuracy from 100 items by:
# (a) random 100 items, plain mean; (b) 100 items stratified by difficulty, IRT ability
# estimate → predicted full accuracy. Then (c) a new model with an **unusual skill profile**
# (strong on a hidden item cluster) breaks (b).

# %%
NI = 2000
b_all = rng.normal(0, 1.2, NI); a_all = rng.uniform(0.8, 2.0, NI)
cluster = rng.random(NI) < 0.15                      # a skill only some models have
def responses(theta, r, bonus=0.0):
    return r.random(NI) < sig(a_all * (theta + bonus * cluster - b_all))
def ml_theta(resp, idx):
    grid = np.linspace(-4, 4, 401)
    ll = [(resp[idx] * np.log(sig(a_all[idx]*(g-b_all[idx]))) + (~resp[idx]) * np.log(1-sig(a_all[idx]*(g-b_all[idx])))).sum() for g in grid]
    return grid[int(np.argmax(ll))]
order = np.argsort(b_all); strat = order[np.linspace(0, NI-1, 100).astype(int)]
r = np.random.default_rng(3)
err_rand, err_irt = [], []
for _ in range(30):
    th = r.normal(0, 1); resp = responses(th, r); full = resp.mean()
    idx = r.choice(NI, 100, replace=False)
    err_rand.append(abs(resp[idx].mean() - full))
    th_hat = ml_theta(resp, strat)
    err_irt.append(abs(sig(a_all * (th_hat - b_all)).mean() - full))
print(f"mean |error| random-100: {np.mean(err_rand)*100:.1f} pts   IRT stratified-100: {np.mean(err_irt)*100:.1f} pts")
odd_err = []
for _ in range(30):
    th = r.normal(0, 1); resp = responses(th, r, bonus=2.5); full = resp.mean()
    th_hat = ml_theta(resp, strat)
    odd_err.append(sig(a_all * (th_hat - b_all)).mean() - full)
print(f"unusual-profile models, stratified anchors: IRT error {np.mean(odd_err)*100:+.1f} pts (signed)")
# anchors that happen to exclude the cluster (e.g. dropped as uninformative on the training population)
strat_nc = [i for i in order if not cluster[i]]; strat_nc = np.array(strat_nc)[np.linspace(0, len(strat_nc)-1, 100).astype(int)]
odd_err2 = []
for _ in range(30):
    th = r.normal(0, 1); resp = responses(th, r, bonus=2.5); full = resp.mean()
    odd_err2.append(sig(a_all * (ml_theta(resp, strat_nc) - b_all)).mean() - full)
print(f"unusual-profile models, anchors without the cluster: IRT error {np.mean(odd_err2)*100:+.1f} pts (signed)")

# %% [markdown]
# **Takeaways.** IRT on a stratified 100-item subset cuts the estimation error relative to
# a random 100-item mean (2.5 vs 3.4 points). For a model with an unusual skill, the
# result depends on whether the anchors happen to sample that skill: with stratified
# anchors (~15% of which are cluster items by chance) the bias is small; with anchors that
# exclude the cluster, the full score is **underestimated** by several points (see
# printout). You can't know in advance which case a genuinely new system falls into. *(my analysis)* Good for
# iteration speed; for a headline number on a new kind of system (an agent with tools vs
# plain LLMs), run the full set.

# %% [markdown]
# ## Problem 4 — Protocol matters: turn caps and cost budgets
# Agent A is fast but less thorough: on solvable tasks it finishes in ~15 turns. Agent B is
# methodical: ~45 turns, higher eventual success. Each turn costs A $0.01 and B $0.004
# (smaller model). Rank them under different protocols.

# %%
def run_agent(p_success, turn_mu, cost_turn, cap, r, n=500):
    succ = r.random(n) < p_success
    turns = np.maximum(1, r.lognormal(math.log(turn_mu), 0.5, n)).astype(int)
    solved = succ & (turns <= cap)
    used = np.minimum(turns, cap)
    return solved.mean(), (used * cost_turn).mean()
r = np.random.default_rng(4)
A = dict(p_success=0.55, turn_mu=15, cost_turn=0.010)
B = dict(p_success=0.68, turn_mu=45, cost_turn=0.004)
print("turn cap   A acc  A $/task   B acc  B $/task   winner by acc   winner by acc per $")
for cap in [20, 40, 80, 250]:
    aa, ac = run_agent(**A, cap=cap, r=r); ba, bc = run_agent(**B, cap=cap, r=r)
    print(f"  {cap:4d}     {aa:.2f}   {ac:.3f}     {ba:.2f}   {bc:.3f}        {'A' if aa > ba else 'B'}               "
          f"{'A' if aa/ac > ba/bc else 'B'}")

# %% [markdown]
# **Takeaway.** With a 20- or 40-turn cap A wins; with a generous cap B wins. Neither
# number is "the" capability; the protocol defines the question. This is why the slides
# insist the turn/time/cost budget be part of the protocol and reported. *(my analysis)*
# Report the full success-vs-budget curve when you can, not a single cap.

# %% [markdown]
# ## Problem 5 — "70% vs 67%": error bars and paired comparisons
# Two systems, 300 tasks, 3 runs each. Is the 3-point gap real?

# %%
r = np.random.default_rng(5)
T = 300
diff = r.normal(0, 1.8, T)                          # task difficulty (shared)
pA = sig(0.95 - diff); pB = sig(0.80 - diff)       # A slightly better
runsA = r.random((3, T)) < pA; runsB = r.random((3, T)) < pB
mA, mB = runsA.mean(), runsB.mean()
print(f"A = {mA:.3f}, B = {mB:.3f}, gap = {100*(mA-mB):+.1f} pts")
# naive: per-run SDs
print("run-to-run SD of mean score: A", f"{runsA.mean(1).std(ddof=1)*100:.1f} pts,", "B", f"{runsB.mean(1).std(ddof=1)*100:.1f} pts")
# paired bootstrap over tasks (resample tasks, average over runs)
ta, tb = runsA.mean(0), runsB.mean(0); boots = []
for _ in range(4000):
    idx = r.integers(0, T, T); boots.append(ta[idx].mean() - tb[idx].mean())
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"paired bootstrap 95% CI for gap: [{100*lo:+.1f}, {100*hi:+.1f}] pts")
# unpaired bootstrap
ub = [ta[r.integers(0, T, T)].mean() - tb[r.integers(0, T, T)].mean() for _ in range(4000)]
lo2, hi2 = np.percentile(ub, [2.5, 97.5])
print(f"unpaired bootstrap 95% CI:       [{100*lo2:+.1f}, {100*hi2:+.1f}] pts")

# %% [markdown]
# **Takeaway.** The truly better system (A) shows a 1.8-point gap. The paired CI
# [−2.0, +5.7] is narrower than the unpaired one [−4.4, +7.4] because shared task
# difficulty cancels, but both include zero. Note also the run-to-run SD of ~3 points:
# a single run can easily show "70 vs 67" in either direction. Whether a gap clears zero
# depends on pairing, number of tasks and number of runs; reporting "70 vs 67" without that is the
# opacity slide 67 warns about. Report: mean, paired CI, runs, cost.

# %% [markdown]
# ## Problem 6 — Honest reporting
# (a) You run a system 10 times and report the best run as "pass@1". (b) You tune a
# hyperparameter by checking 50 variants against the test set (the ImageNet-2015 problem).
# How inflated are the reported numbers when the true accuracy is 0.60 on 300 tasks?

# %%
r = np.random.default_rng(6)
true_p, T = 0.60, 300
best_of = [max(r.binomial(T, true_p, 10) / T) for _ in range(3000)]
print(f"(a) 'pass@1' as best of 10 runs: mean reported {np.mean(best_of):.3f} vs true {true_p}")
# (b) 50 variants, all truly identical (no real effect), test set reused
inflated = []
for _ in range(2000):
    scores = r.binomial(T, true_p, 50) / T
    inflated.append(scores.max())
print(f"(b) best of 50 no-effect variants on the test set: {np.mean(inflated):.3f}  "
      f"(fresh test set would give {true_p})")
# (c) same with a held-out validation split for selection
sel = []
for _ in range(2000):
    val = r.binomial(150, true_p, 50) / 150; w = int(np.argmax(val))
    sel.append(r.binomial(T, true_p) / T)
print(f"(c) select on validation, report on test: {np.mean(sel):.3f}")

# %% [markdown]
# **Takeaway.** Both practices add pure noise: ≈+4 points for best-of-10 and ≈+6 for
# best-of-50-on-test, with no real improvement. Selecting on a separate validation split and reporting once on
# test removes the bias. *(my analysis)* With agent benchmarks the "test set" is often the
# only set; carve out a dev split from it before you start tuning.

# %% [markdown]
# ## Problem 7 — ABC checks: null agents and mutation testing
# (a) **τ-bench-style DB-state grading.** Some tasks' goal state equals the initial state
# (e.g. "the user isn't eligible; don't change anything"). A null agent that does nothing
# passes those. What does a null agent score, and how does that inflate a weak agent?
# (b) **Mutation testing of a verifier.** Introduce small bugs (mutants) into the reference
# solution; a strong test suite kills most mutants. Low mutation score = insufficient tests
# (ABC's SWE-bench Verified finding).

# %%
r = np.random.default_rng(7)
n_tasks = 200; no_change = r.random(n_tasks) < 0.12          # assumption: 12% are "do nothing"
null_score = no_change.mean()
weak_true = 0.30
weak_measured = np.mean(np.where(no_change, 1.0, weak_true))
print(f"(a) null agent: {null_score:.2f}   weak agent: true-on-change-tasks {weak_true:.2f}, "
      f"measured {weak_measured:.2f} (+{100*(weak_measured-weak_true):.0f} pts, {100*(weak_measured/weak_true-1):.0f}% relative)")

def ref(xs):          # reference: return sorted unique values
    return sorted(set(xs))
MUTANTS = {
    "no dedupe":       lambda xs: sorted(xs),
    "reverse":         lambda xs: sorted(set(xs), reverse=True),
    "drop last":       lambda xs: sorted(set(xs))[:-1],
    "off-by-one":      lambda xs: sorted(set(x + 1 for x in xs)),
    "empty->None":     lambda xs: sorted(set(xs)) if xs else None,
    "no sort":         lambda xs: list(dict.fromkeys(xs)),
}
WEAK_TESTS = [([3, 1, 2], [1, 2, 3])]
STRONG_TESTS = WEAK_TESTS + [([2, 2, 1], [1, 2]), ([], []), ([5], [5]), ([9, 1, 9, 4], [1, 4, 9])]
for name, tests in [("weak suite", WEAK_TESTS), ("strong suite", STRONG_TESTS)]:
    killed = [m for m, f in MUTANTS.items() if any(f(i) != o for i, o in tests)]
    print(f"(b) {name:12s}: mutation score {len(killed)}/{len(MUTANTS)}  survivors: "
          f"{sorted(set(MUTANTS) - set(killed)) or '-'}")

# %% [markdown]
# **Takeaways.** (a) A 12% share of no-change tasks gives a null agent 12% and inflates a
# weak agent's score by ~8 points (~27% relative): the kind of overestimate ABC reports.
# Fix: run a null agent in QA and either drop such tasks or also check the *conversation*
# (did the agent correctly tell the user no?). (b) The one-test suite lets 2 of 6 mutants
# survive (missing dedupe, wrong empty-list handling): any agent producing one of those
# bugs would be marked correct. Mutation score is a
# cheap, automatic proxy for "insufficient tests".
