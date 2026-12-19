# %% [markdown]
# # Lecture 12 — Solved problems: deciding what data to keep
#
# Offline, numpy + stdlib. Tasks, policies, annotators and monitors are simulated with
# stated parameters; numbers marked *assumption* are illustrative, not from the papers.
#
# 1. Max-of-three annotation: how much of SWE-bench Verified's 68% filter could be noise?
# 2. The learnable band: rollout count, dynamic sampling, and a pool that goes stale
# 3. Six containers: what the CodeMidas reliability check does and doesn't catch
# 4. Success filtering = selection on the teacher's competence
# 5. Monitoring trajectories for shortcuts: monitor errors and the "clean" rate
# 6. Less vs more: when curation beats scale (LIMI vs Orchard), and 10-task benchmarks
# 7. Near-duplicate removal with Jaccard similarity (CWM)

# %%
import math, random, collections, itertools
import numpy as np
rng = np.random.default_rng(0); random.seed(0)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

# %% [markdown]
# ## Problem 1 — Max-of-three annotation
# Each task is truly *bad* with probability b. Each annotator flags a bad task with
# probability s (sensitivity) and a good task with probability f (false-flag rate). A task
# is filtered if **any** of 3 annotators flags it. Given the observed 68.3% filter rate,
# what combinations (b, f) are consistent, and how many good tasks get thrown away?

# %%
def filter_rate(b, s, f, k=3):
    return b * (1 - (1 - s) ** k) + (1 - b) * (1 - (1 - f) ** k)
print("  true bad b   false-flag f   filter rate   good tasks discarded (share of all good)")
for b in [0.3, 0.45, 0.6]:
    for f in [0.05, 0.15, 0.25]:
        fr = filter_rate(b, 0.8, f)
        lost = 1 - (1 - f) ** 3
        mark = "  <- ~matches 68%" if abs(fr - 0.683) < 0.04 else ""
        print(f"     {b:.2f}          {f:.2f}          {fr:.3f}          {lost:.2f}{mark}")
print("\nsame annotators, majority-of-3 instead of max:")
for b, f in [(0.45, 0.25), (0.6, 0.15)]:
    maj_bad = sum(math.comb(3, k) * 0.8**k * 0.2**(3-k) for k in (2, 3))
    maj_good = sum(math.comb(3, k) * f**k * (1-f)**(3-k) for k in (2, 3))
    print(f"  b={b}, f={f}: filter rate {b*maj_bad + (1-b)*maj_good:.3f}, "
          f"bad tasks kept {1-maj_bad:.2f}, good tasks lost {maj_good:.2f}")

# %% [markdown]
# **Takeaway.** The 68% filter rate is consistent with very different worlds: 60% of tasks
# truly bad with careful annotators (14% of good tasks lost), or only 30% bad with
# annotators who false-flag a quarter of good tasks, in which case max-of-3 discards 58%
# of the *good* tasks. Majority
# voting keeps far more good tasks at the cost of letting ~10% of bad ones through. For an
# eval, max is defensible; for *training data* the lecture's aside `[20m]` is right: the
# aggregation rule is a dial, and a strict one is expensive. Without a gold-labelled subset
# you can't tell which world you're in.

# %% [markdown]
# ## Problem 2 — The learnable band and a pool that goes stale
# (a) With G rollouts, a task of true success p is labelled "never solved" with
# probability (1−p)^G. How many learnable tasks does a 4-rollout screen throw away?
# (b) GRPO gets zero gradient from all-equal groups. Simulate training: tasks the policy
# trains on improve; compare (i) no screen, (ii) screen once at the start, (iii) re-screen
# every 10 steps, (iv) DAPO-style dynamic sampling. Report useful groups per step and
# rollouts spent.

# %%
for p in [0.05, 0.1, 0.2, 0.5, 0.9]:
    print(f"true p={p:.2f}: P(all 4 fail)={(1-p)**4:.2f}  P(all 4 pass)={p**4:.2f}  "
          f"P(mixed, 8 rollouts)={1-(1-p)**8-p**8:.2f}")

def simulate(strategy, steps=150, pool_n=1500, batch=64, G=8, seed=0):
    r = np.random.default_rng(seed)
    logit = r.normal(-2.2, 1.6, pool_n)                 # assumption: mostly-hard pool (like LEGO-RL's)
    sig = lambda x: 1 / (1 + np.exp(-x))
    def screen():
        s = r.binomial(4, sig(logit)); return np.where((s > 0) & (s < 4))[0]
    active = screen() if strategy in ("screen once", "re-screen") else np.arange(pool_n)
    useful_hist, rollouts = [], 0
    for t in range(steps):
        if strategy == "re-screen" and t % 10 == 0 and t > 0:
            active = screen(); rollouts += 4 * pool_n
        if strategy == "dynamic":
            got = []; tries = 0
            while len(got) < batch and tries < 40 * batch:
                i = int(r.integers(0, pool_n)); k = r.binomial(G, sig(logit[i])); rollouts += G; tries += 1
                if 0 < k < G: got.append(i)
            idx = np.array(got); useful = len(got)
        else:
            idx = r.choice(active, size=min(batch, len(active)), replace=False)
            k = r.binomial(G, sig(logit[idx])); rollouts += G * len(idx)
            mixed = (k > 0) & (k < G); useful = int(mixed.sum()); idx = idx[mixed]
        logit[idx] += 0.6                                 # learning on tasks with signal
        logit += 0.02 * (r.random(pool_n) < 0.5)          # small transfer to all tasks
        useful_hist.append(useful)
    acc = sig(logit).mean()
    return np.mean(useful_hist[:10]), np.mean(useful_hist[-10:]), rollouts, acc

print(f"\n{'strategy':12s} useful/step (first 10)  (last 10)   rollouts   final mean success on pool")
for s in ["no screen", "screen once", "re-screen", "dynamic"]:
    a, b, ro, acc = simulate(s)
    print(f"{s:12s}      {a:5.1f}             {b:5.1f}    {ro:8d}     {acc:.3f}")

# %% [markdown]
# **Findings.**
# * (a) A 4-rollout screen discards a task with p=0.1 two times in three and one with
#   p=0.05 four times in five. "72.7% never solved" (LEGO-RL) includes many learnable tasks.
# * (b) **Screening once is a trap**: it starts strong (52 useful groups/step) but the
#   screened pool is learned and goes stale (≈7 useful/step by the end), and the final
#   success on the whole pool (0.53) is *worse than no screen at all* (0.74), because the
#   frozen pool never admits tasks that became learnable later.
# * Re-screening every 10 steps fixes that (0.76) at ~2× the rollouts. Dynamic sampling
#   keeps every batch full (64/64) and ends highest (0.87), also at ~2× the rollouts of
#   no screening.
# * *(my analysis)* Compare strategies on **final success per rollout**, not per step;
#   "fewer steps" (the DAPO slide) can hide more compute.

# %% [markdown]
# ## Problem 3 — Six containers: the CodeMidas reliability check
# A task passes the check if starting code fails twice and the reference passes four
# times, all in fresh containers. Suppose each test in a task's suite independently flakes
# (fails spuriously) with probability φ on a run. A task has T tests.
# (a) P(a task with flaky tests survives the check)? (b) Once it survives, how noisy is
# the reward a *correct* agent solution gets during RL?

# %%
print(" tests T   flake φ   P(survive 4 ref runs)   reward noise for a correct solution")
for T in [5, 50]:
    for phi in [0.001, 0.01, 0.05]:
        p_run_ok = (1 - phi) ** T
        survive = p_run_ok ** 4
        print(f"  {T:4d}    {phi:.3f}          {survive:.2f}                 P(correct gets 0) = {1-p_run_ok:.3f}")
# per-test filtering variant: drop tests that ever failed in the 4 runs
T, phi_bad, n_bad = 50, 0.05, 3       # 3 genuinely flaky tests among 50
p_caught = 1 - (1 - phi_bad) ** 4
print(f"\nper-test filtering: a test flaking 5% is caught (dropped) by 4 runs w.p. {p_caught:.2f}; "
      f"P(all 3 flaky tests caught) = {p_caught**3:.3f}")

# %% [markdown]
# **Takeaway.** Four reference runs catch tasks with *frequent* flakes, but a 50-test suite
# where each test flakes 1% survives 13% of the time, then hands a correct solution a 0
# reward ~40% of the time. Rare flakes slip through by construction. *(my analysis)*
# Cheap extras: log per-test outcomes over the whole RL run and quarantine tests whose
# failures are uncorrelated with the rest of the suite; re-run failures once before
# assigning reward 0.

# %% [markdown]
# ## Problem 4 — Success filtering = selection on the teacher's competence
# 128 repos (as in SWE-smith), task difficulty varies by repo. A teacher solves a task with
# probability depending on repo difficulty. We run the teacher on 5,000 tasks and keep
# successes. Which repos survive, and how much does the kept data's difficulty shift?

# %%
r = np.random.default_rng(4)
R = 128
repo_diff = r.normal(0, 1.3, R)                         # assumption
tasks_repo = r.integers(0, R, 5000)
task_logit = 0.3 - repo_diff[tasks_repo] + r.normal(0, 0.7, 5000)
teacher_p = 1 / (1 + np.exp(-(task_logit - 0.6)))
success = r.random(5000) < teacher_p
kept = tasks_repo[success]
cnt = collections.Counter(kept)
print(f"teacher success rate {success.mean():.2f}; trajectories kept {success.sum()}")
for min_n in [1, 5, 20]:
    print(f"repos with >= {min_n:2d} kept trajectories: {sum(1 for v in cnt.values() if v >= min_n)}/{R}")
hard = repo_diff > np.quantile(repo_diff, 0.75)
print(f"hardest quartile of repos: {hard.sum()} repos, "
      f"{np.isin(tasks_repo, np.where(hard)[0]).mean():.0%} of tasks, "
      f"{np.isin(kept, np.where(hard)[0]).mean():.0%} of kept trajectories")

# %% [markdown]
# **Takeaway.** Every repo still appears at least once, but the hardest quartile of repos
# falls from ~25% of tasks to a much smaller share of kept trajectories, and the number of
# repos with a meaningful amount of data (≥20) drops sharply. The lecture's "only 40 of
# 128 repos" `[12m]` is a plausible outcome of this mechanism with a weaker teacher or a
# stricter threshold; I couldn't verify the exact figure. EEF and NAT are two answers;
# a third is **per-repo quotas** in the success-filtered set.

# %% [markdown]
# ## Problem 5 — Monitoring trajectories for shortcuts
# A resolved trajectory is either a clean solve or a hack. A monitor flags hacks with
# recall ρ and false-alarm rate α on clean solves. (a) What resolved rate do we report as
# "clean" after removing flagged trajectories? (b) If we filter training data with the
# same monitor, how many hacks remain in the training set?

# %%
def monitor(n=10000, hack_share=0.28, rho=0.9, alpha=0.05, seed=5):
    r = np.random.default_rng(seed)
    hacked = r.random(n) < hack_share
    flagged = np.where(hacked, r.random(n) < rho, r.random(n) < alpha)
    kept = ~flagged
    return dict(true_clean=(~hacked).mean(), reported_clean=kept.mean(),
                hacks_in_kept=(hacked & kept).sum() / kept.sum(), clean_lost=(~hacked & flagged).sum() / (~hacked).sum())
print(" recall  false-alarm  true clean share  reported clean  hacks left in kept data  clean lost")
for rho, alpha in [(0.99, 0.01), (0.9, 0.05), (0.7, 0.05), (0.9, 0.2)]:
    m = monitor(rho=rho, alpha=alpha)
    print(f"  {rho:.2f}     {alpha:.2f}           {m['true_clean']:.3f}           {m['reported_clean']:.3f}"
          f"             {m['hacks_in_kept']:.3f}                 {m['clean_lost']:.3f}")

# %% [markdown]
# **Takeaway.** A monitor with 70% recall leaves ~10% hacks in the "clean" set, and the
# reported clean rate is inflated by exactly the hacks it missed. If the same monitor both
# filters training data and defines the "clean" eval metric (as I suspect for the
# 0.56% hacked figure), its blind spots are invisible in both. *(my analysis)* Report
# monitor recall measured on a human-labelled sample, and use a *different* detector (or
# humans) for the eval than for the training filter.

# %% [markdown]
# ## Problem 6 — Less vs more, and the 10-task benchmark
# Model: downstream score = base + A·(1 − exp(−n_eff / k)), where n_eff counts effective
# examples: a clean example counts 1, a noisy one counts −0.3 (it teaches errors).
# A pool of N candidates has noise share η. A curator removes noise with recall 0.9 and
# keeps a fraction. Compare: random subset of size m; curated subset of size m; all N.

# %%
def score(n_clean, n_noisy, base=22, A=35, k=600):
    n_eff = max(0.0, n_clean - 0.3 * n_noisy)
    return base + A * (1 - math.exp(-n_eff / k))
def compare(N, eta, m):
    clean, noisy = N * (1 - eta), N * eta
    rand = lambda n: score(n * (1 - eta), n * eta)
    # curator: drops 90% of noisy examples, keeps clean ones; subsample to size n if needed
    pool_c, pool_n = clean, 0.1 * noisy; fn = pool_n / (pool_c + pool_n)
    cur = lambda n: score(min(n, pool_c + pool_n) * (1 - fn), min(n, pool_c + pool_n) * fn)
    return rand(m), cur(m), rand(min(4 * m, N)), cur(N)
print("   N     noise    m    random(m)  curated(m)  random(4m)  curate whole pool")
for N, eta, m in [(300, 0.4, 75), (2000, 0.4, 500), (10000, 0.4, 2000), (10000, 0.1, 2000)]:
    a, b, c, d = compare(N, eta, m)
    print(f"{N:6d}   {eta:.1f}  {m:6d}     {a:5.1f}      {b:5.1f}       {c:5.1f}        {d:5.1f}")
print("\n95% CI for a score measured on 10 pass/fail tasks:")
for k in [5, 7, 8]:
    lo, hi = wilson(k, 10); print(f"  {k}/10: [{lo:.2f}, {hi:.2f}]  (±{50*(hi-lo):.0f} pts)")

# %% [markdown]
# **Takeaways.**
# * At the **same size**, curated beats random in every row (the Verification Horizon
#   Table 10 pattern).
# * **Random data 4× larger beats curated data of size m** whenever the pool is big enough
#   to supply it, even with 40% noise (Orchard's "scale dominates selection").
# * Curating the *whole* pool is best of all: the two ideas don't conflict. Selection
#   matters most when you can't get more data (small N) or compute caps the size m.
# * A 10-task pass/fail benchmark has a 95% CI of roughly ±25–30 points around 50–80%.
#   LIMI's 73.5% vs 47.8% on AgencyBench is a large gap, but not one to build a scaling
#   claim on, and the no-CLI result (50.0 vs 48.7) is inside the noise.

# %% [markdown]
# ## Problem 7 — Near-duplicate removal (CWM: within-repo Jaccard < 0.5)
# Represent each trajectory as a set of normalised action shingles (bigrams of commands).
# Greedily keep a trajectory if its Jaccard similarity to every already-kept trajectory in
# the same repo is below 0.5.

# %%
CMDS = ["ls", "cat src/a.py", "grep -rn foo", "pytest", "edit src/a.py", "python repro.py",
        "git diff", "cat tests/t.py", "edit tests/t.py", "find . -name '*.py'", "submit"]
def make_traj(r, template=None):
    if template is not None and r.random() < 0.7:       # near-copy of a template run
        t = list(template)
        for _ in range(int(r.integers(0, 3))):
            t[int(r.integers(0, len(t)))] = CMDS[int(r.integers(0, len(CMDS)))]
        return t
    return [CMDS[int(r.integers(0, len(CMDS)))] for _ in range(int(r.integers(5, 12)))] + ["submit"]
def shingles(t): return set(zip(t, t[1:]))
def jac(a, b): return len(a & b) / max(1, len(a | b))

r = np.random.default_rng(7)
repos = {}
for repo in range(5):
    templates = [make_traj(r) for _ in range(3)]
    repos[repo] = [make_traj(r, templates[int(r.integers(0, 3))]) for _ in range(40)]
total = kept_total = 0
for thr in [0.3, 0.5, 0.8]:
    total = kept_total = 0
    for repo, trajs in repos.items():
        kept = []
        for t in trajs:
            s = shingles(t)
            if all(jac(s, shingles(k)) < thr for k in kept): kept.append(t)
        total += len(trajs); kept_total += len(kept)
    print(f"threshold {thr}: kept {kept_total}/{total} trajectories")

# %% [markdown]
# **Takeaway.** About 70% of the runs are near-copies of 15 templates, yet at 0.5 only
# 81 of 200 are removed: replacing one command changes two bigram shingles, so small edits
# push near-copies below the threshold quickly. The threshold only means something
# together with the shingle definition. *(my analysis)* Two more caveats: greedy dedup is order-dependent (shuffle, or prefer successful/shorter
# runs when choosing which duplicate to keep); and shingle Jaccard on actions ignores
# observations, so two runs with the same commands but different outcomes (one
# succeeded, one failed) count as duplicates, which matters if you keep failures on
# purpose as CWM does.
