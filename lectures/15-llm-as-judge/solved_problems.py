# %% [markdown]
# # Lecture 15 — Solved problems: judges, their biases, and multi-run metrics
#
# Offline, numpy + stdlib. Judges are simulated as noisy, biased functions of a latent
# "true quality"; parameters are *assumptions*.
#
# 1. pass@k and pass^k: unbiased estimators and two agents with the same average
# 2. Position bias: measuring it and debiasing by swapping
# 3. Length bias: verbosity gaming and a length-controlled win rate (GLM)
# 4. Validating a judge: agreement vs Cohen's κ, and how many labels you need
# 5. AutoMetrics in miniature: few labels, many candidate metrics, selection overfitting
# 6. Combining graders: tests AND judge vs weighted scores

# %%
import math, random, itertools, collections
import numpy as np
rng = np.random.default_rng(0); random.seed(0)
sig = lambda x: 1 / (1 + np.exp(-x))

# %% [markdown]
# ## Problem 1 — pass@k and pass^k
# From n trials with c passes, the unbiased estimators are
# pass@k = 1 − C(n−c, k)/C(n, k) and pass^k = C(c, k)/C(n, k).
# (a) Compare with the naive "did any of the first k pass" estimate. (b) Two agents with
# the same average: A succeeds on every task 50% of the time (coin flips); B solves half
# the tasks always and the other half never.

# %%
def pass_at_k(n, c, k): return 1 - math.comb(n - c, k) / math.comb(n, k) if n - c >= k else 1.0
def pass_hat_k(n, c, k): return math.comb(c, k) / math.comb(n, k)

r = np.random.default_rng(1); p_true, n, k = 0.3, 10, 3
est_unb, est_naive = [], []
for _ in range(20000):
    trials = r.random(n) < p_true
    est_unb.append(pass_at_k(n, int(trials.sum()), k)); est_naive.append(float(trials[:k].any()))
print(f"(a) true pass@3 = {1-(1-p_true)**3:.3f}; unbiased estimator mean {np.mean(est_unb):.3f} "
      f"(sd {np.std(est_unb):.3f}); first-k estimator mean {np.mean(est_naive):.3f} (sd {np.std(est_naive):.3f})")

T, n = 200, 8
A = r.random((T, n)) < 0.5                                   # coin-flip agent
B = np.repeat((np.arange(T) < T // 2)[:, None], n, axis=1)   # all-or-nothing agent
print("\n(b) agent   average   pass@2   pass^2   pass@8   pass^8")
for name, M in [("A", A), ("B", B)]:
    c = M.sum(1)
    print(f"      {name}      {M.mean():.2f}     {np.mean([pass_at_k(n,x,2) for x in c]):.2f}     "
          f"{np.mean([pass_hat_k(n,x,2) for x in c]):.2f}     {np.mean([pass_at_k(n,x,8) for x in c]):.2f}     "
          f"{np.mean([pass_hat_k(n,x,8) for x in c]):.2f}")

# %% [markdown]
# **Takeaways.** (a) Both estimators are unbiased in expectation here, but using all n
# trials has far lower variance than looking at only the first k; that's the reason for
# the combinatorial formula (it's not only about order-independence). (b) Same 50% average:
# the coin-flip agent A has pass@8 ≈ 1 and pass^8 ≈ 0; the all-or-nothing agent B has 0.5 for
# everything. A is the agent you want behind a test-based selector; B is the one you want
# in front of a customer. This is slide 87, computed.

# %% [markdown]
# ## Problem 2 — Position bias
# A pairwise judge sees (first, second). It prefers the higher-quality answer, but adds a
# bonus β to whichever is shown first. Measure (a) swap consistency, (b) the win rate of a
# truly equal model, (c) the effect of the standard fix: judge both orders and count
# inconsistent verdicts as ties.

# %%
def judge(q_first, q_second, beta, r, noise=0.6):
    return (q_first - q_second + beta + r.normal(0, noise)) > 0   # True = first wins
r = np.random.default_rng(2)
N = 5000
for beta in [0.0, 0.3, 0.8]:
    qa = r.normal(0, 1, N); qb = qa + r.normal(0, 0.05, N)   # equal-quality models
    ab = np.array([judge(a, b, beta, r) for a, b in zip(qa, qb)])          # A shown first
    ba = np.array([judge(b, a, beta, r) for a, b in zip(qa, qb)])          # B shown first
    consistent = ab != ba            # A wins in one order iff B loses in the other
    winA_single = ab.mean()
    winA_swap = np.where(consistent, ab.astype(float), 0.5).mean()
    print(f"β={beta}: swap consistency {consistent.mean():.2f}; A's win rate when always shown first "
          f"{winA_single:.2f}; with swap-and-tie {winA_swap:.2f}")

# %% [markdown]
# **Takeaways.** With no bias, roughly half of near-tie pairs are still inconsistent under
# swap, because the judge is noisy; so low swap consistency alone doesn't prove position
# bias. With bias, a truly equal model "wins" 68% (β=0.3) to 90% (β=0.8) when always shown first. Swapping
# and treating disagreements as ties restores ~0.50. This is the MT-Bench mitigation; it
# costs 2× judge calls.

# %% [markdown]
# ## Problem 3 — Length bias and length-controlled win rate
# Judge preference: logit = Δquality + γ·Δlog(length). A "verbose" model pads answers to
# 2× length without changing quality. Fit a GLM (logistic regression on Δquality proxy =
# model indicator, and Δlog length), then report the win rate at Δlength = 0.

# %%
def fit_logreg(X, y, iters=3000, lr=0.5):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ w); w += lr * X.T @ (y - p) / len(y)
    return w
r = np.random.default_rng(3); N = 4000; gamma = 0.9
def battle(pad_factor, true_gap):
    # model M vs baseline; M's quality advantage = true_gap
    len_base = r.lognormal(5, 0.4, N); len_m = len_base * pad_factor * r.lognormal(0, 0.2, N)
    dlen = np.log(len_m) - np.log(len_base)
    y = (r.random(N) < sig(true_gap + gamma * dlen + r.normal(0, 0.5, N))).astype(float)
    return y, dlen
print(" model                     raw win rate   length-controlled win rate   true win rate (equal length)")
for name, pad, gap in [("concise, slightly better", 1.0, 0.2), ("same quality, padded 2x", 2.0, 0.0),
                       ("worse, padded 3x", 3.0, -0.3)]:
    y, dlen = battle(pad, gap)
    X = np.column_stack([np.ones(N), dlen]); w = fit_logreg(X, y)
    lc = sig(w[0])                                        # counterfactual Δlog length = 0
    print(f" {name:25s}    {y.mean():.2f}              {lc:.2f}                       {sig(gap):.2f}")

# %% [markdown]
# **Takeaways.** Padding alone wins ~64% raw against the baseline; a *worse* model padded
# 3× gets a higher raw win rate (0.67) than the better concise model (0.55). The length-controlled estimate recovers roughly the true
# equal-length preference for all three. *(my analysis)* This works because length is
# observed and the bias is linear in log length. A judge that likes markdown headers, or
# confident tone, needs its own covariate, and you only fix the biases you think to model.

# %% [markdown]
# ## Problem 4 — Validating a judge: agreement vs κ, and sample size
# Humans label 1 = good / 0 = bad. Base rate of "good" is high (85%). Judge J1 says "good"
# to almost everything; J2 actually discriminates. Compare raw agreement and Cohen's κ.
# Then: how many labelled examples do you need to estimate κ within ±0.1?

# %%
def kappa(a, b):
    po = (a == b).mean(); pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe)
r = np.random.default_rng(4); N = 1000
human = (r.random(N) < 0.85).astype(int)
J1 = np.where(r.random(N) < 0.95, 1, human)                         # almost always "good"
J2 = np.where(r.random(N) < 0.85, human, 1 - human)                 # right 85% of the time
for name, J in [("J1 (says good)", J1), ("J2 (discriminates)", J2)]:
    print(f"{name:20s} raw agreement {(J == human).mean():.2f}   κ {kappa(J, human):+.2f}   "
          f"recall on bad items {((J == 0) & (human == 0)).sum() / (human == 0).sum():.2f}")
print("\nκ estimate spread (J2) by number of labelled items:")
for n in [30, 100, 300]:
    ks = []
    for _ in range(2000):
        idx = r.integers(0, N, n); ks.append(kappa(J2[idx], human[idx]))
    lo, hi = np.nanpercentile(ks, [2.5, 97.5]); print(f"  n={n:4d}: 95% range [{lo:+.2f}, {hi:+.2f}]")

# %% [markdown]
# **Takeaways.** J1 has 85% raw agreement, close to "the same rate humans agree with each
# other", while being nearly useless: it catches 10% of bad items and κ ≈ 0.16. J2 has
# similar raw agreement and κ ≈ 0.5. **Report κ (or per-class recall), not raw agreement.**
# With 30 labels, the κ estimate spans roughly ±0.4; you need a few hundred labelled items before a
# judge-validation number is worth quoting.

# %% [markdown]
# ## Problem 5 — AutoMetrics in miniature: few labels, many candidate metrics
# Human scores y depend on 3 real quality dimensions. A metric bank has 3 metrics that
# track those dimensions (noisily) plus 45 that are noise or spurious (e.g. length). We
# have n human labels. Options: (a) a single generic LLM judge (moderately correlated),
# (b) regress y on all 48 metrics, (c) forward-select up to 5 metrics by cross-validation,
# then regress. Evaluate Kendall τ with human scores on 2,000 held-out items.

# %%
def kendall(a, b):
    n = len(a); idx = np.random.default_rng(0).choice(n, min(n, 400), replace=False); a, b = a[idx], b[idx]
    s = 0; m = 0
    for i in range(len(a)):
        d = np.sign(a[i] - a[i+1:]) * np.sign(b[i] - b[i+1:]); s += d.sum(); m += len(d)
    return s / m
def make(n, r):
    Z = r.normal(0, 1, (n, 3)); y = Z @ np.array([1.0, 0.7, 0.5]) + r.normal(0, 0.5, n)
    good = Z + r.normal(0, 0.6, (n, 3))
    junk = r.normal(0, 1, (n, 45)); junk[:, 0] = 0.3 * y + r.normal(0, 1, n)   # one spurious correlate
    judge = 0.5 * y + r.normal(0, 1.0, n)
    return np.column_stack([good, junk]), y, judge
def ols(X, y, lam=1e-3):
    X1 = np.column_stack([np.ones(len(X)), X]); return np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ y)
def pred(X, w): return np.column_stack([np.ones(len(X)), X]) @ w
def forward_cv(X, y, max_k=5, folds=5):
    chosen = []
    for _ in range(max_k):
        best, best_err = None, 1e9
        for j in range(X.shape[1]):
            if j in chosen: continue
            cols = chosen + [j]; err = 0
            for f in range(folds):
                te = np.arange(len(y)) % folds == f
                w = ols(X[~te][:, cols], y[~te]); err += ((pred(X[te][:, cols], w) - y[te]) ** 2).mean()
            if err < best_err: best, best_err = j, err
        chosen.append(best)
    return chosen
r = np.random.default_rng(5)
Xte, yte, jte = make(2000, r)
print("  n labels   LLM judge τ   all-48 regression τ   CV-selected τ   selected metrics")
for n in [30, 60, 100, 300]:
    X, y, _ = make(n, r)
    w_all = ols(X, y); sel = forward_cv(X, y); w_sel = ols(X[:, sel], y)
    print(f"   {n:4d}        {kendall(jte, yte):.2f}            {kendall(pred(Xte, w_all), yte):.2f}"
          f"                {kendall(pred(Xte[:, sel], w_sel), yte):.2f}         {sorted(sel)}")

# %% [markdown]
# **Takeaways.**
# * At **30 labels nothing fitted works**: both the all-48 regression (τ 0.16) and CV
#   selection (0.12, picking junk metrics) are worse than the generic LLM judge (0.38).
#   I expected selection to help already here; it doesn't, because 5-fold CV on 30 points
#   can't tell real metrics from noise among 48 candidates.
# * From ~60 labels, CV selection finds the three real dimensions (indices 0–2) and beats
#   the judge (0.56–0.58). The all-48 regression needs ~300 labels to catch up.
# * That's AutoMetrics' core idea and its main risk: below some label count, metric
#   selection is noise-fitting. *(my analysis)* Check the selection's stability (bootstrap
#   the labels, see if the same metrics come back) before trusting it.

# %% [markdown]
# ## Problem 6 — Combining graders
# For a coding task with a "quality" requirement (clean code), we have unit tests
# (catch functional bugs: FN 2%, FP 15% on functionally wrong code) and an LLM rubric judge
# for quality (agreement 80% with humans on quality, lenient). Compare "all must pass"
# (tests AND judge), "weighted" (0.6·tests + 0.4·judge ≥ 0.5), and tests only, on precision
# and recall against the human definition "correct AND clean".

# %%
r = np.random.default_rng(6); N = 20000
correct = r.random(N) < 0.6; clean = r.random(N) < 0.7
target = correct & clean
tests = np.where(correct, r.random(N) > 0.02, r.random(N) < 0.15)
judge_q = np.where(clean, r.random(N) < 0.9, r.random(N) < 0.35)    # lenient on unclean code
rules = {"tests only": tests, "tests AND judge": tests & judge_q,
         "weighted 0.6/0.4 ≥ 0.5": (0.6 * tests + 0.4 * judge_q) >= 0.5,
         "weighted 0.4/0.6 ≥ 0.5": (0.4 * tests + 0.6 * judge_q) >= 0.5}
print(f"{'rule':24s} precision  recall   pass rate (true rate {target.mean():.2f})")
for k, v in rules.items():
    prec = (v & target).sum() / v.sum(); rec = (v & target).sum() / target.sum()
    print(f"{k:24s}   {prec:.2f}      {rec:.2f}     {v.mean():.2f}")

# %% [markdown]
# **Takeaways.** "Tests only" ignores the quality requirement (low precision). "AND" gets
# the best precision at some cost in recall (false negatives multiply). The weighted rules
# are fragile: with tests weighted 0.6, the rule reduces to "tests only"; weight the judge
# 0.6 and it reduces to "judge only", letting functionally wrong code through whenever the
# judge likes it. *(my analysis)* Thresholded weighted sums of binary graders are just
# boolean rules in disguise: write the boolean rule you mean.
