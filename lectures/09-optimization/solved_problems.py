# %% [markdown]
# # Lecture 9 — Solved problems: optimizers, their noise, and their failure modes
#
# Offline, numpy + stdlib. LMs are **simulated** (accuracy depends on the prompt or on a
# small tabular policy). Each problem implements the core loop of a method from the
# lecture and then stress-tests the claim attached to it.
#
# 1. The winner's curse: how much of a "best prompt" is selection on noise?
# 2. Bootstrap few-shot + random search (DSPy) vs labelled demos
# 3. MIPRO-style Bayesian search vs random search under a fixed budget
# 4. GEPA in miniature: reflective mutation, merge, and the Pareto frontier
# 5. GRPO advantages: z-scores, dead groups, clipping the ratio, length bias
# 6. SFT vs RL vs on-policy distillation on a task where mistakes need recovering
# 7. Auto-research on a noisy metric: when "improvements" are seed changes

# %%
import math, random, itertools, collections
import numpy as np
rng = np.random.default_rng(0); random.seed(0)

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

# %% [markdown]
# ## Problem 1 — The winner's curse in prompt selection
# **Setup.** You try K candidate prompts whose *true* accuracies are all within a few
# points of each other (mean 0.75, sd 0.02). Each is scored on n dev examples. You ship
# the one with the best dev score. How much does its dev score overstate its true
# accuracy, and how often did you actually pick the truly best prompt?

# %%
def winners_curse(K, n, trials=4000, seed=0):
    r = np.random.default_rng(seed)
    bias, hit = [], 0
    for _ in range(trials):
        true = np.clip(r.normal(0.75, 0.02, K), 0, 1)
        dev = r.binomial(n, true) / n
        w = int(np.argmax(dev))
        bias.append(dev[w] - true[w]); hit += (w == int(np.argmax(true)))
    return np.mean(bias), hit / trials
print("  K     n    optimism of winner's dev score   P(picked truly best)")
for K in [3, 20, 100]:
    for n in [100, 500, 2000]:
        b, h = winners_curse(K, n)
        print(f"{K:3d} {n:5d}    {b*100:+6.1f} points                   {h:.2f}")

# %% [markdown]
# **Takeaway.** With 100 candidates and 100 dev examples, the winner's dev score is ~10
# points too high and you picked the truly best prompt only a small fraction of the
# time. OPRO's 80.2 vs 71.8 is a different setup (it reports test accuracy of prompts
# found on training data, which avoids part of this bias), but the lesson for your own
# optimisation runs stands: **re-evaluate the winner on fresh data** and report a CI.
# MIPRO's periodic full evaluations and GEPA's full evaluation of accepted children are
# partial guards, not complete ones.

# %% [markdown]
# ## Problem 2 — Bootstrap few-shot + random search (DSPy)
# **Simulated LM.** Each example has a hidden "type" (0–5). The LM answers correctly with
# base probability 0.55; each demo in context **of the same type** with a *correct
# rationale* adds 0.25; a demo with a *wrong or missing rationale* adds 0.05 (format
# only). A bootstrapped demo is the LM's own output that passed the metric; with
# probability 0.15 it reached the right answer for the wrong reason (unfaithful
# rationale), and then behaves like a missing rationale.
#
# Strategies, all with k = 4 demos in context:
# * `zero-shot`; `labelled`: 4 random training examples with answers but no rationale;
# * `bootstrap + random search`: run the LM on the train set, keep passing traces, try
#   16 random 4-subsets on a 60-example dev set, keep the best; evaluate on 1,000 test
#   examples.

# %%
TYPES = 6
def lm_correct(ex_type, demos, r):
    p = 0.55
    for d_type, good_rationale in demos:
        if d_type == ex_type: p += 0.25 if good_rationale else 0.05
    return r.random() < min(p, 0.97)

def make_set(n, r): return list(r.integers(TYPES, size=n))

def evaluate(demos, data, r): return np.mean([lm_correct(t, demos, r) for t in data])

def bootstrap(train, r):
    kept = []
    for t in train:
        if lm_correct(t, [], r):                          # passed the metric
            kept.append((t, r.random() > 0.15))          # 15% unfaithful rationales
    return kept

def run(seed):
    r = np.random.default_rng(seed)
    train, dev, test = make_set(200, r), make_set(60, r), make_set(1000, r)
    out = {"zero-shot": evaluate([], test, r)}
    out["labelled (no rationale)"] = evaluate([(t, False) for t in r.choice(train, 4)], test, r)
    pool = bootstrap(train, r)
    best, best_dev = None, -1
    for _ in range(16):
        cand = [pool[i] for i in r.choice(len(pool), 4, replace=False)]
        d = evaluate(cand, dev, r)
        if d > best_dev: best, best_dev = cand, d
    out["bootstrap + random search"] = evaluate(best, test, r)
    out["  (its dev score)"] = best_dev
    return out
res = [run(s) for s in range(20)]
for k in res[0]: print(f"{k:28s} {np.mean([x[k] for x in res]):.3f}")

# %% [markdown]
# **Takeaways.** Bootstrapped demos with rationales beat both zero-shot and labelled
# demos without rationales, the DSPy result. But note the gap between the chosen
# subset's **dev** score and its **test** score: Problem 1's winner's curse again, with a
# 60-example dev set and 16 candidates. And the subsets help most when demos match the
# test example's type; random search over a 6-type mix can only cover 4 types, which is
# why demo *retrieval* per input (kNN few-shot) is a common upgrade.

# %% [markdown]
# ## Problem 3 — Bayesian (MIPRO-style) vs random search
# **Setup.** 10 instruction candidates × 10 demo-set candidates. True accuracy is
# additive: `0.5 + a_i + b_j` with a few good instructions and demo sets. Each
# evaluation is a **minibatch of 25** examples (noisy). Budget: 60 minibatch
# evaluations. MIPRO-like search: keep a running mean per instruction and per demo set
# (an additive surrogate) and pick the next pair by Thompson sampling; finally return
# the pair with the best surrogate prediction. Random search: 60 random pairs, return the
# best minibatch score.

# %%
def make_space(r):
    a = r.normal(0, 0.05, 10); a[r.integers(10)] += 0.12
    b = r.normal(0, 0.05, 10); b[r.integers(10)] += 0.10
    return a, b
def true_acc(a, b, i, j): return float(np.clip(0.5 + a[i] + b[j], 0.02, 0.98))
def mb_eval(a, b, i, j, r, n=25): return r.binomial(n, true_acc(a, b, i, j)) / n

def random_search(a, b, r, budget=60):
    best, bs = None, -1
    for _ in range(budget):
        i, j = r.integers(10), r.integers(10); s = mb_eval(a, b, i, j, r)
        if s > bs: best, bs = (i, j), s
    return best

def bayes_search(a, b, r, budget=60):
    sa, na, sb, nb = np.zeros(10), np.zeros(10), np.zeros(10), np.zeros(10)
    mu0 = 0.5
    for t in range(budget):
        # posterior draws for each component's effect (mean of residual scores, shrunk to prior)
        ma = (sa + 0.0) / (na + 1); mb = (sb + 0.0) / (nb + 1)
        da = r.normal(ma, 0.1 / np.sqrt(na + 1)); db = r.normal(mb, 0.1 / np.sqrt(nb + 1))
        i, j = int(np.argmax(da)), int(np.argmax(db))
        s = mb_eval(a, b, i, j, r) - mu0
        sa[i] += s - mb[j]; na[i] += 1; sb[j] += s - ma[i]; nb[j] += 1
    ma = sa / (na + 1); mb = sb / (nb + 1)
    return int(np.argmax(ma)), int(np.argmax(mb))

regret = {"random": [], "bayesian": []}
for seed in range(300):
    r = np.random.default_rng(seed); a, b = make_space(r)
    best = max(true_acc(a, b, i, j) for i in range(10) for j in range(10))
    for name, fn in [("random", random_search), ("bayesian", bayes_search)]:
        i, j = fn(a, b, r); regret[name].append(best - true_acc(a, b, i, j))
for k, v in regret.items():
    print(f"{k:9s} mean regret {np.mean(v)*100:4.1f} points; found the best pair {np.mean(np.array(v) < 1e-9):.0%} of the time")

# %% [markdown]
# **Takeaway.** Sharing information across pairs (an instruction's score informs every
# pair that uses it) lets the surrogate search find better configurations from the same
# 60 noisy minibatches. This works because the true objective here is **additive**; if
# instructions and demos interact strongly, an additive surrogate misleads, which is one
# reason MIPRO uses a tree-structured estimator rather than this toy.

# %% [markdown]
# ## Problem 4 — GEPA in miniature
# **Setup.** A task family needs 8 "rules" (think: "use ISO dates", "handle multiple
# events", "mask phone numbers"...). Each dev task needs a random subset of 1–3 rules; a
# prompt (a set of rules) solves a task iff it contains all the task's rules.
# **Reflective mutation** (simulated LLM): run the parent on a minibatch of 3 tasks, look
# at one failure, and add one of its missing rules; with probability 0.2 the reflection
# is wrong and adds an irrelevant rule. **Merge**: union of two parents' rules.
# Prompt length = number of rules (context bloat).
#
# A child is kept (and fully evaluated on the 12 dev tasks) only if it beats its parent
# on the minibatch. Compare under a budget of 400 task evaluations:
# * `greedy`: always mutate the candidate with the best average dev score;
# * `GEPA`: sample a parent from the per-task Pareto frontier (candidates that are best
#   on at least one task); with probability 0.3 merge two frontier candidates instead.

# %%
RULES = 8
PAIRS = {}
def make_tasks(n, r): return [frozenset(r.choice(RULES, r.integers(1, 4), replace=False).tolist()) for _ in range(n)]
def solves(p,t): return t <= p
def reflect(prompt, tasks, r):
    fails=[t for t in tasks if not solves(prompt,t)]
    if not fails: return frozenset(prompt)
    t=fails[r.integers(len(fails))]
    if r.random()<0.2: return frozenset(prompt)|{int(r.integers(RULES))}
    missing=sorted(t-prompt)
    if missing: return frozenset(prompt)|{int(r.choice(missing))}
    bad=[PAIRS[x] for x in t if x in PAIRS and PAIRS[x] in prompt]
    return frozenset(prompt)-{bad[0]}
def optimise(kind, dev, r, budget=400):
    p0=frozenset(); pool=[p0]; scores={p0:[solves(p0,t) for t in dev]}; used=len(dev)
    while used+3+len(dev)<=budget:
        if kind=="greedy":
            parent=max(reversed(pool), key=lambda p: np.mean(scores[p]))
        else:
            front=[p for p in pool if any(scores[p][k] and all(scores[p][k]>=scores[q][k] for q in pool) for k in range(len(dev)))]
            cands=front or [pool[-1]]
            if len(cands)>=2 and r.random()<0.3:
                i,j=r.choice(len(cands),2,replace=False); child=cands[i]|cands[j]; parent=cands[i]
            else:
                parent=cands[r.integers(len(cands))]; child=None
        mb=r.choice(len(dev),3,replace=False)
        if kind=="greedy" or child is None: child=reflect(parent,[dev[i] for i in mb],r)
        used+=3
        if child in scores: continue
        if sum(solves(child,dev[i]) for i in mb) > sum(solves(parent,dev[i]) for i in mb):
            scores[child]=[solves(child,t) for t in dev]; used+=len(dev); pool.append(child)
    return max(reversed(pool), key=lambda p: np.mean(scores[p]))
def run_world(label):
    out = collections.defaultdict(list)
    for seed in range(200):
        r = np.random.default_rng(seed); dev, test = make_tasks(12, r), make_tasks(300, r)
        for kind in ["greedy", "GEPA"]:
            p = optimise(kind, dev, r)
            out[kind].append((np.mean([solves(p, t) for t in dev]), np.mean([solves(p, t) for t in test]), len(p)))
    for k, v in out.items():
        print(f"{label:16s} {k:7s} dev {np.mean([x[0] for x in v]):.3f}  test {np.mean([x[1] for x in v]):.3f}  prompt length {np.mean([x[2] for x in v]):.1f}")

run_world("additive rules")

# Now make some rules conflict: rule 0 vs 1 and rule 2 vs 3 can't both be in a prompt
# (think "answer in JSON" vs "answer in prose") without breaking the tasks that need them.
PAIRS = {0: 1, 1: 0, 2: 3, 3: 2}
def make_tasks(n, r):
    out = []
    for _ in range(n):
        t = set(r.choice(RULES, r.integers(1, 4), replace=False).tolist())
        for a, b in [(0, 1), (2, 3)]:
            if a in t and b in t: t.discard(b)
        out.append(frozenset(t))
    return out
def solves(p, t):
    return t <= p and not any(x in p and PAIRS[x] in p for x in t if x in PAIRS)
run_world("conflicting rules")

# %% [markdown]
# **Takeaways (honest result).** In both toy worlds the **greedy** optimiser matches or
# beats the Pareto-based one under the same budget. Pareto selection spends evaluations
# on candidates that are best on a single task, and here progress is mostly cumulative,
# so exploiting the current best is efficient. Pareto sampling is a **diversity
# heuristic**: it should pay off when the landscape is deceptive (a candidate that is
# worse on average holds a piece you need later) or when a multi-module program lets
# merges combine different modules' improvements, which this single-prompt toy doesn't
# model. So read GEPA's gains as an empirical result on its benchmarks, check its
# ablations, and don't assume the frontier always helps. Note also the prompt length:
# both optimisers only add rules (plus wrong ones from bad reflections), never prune.

# %% [markdown]
# ## Problem 5 — GRPO advantages, dead groups, clipping, and length bias
# **(a) Advantages.** For each prompt, sample a group of G outputs, compute rewards,
# and standardise within the group.

# %%
def grpo_adv(rewards, eps=1e-6):
    r = np.asarray(rewards, float); return (r - r.mean()) / (r.std() + eps)
for rew in [[1, 0, 0, 1], [0.7, 0.6, 0.4, 0.1], [0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0, 0, 0, 0, 0]]:
    print(f"rewards {str(rew):28s} -> advantages {np.round(grpo_adv(rew), 2)}")

# %% [markdown]
# A group where every sample gets the same reward has zero advantage everywhere: **no
# learning signal**. With pass/fail rewards that happens on prompts the model always
# solves *and* on prompts it never solves. How much of a batch is wasted?

# %%
for G in [4, 8, 16]:
    for p in [0.02, 0.1, 0.5, 0.9, 0.98]:
        dead = p**G + (1 - p)**G
        print(f"G={G:2d} p(solve)={p:.2f}: P(dead group) = {dead:.2f}")
    print()

# %% [markdown]
# **Takeaway.** On hard prompts (p = 0.02) most groups of 8 are dead, so RL can't learn
# what it never samples. This is why RL needs an SFT warm start or a curriculum, and why
# later methods (e.g. DAPO's dynamic sampling) filter out dead groups.
#
# **(b) What is clipped.** The lecture said the *reward* is clipped. PPO/GRPO clip the
# **probability ratio** ρ = π_new(token)/π_old(token) to [1−ε, 1+ε] inside
# `min(ρ·A, clip(ρ)·A)`. The effect: once a token's probability has moved more than ε in
# the direction the advantage wants, the gradient for it stops.

# %%
def clipped_obj(rho, A, eps=0.2): return min(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
for A in [+1.0, -1.0]:
    print(f"A={A:+.0f}: " + "  ".join(f"ρ={rho:.1f}→{clipped_obj(rho, A):+.2f}" for rho in [0.6, 0.9, 1.0, 1.1, 1.3, 1.6]))

# %% [markdown]
# For A > 0 the objective stops growing above ρ = 1.2; for A < 0 it stops falling below
# ρ = 0.8. The flat regions have zero gradient. That is the "don't over-update on any one
# token" behaviour Michael described.
#
# **(c) Length bias (Dr. GRPO).** GRPO averages the per-token loss over each response's
# length |o|. A response with negative advantage spread over many tokens gets a smaller
# per-token penalty than a short one, so long wrong answers are penalised less, and the
# model drifts toward verbose failures.

# %%
for L in [50, 200, 800]:
    print(f"wrong answer of {L:3d} tokens, A=-1: per-token push = {-1/L:+.4f}; total = {-1.0:+.1f}  "
          f"(Dr. GRPO: per-token {-1/400:+.4f}, total {L * -1/400:+.2f})")

# %% [markdown]
# With per-response length normalisation, every wrong answer gets the same *total*
# penalty however long it is, so each token of a long wrong answer is pushed down less.
# Dr. GRPO normalises by a constant instead, so longer wrong answers receive
# proportionally more penalty. Same idea for the std division: it up-weights prompts
# whose rewards have small variance (almost always or almost never solved).

# %% [markdown]
# ## Problem 6 — SFT vs RL vs on-policy distillation, when mistakes need recovering
# **Task (toy).** Generate 6 tokens from a vocabulary of 4. The state is either
# *on-track* or *derailed*. On-track: the correct token keeps you on track; any other
# token derails you. Derailed: a special "recover" token (token 3) brings you back;
# anything else keeps you derailed. Success = on-track after the last token.
#
# **Teacher.** On-track: correct token with p = 0.97. Derailed: recover with p = 0.95.
# **Student.** A table of logits per (position, state), initialised uniform.
# * **SFT**: sample teacher sequences; cross-entropy on the teacher's tokens.
# * **RL** (REINFORCE with a group baseline): sample student sequences; reward 1 on
#   success; advantage = reward − group mean.
# * **On-policy distillation**: sample student sequences; per-token reward
#   `log π_teacher(token|state) − log π_student(token|state)` (reverse KL).
#
# Same number of sampled sequences and learning rate for all three.

# %%
V, T = 4, 6
CORRECT = [0, 1, 2, 0, 1, 2]
def teacher_probs(pos, state):
    p = np.full(V, 0.0)
    if state == 0: p[:] = 0.03 / 3; p[CORRECT[pos]] = 0.97
    else: p[:] = 0.05 / 3; p[3] = 0.95
    return p
def step(pos, state, tok):
    if state == 0: return 0 if tok == CORRECT[pos] else 1
    return 0 if tok == 3 else 1
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()

def sample(policy, r):
    s, traj = 0, []
    for pos in range(T):
        p = policy(pos, s); tok = int(r.choice(V, p=p)); traj.append((pos, s, tok)); s = step(pos, s, tok)
    return traj, s == 0

def success_rate(logits, r, n=2000):
    return np.mean([sample(lambda pos, s: softmax(logits[pos, s]), r)[1] for _ in range(n)])

def derailed_recovery(logits):
    return np.mean([softmax(logits[pos, 1])[3] for pos in range(T)])

def train(method, n_seqs=600, lr=0.5, G=8, seed=0):
    r = np.random.default_rng(seed); W = np.zeros((T, 2, V)); curve = []
    for it in range(n_seqs // G):
        if method == "SFT":
            for _ in range(G):
                traj, _ = sample(teacher_probs, r)
                for pos, s, tok in traj:
                    g = -softmax(W[pos, s]); g[tok] += 1; W[pos, s] += lr / G * g
        else:
            batch = [sample(lambda pos, s: softmax(W[pos, s]), r) for _ in range(G)]
            base = np.mean([ok for _, ok in batch])
            for traj, ok in batch:
                for pos, s, tok in traj:
                    pi = softmax(W[pos, s])
                    if method == "RL": adv = ok - base
                    else: adv = math.log(teacher_probs(pos, s)[tok]) - math.log(pi[tok])
                    g = -pi; g[tok] += 1; W[pos, s] += lr / G * adv * g
        if (it + 1) % 15 == 0: curve.append(success_rate(W, r, 500))
    return W, curve

print("success rate after 120, 240, ..., 600 sampled sequences")
for m in ["SFT", "RL", "on-policy distill"]:
    W, curve = train(m)
    print(f"{m:18s} {' '.join(f'{c:.2f}' for c in curve)}   P(recover | derailed) = {derailed_recovery(W):.2f}")
print(f"{'teacher':18s} {success_rate(np.log(np.stack([[teacher_probs(p, s) for s in (0, 1)] for p in range(T)])), rng):.2f}")

# %% [markdown]
# **Takeaways.**
# * **On-policy distillation** is best at every budget and learns recovery best
#   (P(recover | derailed) ≈ 0.76): it trains on the states the *student* visits,
#   including its own derailments, with a dense per-token signal. That is the chess-coach
#   analogy in numbers.
# * **SFT** learns the on-track path quickly but rarely sees derailed states (the teacher
#   derails only 3% of the time per token), so its recovery stays weak.
# * **RL** catches up on success rate by ~600 sequences, mostly by learning not to
#   derail; its recovery is the weakest, because once the policy stays on track, recovery
#   situations (and their rewards) become rare.
# * Caveats: in this toy a uniform policy already succeeds ~25% of the time, so RL's
#   reward isn't sparse; with a larger vocabulary it would be (exercise 6). And this toy
#   rewards the teacher's exact behaviour: in real tasks, a teacher's log-probs on a
#   student's unusual-but-valid path can penalise good alternatives.

# %% [markdown]
# ## Problem 7 — Auto-research on a noisy metric
# **Setup.** An agent proposes 150 changes to a training script. Each change has a true
# effect on validation loss drawn from N(0, 0.004) (half help, half hurt), but 30% of
# proposals are pure noise (changing the seed, reordering data): true effect 0. A run's
# loss is measured with noise sd 0.01.
# * `single run`: run once; accept if the loss beats the best logged loss.
# * `5 seeds + margin`: run 5 seeds; accept only if the mean beats the incumbent by a
#   2-standard-error margin; then **re-measure** the new incumbent on fresh seeds rather
#   than keeping the lucky number.
# We compare the improvement the log claims with the true improvement.

# %%
def autoresearch(policy, steps=150, noise=0.01, eff_sd=0.004, seed=0):
    r = np.random.default_rng(seed)
    true_loss = 3.000
    k = 1 if policy == "single run" else 5
    best_measured = true_loss + r.normal(0, noise, k).mean()
    accepted, seed_hacks = 0, 0
    for _ in range(steps):
        is_seed = r.random() < 0.3
        eff = 0.0 if is_seed else r.normal(0, eff_sd)
        m = true_loss + eff + r.normal(0, noise, k).mean()
        margin = 0 if policy == "single run" else 2 * noise * math.sqrt(2 / k)
        if m < best_measured - margin:
            true_loss += eff; accepted += 1; seed_hacks += is_seed
            # single run keeps the (lucky) measurement; the careful policy re-measures fresh
            best_measured = m if policy == "single run" else true_loss + r.normal(0, noise, k).mean()
    return 3.000 - best_measured, 3.000 - true_loss, accepted, seed_hacks

for pol in ["single run", "5 seeds + margin"]:
    res = np.array([autoresearch(pol, seed=s) for s in range(200)])
    print(f"{pol:18s} logged improvement {res[:,0].mean():+.4f}   real improvement {res[:,1].mean():+.4f}   "
          f"accepted {res[:,2].mean():4.1f} (of which seed/noise changes {res[:,3].mean():.1f})")

# %% [markdown]
# **Takeaway.** The single-run loop makes more real progress in this setting (it
# accepts more changes, and half of all proposals genuinely help), but its log claims
# about **3× the improvement it actually achieved**, and it accepts seed changes as
# "discoveries". The careful loop's log is close to the truth and almost never accepts a
# seed change, at the cost of slower progress. Which you want depends on whether you will
# *trust the log*: if a human or a paper will read "found a 0.037 improvement", the
# careful loop is the honest one. Either way, **the agent is only as good as the
# acceptance test you give it**, the lecture's closing point made concrete.
