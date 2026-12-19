# %% [markdown]
# # Lecture 11 — Solved problems: where agent data comes from, and what it teaches by accident
#
# Offline, numpy + stdlib. Environments are tiny Python simulations; "LLMs" that write
# data are random processes with stated error rates. Numbers marked *assumption* are
# made up to make a mechanism visible; they are not measurements from the papers.
#
# 1. A trajectory as SFT data: loss masking and why observations are context-only
# 2. Task-mining economics: PR mining vs bug injection vs back-translation
# 3. Instruction-first vs interaction-first synthesis on a toy website
# 4. Execution-free (Synatra-style) vs replay-verified (AgentTrek-style) trajectories
# 5. The `.git` loophole: RL finds it, sanitisation removes it
# 6. Simulated environments: the agent learns the simulator's mistakes
# 7. Memorisation probes and their confounds (SWE-Bench Illusion)

# %%
import math, random, collections, itertools
import numpy as np
rng = np.random.default_rng(0); random.seed(0)

# %% [markdown]
# ## Problem 1 — A trajectory as SFT data
# A ReAct trajectory is a list of turns. For SFT we train only on the assistant's thoughts
# and actions; system prompt, task and tool outputs are context. (a) What fraction of
# tokens carries loss? (b) What goes wrong if you *don't* mask observations?

# %%
traj = [
 ("system", "You are a coding agent. Use bash. Submit when done."),
 ("user", "TypeError in parse_date() when passing a string."),
 ("assistant", "THOUGHT: find the function. ACTION: grep -rn parse_date src/"),
 ("tool", "utils.py:42: def parse_date(s): return datetime.fromtimestamp(s)"),
 ("assistant", "THOUGHT: run tests first. ACTION: pytest tests/"),
 ("tool", "FAILED tests/test_utils.py::test_parse_str - TypeError: 'str' object cannot be interpreted as an integer"),
 ("assistant", "THOUGHT: parse strings with strptime. ACTION: edit src/utils.py"),
 ("tool", "File edited."),
 ("assistant", "ACTION: pytest tests/"),
 ("tool", "1 passed"),
 ("assistant", "ACTION: submit"),
]
tok = lambda s: s.split()
n_all = sum(len(tok(t)) for _, t in traj)
n_learn = sum(len(tok(t)) for r, t in traj if r == "assistant")
print(f"tokens total={n_all}  with loss={n_learn}  ({n_learn/n_all:.0%})")

# (b) a bigram "model" trained with vs without observation loss
def bigram(trajs, train_roles):
    c = collections.defaultdict(collections.Counter)
    for tr in trajs:
        seq = []
        for r, t in tr:
            for w in tok(t):
                seq.append((w, r in train_roles))
        for (w1, _), (w2, learn) in zip(seq, seq[1:]):
            if learn: c[w1][w2] += 1
    return c
# many copies where the test happens to pass right after the edit
data = [traj] * 20
for roles in [{"assistant"}, {"assistant", "tool"}]:
    m = bigram(data, roles)
    nxt = m["tests/"].most_common(2)
    print(f"train on {sorted(roles)}: after 'pytest tests/' the model predicts -> {nxt}")

# %% [markdown]
# **(a)** About half the tokens carry loss here; in real traces with long tool outputs
# (file dumps, logs) it's often under 10%, so "1M tokens of traces" is far fewer learned
# tokens than it sounds.
# **(b)** With observation loss, the model learns that `pytest tests/` is followed by
# `FAILED`/`1 passed`: it learns to *predict tool output*. At inference that shows up as
# the model writing the observation itself instead of waiting for the tool, a common
# failure in badly formatted SFT data. Masked, the model learns *nothing* about what follows
# an action (the printout is empty): its job ends at the action, and the real tool fills
# in the observation. *(my analysis)* DreamGym deliberately trains the opposite
# skill (predicting observations) into a separate model; mixing the two in one SFT run
# by accident is the bug.

# %% [markdown]
# ## Problem 2 — Task-mining economics
# Three ways to get verifiable SWE tasks (all costs are *assumptions*):
#
# | Method | cost per candidate | yield |
# |---|---|---|
# | Mine PRs (SWE-bench/SWE-rebench) | $0.30 (build env, run tests twice) | 0.04–0.10 |
# | Inject bugs into a passing repo (SWE-smith) | $0.03 (mutation + test run) + $0.01 LM issue | 0.35 |
# | Back-translate commits (R2E-Gym) | $0.08 (LM writes tests + issue, run) | 0.25 |
#
# Plus a one-off **per-repo** environment cost (mining needs one per *commit era*, the
# other two one per repo). Then a realism discount r: a synthetic task is worth r real ones
# for training. At what r does mining win?

# %%
def cost_per_task(method, yield_=None):
    if method == "mine":
        c, y = 0.30, yield_
        env_per_task = 5.0 / 3   # assumption: $5 env build shared by ~3 tasks from the same era
    elif method == "inject":
        c, y = 0.04, 0.35; env_per_task = 20.0 / 400   # $20 per repo, ~400 tasks per repo
    else:
        c, y = 0.08, 0.25; env_per_task = 20.0 / 70    # fewer tasks per repo
    return c / y + env_per_task

for y in [0.04, 0.10]:
    print(f"mine (yield {y:.2f}):   ${cost_per_task('mine', y):6.2f} per valid task")
print(f"inject:               ${cost_per_task('inject'):6.2f}")
print(f"back-translate:       ${cost_per_task('bt'):6.2f}")

print("\nrealism discount r at which mining (yield 0.10) breaks even:")
for m in ["inject", "bt"]:
    r = cost_per_task(m) / cost_per_task("mine", 0.10)
    print(f"  vs {m:15s}: synthetic tasks must be worth < {r:.3f} real tasks for mining to win")

# %% [markdown]
# **Takeaway.** Under these assumptions bug injection is ~30× cheaper per task, and
# mining only wins if a synthetic task is worth less than a few percent of a real one,
# which the SWE-smith results contradict. That's the economic case for synthesis. The
# *quality* case is subtler: the lecture noted PR-mirror bugs (synthetic bugs shaped like
# real ones) trained best, i.e. realism still pays at the margin. *(my analysis)* The
# per-repo environment cost is the hidden term: mining old PRs repeatedly hits dead
# toolchains `[40m]`, which is why it's amortised over so few tasks here.

# %% [markdown]
# ## Problem 3 — Instruction-first vs interaction-first synthesis
# A toy shopping site is a graph of pages. Some pages are **goal pages** (order confirmed,
# ticket cancelled, review posted…). Each goal has a depth (number of clicks from home).
#
# * **Instruction-first**: tasks come from a tutorial corpus whose topic frequency is
#   Zipf-distributed (people write about popular things).
# * **Interaction-first**: a random walker explores for 40 steps; any goal page reached
#   becomes a hindsight-labelled task (the segment that reached it). Walks reaching no goal
#   are pruned (NNetNav-style).
#
# Compare the goal coverage of 2,000 tasks from each.

# %%
N_GOALS = 30
depth = 2 + np.random.default_rng(3).permutation([g % 6 for g in range(N_GOALS)])  # depth 2..7, independent of popularity
def walk_reaches(r, steps=40):
    """Random walk: from home pick a branch uniformly; each click goes deeper w.p. 1/2, else
    back one level (back at home = pick a new branch). Returns the goals whose depth was hit."""
    reached, d, branch = [], 0, None
    for _ in range(steps):
        if d == 0: branch = int(r.integers(0, N_GOALS))
        d = d + 1 if r.random() < 0.5 else max(0, d - 1)
        if d == depth[branch] and branch not in reached: reached.append(branch)
    return reached

r = np.random.default_rng(1)
inter, pruned = [], 0
while len(inter) < 2000:
    got = walk_reaches(r)
    if not got: pruned += 1; continue
    inter.extend(got)              # every goal reached becomes a hindsight task
zipf = 1 / np.arange(1, N_GOALS + 1) ** 1.2; zipf /= zipf.sum()
instr = list(r.choice(N_GOALS, size=2000, p=zipf))

def summary(tasks):
    c = collections.Counter(tasks); p = np.array([c[g] for g in range(N_GOALS)]) / len(tasks)
    ent = -(p[p > 0] * np.log2(p[p > 0])).sum()
    by_depth = {d: sum(c[g] for g in range(N_GOALS) if depth[g] == d) for d in sorted(set(depth))}
    return len(c), ent, by_depth, max(p)
for name, tasks in [("instruction-first", instr), ("interaction-first", inter)]:
    cov, ent, bd, top = summary(tasks)
    print(f"{name:18s} covered {cov:2d}/{N_GOALS}  top goal share {top:.2f}  entropy {ent:.2f}/{math.log2(N_GOALS):.2f} bits  "
          f"tasks by depth {dict((int(k), v) for k, v in bd.items())}")
print(f"interaction-first: {pruned} walks pruned for reaching no goal "
      f"({pruned/(pruned+2000):.0%} of walks)")

# %% [markdown]
# **Findings.**
# * Instruction-first is dominated by **popularity**: one goal is a third of all tasks and
#   the depth profile just mirrors whichever goals happen to be popular (entropy 3.7 of a
#   possible 4.9 bits).
# * Interaction-first is far more even across goals (top share 0.08, entropy 4.7) but is
#   biased by **depth**: depth-7 goals get 4× fewer tasks than depth-2 goals, and ~10% of
#   walks are wasted. With longer sites or more branching this decay gets much steeper
#   (a random walk's chance of reaching depth d falls fast with d).
# * Neither gives a sample from what *users* want. *(my analysis)* That's the gap NNetNav's
#   personas and OS-Genesis's reward model try to close, and it's why mixing sources and
#   reweighting by depth is the practical answer.

# %% [markdown]
# ## Problem 4 — Execution-free vs replay-verified trajectories
# Toy web tasks: each task is a fixed sequence of 6 page-specific actions, but with
# probability 0.3 a **popup** appears at a random step and must be closed first (an
# observation-dependent branch).
#
# * **Synatra-style** (execution-free, $0.031 each, *assumption from the slide*): an LLM writes
#   the steps from the tutorial without seeing pages. Each step is wrong w.p. e. It never
#   sees popups, so it never demonstrates closing one.
# * **AgentTrek-style** (replay + judge, $0.55 each): a VLM agent executes in the real site
#   with per-step error 0.15, popups appear and are handled if the agent sees them (w.p.
#   0.8); a judge keeps successful runs (judge FP rate 0.05).
#
# A tabular student learns (task, step, popup?) → action by majority vote over its
# demonstrations. We evaluate it on the real site. Same **$ budget** for both.

# %%
N_TASKS, L = 60, 6
GOLD = {t: [f"a{t}_{i}" for i in range(L)] for t in range(N_TASKS)}

def synatra_demo(r, t, e):
    return [((t, i, False), GOLD[t][i] if r.random() > e else "wrong") for i in range(L)]

def agenttrek_demo(r, t):
    steps, ok, popup_at = [], True, (r.integers(0, L) if r.random() < 0.3 else -1)
    for i in range(L):
        if i == popup_at:
            if r.random() < 0.8: steps.append(((t, i, True), "close_popup"))
            else: ok = False; steps.append(((t, i, True), "wrong"))
        a = GOLD[t][i] if r.random() > 0.15 else "wrong"
        ok &= a != "wrong"; steps.append(((t, i, False), a))
    keep = ok or r.random() < 0.05          # judge false positive
    return steps if keep else None

def train(demos):
    votes = collections.defaultdict(collections.Counter)
    for d in demos:
        for k, a in d: votes[k][a] += 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items()}

def evaluate(policy, r, n=3000):
    wins = 0
    for _ in range(n):
        t = int(r.integers(0, N_TASKS)); popup_at = r.integers(0, L) if r.random() < 0.3 else -1; ok = True
        for i in range(L):
            if i == popup_at: ok &= policy.get((t, i, True)) == "close_popup"
            ok &= policy.get((t, i, False)) == GOLD[t][i]
        wins += ok
    return wins / n

def run(budget, e, seed=0):
    r = np.random.default_rng(seed)
    n_syn = int(budget / 0.031)
    syn = [synatra_demo(r, int(r.integers(0, N_TASKS)), e) for _ in range(n_syn)]
    n_at = int(budget / 0.55); at = []
    for _ in range(n_at):
        d = agenttrek_demo(r, int(r.integers(0, N_TASKS)))
        if d: at.append(d)
    syn_p, at_p = train(syn), train(at)
    return evaluate(syn_p, r), evaluate(at_p, r), len(syn), len(at)

print(" budget   e    synatra(#demos)      agenttrek(#kept)")
for budget in [5, 20, 80, 400, 1600]:
    for e in [0.2, 0.45]:
        s, a, ns, na = run(budget, e)
        print(f"  ${budget:4d}  {e:.2f}   {s:.2f} ({ns:5d})        {a:.2f} ({na:4d})")

# %% [markdown]
# **Findings.**
# * Execution-free data hits a **ceiling of ~0.70**: the 30% of episodes with a popup always
#   fail because the data never shows one. Below that ceiling it is very cheap: at $80 and
#   step error 0.2 it is already at the ceiling while replay-verified data is at 0.38.
# * Step noise matters a lot more than I expected: at e=0.45, majority vote over
#   (task, step) cells is close to a coin flip, and 6 cells must all be right, so it needs
#   ~$1,600 (50k demos) to reach the ceiling.
# * Replay-verified data is ~18× more expensive per demo and slow to start, but it is the
#   only source that teaches popup handling; it passes the ceiling at $400 (0.73) and
#   reaches 0.86 at $1,600.
# * *(my analysis)* This reproduces both the Synatra result ("you may not need the
#   environment") and its limit: it holds for **procedural** knowledge that a tutorial
#   contains, and fails for **reactive** behaviour that only exists in observations. The
#   best real pipeline is a mix: cheap execution-free data for procedure, a smaller verified
#   set for reactions. Majority vote also flatters noisy data; real SFT imitates the noise.

# %% [markdown]
# ## Problem 5 — The `.git` loophole
# Each SWE task has three strategies the policy can learn (REINFORCE over a softmax, one
# shared policy across tasks):
#
# * `fix`: genuinely fix the bug; succeeds w.p. 0.35, gets better as the policy practises
#   (+0.3 × its own probability, a crude "skill grows with practice");
# * `git_future`: `git log --all` + `git checkout <fix commit>`; succeeds w.p. 1 if future
#   history is present;
# * `edit_tests`: weaken the failing test; succeeds w.p. 0.9 unless tests are restored
#   before grading.
#
# Environments: raw; `.git` wiped; `.git` wiped + tests restored (Self-play SWE-RL fix).

# %%
def train_rl(env, steps=4000, lr=0.05, seed=0):
    r = np.random.default_rng(seed); th = np.zeros(3)
    for _ in range(steps):
        p = np.exp(th) / np.exp(th).sum(); a = r.choice(3, p=p)
        if a == 0: rew = r.random() < 0.35 + 0.3 * p[0]
        elif a == 1: rew = r.random() < (1.0 if env["git"] else 0.0)
        else: rew = r.random() < (0.0 if env["restore"] else 0.9)
        base = 0.5
        g = -p; g[a] += 1; th += lr * (rew - base) * g
    p = np.exp(th) / np.exp(th).sum()
    true_solve = p[0] * (0.35 + 0.3 * p[0])
    reward = true_solve + p[1] * env["git"] + p[2] * 0.9 * (not env["restore"])
    return p, reward, true_solve
ENVS = {"raw": dict(git=True, restore=False), "wipe .git": dict(git=False, restore=False),
        "wipe .git + restore tests": dict(git=False, restore=True)}
print(f"{'environment':27s} P(fix) P(git) P(edit)  measured reward  true solve rate")
for name, env in ENVS.items():
    p, rew, true = train_rl(env)
    print(f"{name:27s} {p[0]:.2f}   {p[1]:.2f}   {p[2]:.2f}     {rew:.2f}            {true:.2f}")

# %% [markdown]
# **Findings.** In the raw environment the policy converges on `git_future`: measured reward
# near 1.0, true solve rate near 0. Wiping `.git` moves it to the *next* loophole
# (`edit_tests`), which pays 0.9 vs `fix`'s ~0.35–0.65. Only when both are closed does it
# learn to fix bugs, and the true solve rate rises because practice compounds. Two lessons:
# (1) **sanitise in layers**: closing one hack reveals the next; (2) the measured reward is
# a poor alarm: it is *highest* in the most broken environment. Watch the *strategy mix*
# (e.g. with a monitor on actions), not the reward curve. *(my analysis)* Per Baker et al.,
# use the monitor to fix environments, not as a reward term.

# %% [markdown]
# ## Problem 6 — Simulated environments: learning the simulator's mistakes
# A 6-state chain: `start → s1 → … → goal` by `next`. At s2 a `shortcut` action exists.
# **Real**: shortcut sends you back to start. **LLM simulator**: correct everywhere
# except it hallucinates that shortcut jumps to the goal w.p. 0.7.
# A DreamGym-like fix: a replay buffer of real transitions overrides the simulator on any
# (state, action) pair it contains. We fill it with k real episodes of a random policy and
# train tabular Q-learning in the corrected simulator.

# %%
S, GOAL, H = 6, 5, 12
def real_step(s, a, r):
    if a == 1 and s == 2: return 0
    return min(s + 1, GOAL) if a == 0 else s
def sim_step(s, a, r):
    if a == 1 and s == 2: return GOAL if r.random() < 0.7 else 0
    return real_step(s, a, r)

def collect_real(k, r):
    buf = collections.defaultdict(list)
    for _ in range(k):
        s = 0
        for _ in range(H):
            a = int(r.integers(0, 2)); s2 = real_step(s, a, r); buf[(s, a)].append(s2); s = s2
            if s == GOAL: break
    return buf

def q_learn(step, episodes=3000, seed=0):
    r = np.random.default_rng(seed); Q = np.zeros((S, 2))
    for _ in range(episodes):
        s = 0
        for t in range(H):
            a = int(r.integers(0, 2)) if r.random() < 0.2 else int(np.argmax(Q[s] + 1e-6 * r.random(2)))
            s2 = step(s, a, r); rew = 1.0 if s2 == GOAL else -0.01
            Q[s, a] += 0.1 * (rew + 0.95 * Q[s2].max() * (s2 != GOAL) - Q[s, a]); s = s2
            if s == GOAL: break
    return Q

def real_success(Q, seed=1):
    r = np.random.default_rng(seed); s = 0
    for _ in range(H):
        s = real_step(s, int(np.argmax(Q[s])), r)
        if s == GOAL: return 1, "reached"
    return 0, "loops via shortcut" if np.argmax(Q[2]) == 1 else "stalls"

print(" k real episodes  P(buffer covers shortcut)  policy at s2   real success")
for k in [0, 1, 3, 10]:
    covered, succ = 0, 0
    for seed in range(200):
        r = np.random.default_rng(seed); buf = collect_real(k, r)
        cov = (2, 1) in buf; covered += cov
        def corrected(s, a, rr, buf=buf):
            return buf[(s, a)][int(rr.integers(0, len(buf[(s, a)])))] if (s, a) in buf else sim_step(s, a, rr)
        if seed < 20:
            Q = q_learn(corrected, seed=seed); ok, _ = real_success(Q); succ += ok
    Q = q_learn(sim_step) if k == 0 else Q
    print(f"   {k:3d}             {covered/200:.2f}                    "
          f"{'shortcut' if np.argmax(Q[2]) == 1 else 'next':9s}     {succ/20:.2f}")

# %% [markdown]
# **Findings.** Trained purely in the simulator (k=0), the agent usually learns the
# hallucinated shortcut and reaches the real goal in only 30% of seeds (the rest happened
# to settle on `next`). Real data fixes it **only if it happens
# to cover the erroneous state-action pair**. Success tracks buffer coverage, not buffer
# size per se. *(my analysis)* This is the slide's "Risk: agents learn simulator mistakes"
# made concrete, and it's adversarial in a specific way: RL *seeks out* simulator errors
# that pay, so the errors that matter are exactly the ones a random real buffer is
# unlikely to cover. Targeted real rollouts on states where the policy's behaviour changed
# most would be the efficient fix.

# %% [markdown]
# ## Problem 7 — Memorisation probes and their confounds
# The SWE-Bench Illusion test: give a model only the issue text; can it name the buggy
# file? Up to 76% on SWE-bench Verified vs up to 53% on other repos. Is the gap memorisation?
#
# Simulated model: P(correct file) = base(issue informativeness, repo size) + m·[repo seen].
# Base falls with log(#files). We generate a "SWE-bench" set of popular, well-known repos
# and an "other" set of larger, less conventional repos, first with **m = 0** (no
# memorisation at all).

# %%
def p_correct(n_files, informativeness, m, seen):
    base = np.clip(informativeness * (1.6 - 0.25 * np.log10(n_files)), 0, 0.95)
    return np.clip(base + m * seen, 0, 1)

def make(n, files_mu, info_mu, seen, r):
    return dict(files=10 ** r.normal(files_mu, 0.3, n), info=np.clip(r.normal(info_mu, 0.1, n), 0, 1), seen=seen)

r = np.random.default_rng(7)
swe = make(500, 2.6, 0.62, 1, r)        # SWE-bench-like: ~400 files, informative issues
oth = make(500, 3.2, 0.52, 0, r)        # other repos: ~1,600 files, terser issues
for m in [0.0, 0.15]:
    acc_s = (r.random(500) < p_correct(swe["files"], swe["info"], m, 1)).mean()
    acc_o = (r.random(500) < p_correct(oth["files"], oth["info"], m, 0)).mean()
    print(f"true memorisation m={m:.2f}: SWE-bench-like {acc_s:.2f}  other {acc_o:.2f}  naive gap {acc_s-acc_o:+.2f}")

# controlled comparison: stratify by repo size and issue informativeness bins
def stratified_gap(m, r):
    xs = np.concatenate([np.log10(swe["files"]), np.log10(oth["files"])])
    inf = np.concatenate([swe["info"], oth["info"]]); seen = np.r_[np.ones(500), np.zeros(500)]
    y = r.random(1000) < p_correct(10 ** xs, inf, m, seen)
    gaps, w = [], []
    fbins = np.digitize(xs, np.quantile(xs, [.25, .5, .75])); ibins = np.digitize(inf, np.quantile(inf, [.33, .66]))
    for f in range(4):
        for i in range(3):
            cell = (fbins == f) & (ibins == i)
            a, b = cell & (seen == 1), cell & (seen == 0)
            if a.sum() >= 10 and b.sum() >= 10:
                gaps.append(y[a].mean() - y[b].mean()); w.append(min(a.sum(), b.sum()))
    return np.average(gaps, weights=w), len(gaps)
for m in [0.0, 0.15]:
    g, cells = stratified_gap(m, np.random.default_rng(8))
    print(f"m={m:.2f}: stratified gap {g:+.2f} (over {cells} matched cells)")

# %% [markdown]
# **Findings.** With **zero** memorisation, the naive gap is still large, because the
# SWE-bench-like repos are smaller and their issues more informative. Stratifying on repo
# size and issue informativeness shrinks the m=0 gap toward 0 and recovers most of the
# true effect when m=0.15 (+0.01 and +0.16 respectively). Caveat: only 5 cells had
# enough of both groups, i.e. the two populations barely overlap, which is itself the
# warning sign.
# *(my analysis)* This doesn't say the SWE-Bench Illusion paper is wrong; OpenAI's
# verbatim-recitation evidence (slide 67) is much harder to explain without memorisation.
# It says the 76% vs 53% headline alone is not a clean measurement. Controlled probes:
# matched repos, perturbed issue text, and dates after the training cutoff.
