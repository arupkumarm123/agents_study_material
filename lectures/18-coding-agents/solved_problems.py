# %% [markdown]
# # Lecture 18 — Solved problems: grading code, harness interventions, and test-time compute
#
# Offline, numpy + stdlib. Problems 1 and 3 run **real code**; the others simulate agents
# with *assumed* parameters.
#
# 1. Similarity vs execution: a mini CodeBLEU-style score ranks a wrong program first
# 2. pass@k, pass^k and best-of-n with an imperfect selector (CodeMonkeys-style)
# 3. A line-range edit tool with a syntax guard: what it catches and what it can't
# 4. Workflow (Agentless-style) vs agent loop as model capability grows
# 5. History management: keep or drop failed actions?
# 6. Live, contamination-free benchmarks: how many monthly tasks do you need?

# %%
import ast, math, random, re, collections, textwrap
import numpy as np
rng = np.random.default_rng(0); random.seed(0)

# %% [markdown]
# ## Problem 1 — Similarity vs execution
# Score three factorial implementations against a reference by (a) a token n-gram
# overlap score (a crude stand-in for BLEU/CodeBLEU) and (b) execution on tests.

# %%
reference = """
def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n - 1)
"""
candidates = {
    "B (looks like ref, wrong base case)": """
def factorial(n):
    if n == 1:
        return 1
    return n * factorial(n - 1)
""",
    "A (iterative, correct)": """
def factorial(n):
    result = 1
    for k in range(2, n + 1):
        result *= k
    return result
""",
    "C (math.prod, correct)": """
import math
def factorial(n):
    return math.prod(range(1, n + 1))
""",
}
def toks(code): return re.findall(r"[A-Za-z_]\w*|\d+|\S", code)
def ngram_score(cand, ref, N=4):
    c, r = toks(cand), toks(ref); precisions = []
    for n in range(1, N + 1):
        cg = collections.Counter(tuple(c[i:i+n]) for i in range(len(c)-n+1))
        rg = collections.Counter(tuple(r[i:i+n]) for i in range(len(r)-n+1))
        overlap = sum(min(v, rg[k]) for k, v in cg.items())
        precisions.append((overlap + 1) / (sum(cg.values()) + 1))
    bp = min(1.0, math.exp(1 - len(r) / max(len(c), 1)))
    return bp * math.exp(np.mean(np.log(precisions)))
def run_tests(code):
    ns = {}
    try:
        exec(code, ns); f = ns["factorial"]
        tests = [(0, 1), (1, 1), (5, 120), (10, 3628800)]
        return sum(1 for x, y in tests if _safe(f, x) == y) / len(tests)
    except Exception as e:
        return 0.0
def _safe(f, x):
    try: return f(x)
    except RecursionError: return "RecursionError"
for name, code in candidates.items():
    print(f"{name:38s} n-gram score {ngram_score(code, reference):.2f}   tests passed {run_tests(code):.2f}")

# %% [markdown]
# **Answer.** The wrong candidate B scores highest on surface similarity (it differs by one
# character) yet fails `factorial(0)` (infinite recursion). The two correct candidates
# score low because they're written differently. As a *reward*, similarity would push a
# model toward copying the reference style, not toward correctness — the lecture's first
# observation [22m]. Execution has its own failure mode (weak tests), but its errors are
# about *coverage*, not *style*.

# %% [markdown]
# ## Problem 2 — pass@k, pass^k, and best-of-n with a selector
# 300 tasks with per-task solve probability p_i from a mixture (many near 0, some mid,
# some high — *assumption*). (a) Plot pass@k and pass^k for k = 1..100. (b) In deployment
# you can't submit k answers; you sample n and a selector picks one. The selector picks a
# correct candidate with probability s when at least one exists (and must pick something).
# What does best-of-n achieve for s = 1.0, 0.7, 0.4?

# %%
T = 300
p = np.concatenate([rng.beta(0.3, 6, 150), rng.beta(2, 3, 100), rng.beta(8, 2, 50)])
for k in [1, 5, 10, 100]:
    pass_at = np.mean(1 - (1 - p) ** k); pass_hat = np.mean(p ** k)
    print(f"k={k:3d}: pass@k {pass_at:.3f}   pass^k {pass_hat:.3f}")
print()
def best_of_n(n, s, r, reps=20):
    res = []
    for _ in range(reps):
        any_ok = r.random((T, n)) < p[:, None]
        has = any_ok.any(1)
        frac = any_ok.mean(1)
        # selector: with prob s picks a correct one if any; otherwise picks uniformly at random
        pick_correct = np.where(has, np.where(r.random(T) < s, 1.0, r.random(T) < frac), 0.0)
        res.append(pick_correct.mean())
    return np.mean(res)
r = np.random.default_rng(1)
for s in [1.0, 0.7, 0.4]:
    print(f"selector accuracy s={s}: " + ", ".join(f"n={n}: {best_of_n(n, s, r):.3f}" for n in [1, 5, 20, 100]))

# %% [markdown]
# **Answer.** pass@100 is far above pass@1 while pass^k collapses — the gap between
# "can ever solve" and "reliably solves" that motivated RL on rollouts [36m]. With a
# perfect selector (s = 1), best-of-n equals pass@n; with a realistic selector, most of the
# pass@n headroom is lost, because the selector falls back to random picks among mostly
# wrong candidates. CodeMonkeys-style systems are therefore bottlenecked by **selection**
# (often LLM judges or generated tests), and their cost grows linearly in n.

# %% [markdown]
# ## Problem 3 — A guarded line-range edit tool (real code)
# Implement `edit(lines, start, end, new)` replacing lines start..end (1-indexed,
# **inclusive**). Simulate a model that confuses inclusive/exclusive bounds 30% of the
# time (passes end+1 or end−1). Guard: reject edits whose result fails `ast.parse`.
# How many bad edits does the guard catch, and how many slip through as *valid but wrong*?

# %%
SRC = textwrap.dedent("""\
    def area(shape, a, b=None):
        if shape == "square":
            return a * a
        if shape == "rect":
            return a * b
        if shape == "circle":
            return 3.14159 * a * a
        raise ValueError(shape)
    """).splitlines()
def edit(lines, start, end, new): return lines[:start-1] + new + lines[end:]
def parses(lines):
    try: ast.parse("\n".join(lines)); return True
    except SyntaxError: return False
def behaves(lines):
    ns = {}; exec("\n".join(lines), ns); f = ns["area"]
    try:
        return (f("square", 2) == 4 and f("rect", 2, 3) == 6 and abs(f("circle", 1) - 3.141592653589793) < 1e-9)
    except Exception: return False
def keeps_contract(lines):                         # behaviour the visible tests don't check
    ns = {}; exec("\n".join(lines), ns)
    try: ns["area"]("hexagon", 1); return False
    except ValueError: return True
    except Exception: return False
# Intended edit: fix the circle constant (lines 6-7)
target_new = ['    if shape == "circle":', '        return 3.141592653589793 * a * a']
r = random.Random(3); outcomes = collections.Counter()
for _ in range(1000):
    s, e = 6, 7
    if r.random() < 0.3:
        s, e = r.choice([(6, 8), (6, 6), (5, 7), (7, 7), (6, 9)])   # off-by-one confusions
    out = edit(SRC, s, e, target_new)
    if not parses(out): outcomes["blocked by syntax guard"] += 1
    elif not behaves(out): outcomes["parses, fails tests"] += 1
    elif keeps_contract(out): outcomes["correct"] += 1
    else: outcomes["passes tests, silently broke contract"] += 1
print(dict(outcomes))
for s, e in [(6, 8), (6, 6), (5, 7), (7, 7), (6, 9)]:
    out = edit(SRC, s, e, target_new)
    print(f"  edit lines {s}-{e}: parses={parses(out)}, passes tests={parses(out) and behaves(out)}, "
          f"keeps ValueError contract={parses(out) and keeps_contract(out)}")

# %% [markdown]
# **Answer.** Of the five confusions, the syntax guard blocks two (5–7 and 7–7, which
# break the block structure) — about 12% of all edits. The other three parse **and pass
# the visible tests**: (6–6) leaves an unreachable duplicate `return`, harmless here, while
# (6–8) and (6–9) silently delete `raise ValueError(shape)`, so unknown shapes now return
# `None`. Neither the linter nor the tests notice; only the extra contract check does. Over 1,000
# simulated edits: 744 correct, 121 blocked, 135 (13.5%) pass everything visible but are wrong. So linter guards reduce the
# most common failure (syntax errors, the "17 closing braces" trajectory [52m]) but are not
# a correctness check — you still need tests after edits. Also note the guard's
# side effect: an agent that keeps proposing the same bad edit gets stuck in a loop unless
# the rejection message shows the resulting code.

# %% [markdown]
# ## Problem 4 — Workflow vs agent
# A fixed workflow (localise → repair → validate) succeeds with probability
# L(c)·R(c)·V where c is model capability, and can't recover from a wrong localisation.
# An agent loop gets up to 30 steps; each step it makes progress with probability g(c)
# but goes off-track with probability d(c); off-track agents recover with probability
# rec(c). Functional forms are *assumptions*. Compare success and cost (tokens ∝ steps)
# across capabilities.

# %%
sig = lambda x: 1 / (1 + np.exp(-x))
def workflow(c): return sig(1.2 * c - 0.5) * sig(1.0 * c - 0.8) * 0.95, 3.0
def agent(c, r, n=4000, budget=30, need=6):
    g, d, rec = sig(c - 1.0) * 0.6, 0.15 * sig(-c + 1), sig(c - 0.5) * 0.5
    ok, steps = 0, []
    for _ in range(n):
        prog, off, t = 0, False, 0
        while t < budget and prog < need:
            t += 1
            if off:
                if r.random() < rec: off = False
            elif r.random() < d: off = True
            elif r.random() < g: prog += 1
        ok += prog >= need; steps.append(t)
    return ok / n, np.mean(steps)
r = np.random.default_rng(4)
print(f"{'capability':>10s} {'workflow':>9s} {'agent':>7s} {'agent cost (steps)':>19s}")
for c in [-1, 0, 1, 2, 3]:
    w, wc = workflow(c); a, ac = agent(c, r)
    print(f"{c:10d} {w:9.3f} {a:7.3f} {ac:19.1f}")

# %% [markdown]
# **Answer.** Under these assumptions the workflow is ahead only for weak models (c ≤ 0),
# where both are poor; from c = 1 the agent wins clearly (0.70 vs 0.35) because it can
# recover from detours. Cost tells a second story: the agent uses 12–30 steps vs ~3 calls,
# i.e. 4–10× the cost, even where it wins. That is consistent with the lecture's history (workflows like
# Agentless competitive early, agents dominant by mid-2025) *and* with the reason
# workflows survive in production: predictability and cost. The crossover point depends
# entirely on the assumed g/d/rec curves — measure them for your model.

# %% [markdown]
# ## Problem 5 — Keep or drop failed actions?
# Slide 60: removing errant actions "seemed to help"; aloud: "arguments to both" [52m].
# Model: each step the agent errs with base probability e. Each failed action kept in
# context raises the next error probability by +α (the model imitates its own mistakes —
# "cascading failures"), but also lowers it by −β once (it remembers what not to do).
# Dropping failures removes both effects. When should you drop?

# %%
def run(policy, alpha, beta, r, n=3000, steps=25, e=0.15):
    solved = 0
    for _ in range(n):
        kept, errs_seen, ok = 0, 0, True
        for _ in range(steps):
            pe = e + (alpha * kept - beta * min(kept, 1) if policy == "keep" else 0)
            if r.random() < np.clip(pe, 0.01, 0.95):
                errs_seen += 1
                if policy == "keep": kept += 1
                if errs_seen >= 6: ok = False; break
        solved += ok
    return solved / n
r = np.random.default_rng(5)
for alpha, beta in [(0.00, 0.08), (0.03, 0.08), (0.08, 0.05)]:
    print(f"alpha={alpha:.2f} beta={beta:.2f}: keep {run('keep', alpha, beta, r):.3f}  drop {run('drop', alpha, beta, r):.3f}")

# %% [markdown]
# **Answer.** If kept mistakes mainly teach (α small), keeping wins; if they mainly prime
# imitation (α large), dropping wins. Both the slide and the spoken caveat are right for
# different models: older chat-tuned models showed strong imitation (large α), which is
# why dropping "seemed to help" in 2024; stronger models seem less prone, so keeping
# context is cheaper and safer. Don't hard-code the choice — measure α for your model by
# injecting synthetic failures into histories.

# %% [markdown]
# ## Problem 6 — Live benchmarks: how many tasks per month?
# A contamination-free benchmark adds m fresh tasks per month (only post-cutoff tasks
# count). Two agents differ by 5 points (0.40 vs 0.45) with per-task correlation from
# shared difficulty. How many months until a paired test detects the gap with 80% power,
# for m = 25, 50, 100?

# %%
def power(m, months, r, reps=600):
    hits = 0
    for _ in range(reps):
        T = m * months
        diff = r.normal(0, 1.2, T)                       # task difficulty (shared)
        a = r.random(T) < sig(diff * 0 + np.log(0.40/0.60) - diff)
        b = r.random(T) < sig(np.log(0.45/0.55) - diff)
        d = b.astype(int) - a.astype(int)
        se = d.std(ddof=1) / math.sqrt(T)
        hits += d.mean() / se > 1.96 if se > 0 else 0
    return hits / reps
r = np.random.default_rng(6)
for m in [25, 50, 100]:
    for months in [1, 3, 6, 12]:
        pw = power(m, months, r)
        if pw >= 0.8 or months == 12:
            print(f"m={m:3d}/month: power {pw:.2f} after {months} months ({m*months} tasks)"); break

# %% [markdown]
# **Answer.** None of the settings reaches 80% power within a year: power after 12 months
# is 0.20 (25/month), 0.33 (50/month) and 0.64 (100/month). (The spread in task difficulty
# also shrinks the average gap below the nominal 5 points.) By the time you could detect
# the gap, both models have been replaced. Live benchmarks trade contamination for
# **statistical power**: they're good for catching large regressions or memorisation
# (compare live vs static scores), poor for ranking close competitors month to month.
# Report cumulative windows with CIs, and stratify by month to detect drift in task
# difficulty (lecture 16, Problem 5).
