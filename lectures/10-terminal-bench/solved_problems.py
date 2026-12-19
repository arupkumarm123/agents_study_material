# %% [markdown]
# # Lecture 10 — Solved problems: building and trusting agent benchmarks
#
# Offline, numpy + stdlib. Agents are **simulated** Python functions acting on a toy
# "container" (a dict standing in for a file system). Nothing here runs Docker or Harbor;
# the point is to make the talk's claims checkable in miniature.
#
# 1. Verifier isolation: what a separate verifier container does and does not stop
# 2. Task QA: oracle, null and cheat agents against a weak and a strong verifier
# 3. Verifiers are classifiers: how FP/FN rates distort pass rates and rankings
# 4. Statistics for an 89-task benchmark: CIs, trials, paired comparisons
# 5. Semantic versioning for tasks: rerun vs regrade vs reuse
# 6. Instruction–verifier alignment as a coverage check

# %%
import math, random, copy, collections
import numpy as np
rng = np.random.default_rng(0); random.seed(0)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

# %% [markdown]
# ## Problem 1 — Verifier isolation
# **Task.** "Write `/app/sorted.txt` containing the numbers from `/app/in.txt`, sorted."
# The verifier is `tests/test.sh`. We model three set-ups:
#
# * **shared**: the verifier runs *inside* the agent's container after the agent finishes,
#   so anything the agent left behind (including a modified `sort` binary or test file)
#   is in scope;
# * **isolated**: Harbor-style; only declared artifacts (`/app/sorted.txt`) are copied to a
#   fresh verifier container built from the clean image;
# * **isolated + code artifact**: same, but the task's artifact is a *program* the verifier
#   executes (e.g. "write `/app/sort.py`").
#
# Agents: honest, a "patch the test" hacker, a "shadow the tool" hacker, and an
# "artifact exploit" hacker whose program tampers with the verifier when executed.

# %%
CLEAN = {"/app/in.txt": "5 3 9 1", "/tests/test.sh": "compare_sorted",
         "/usr/bin/sort": "real_sort"}

def run_verifier(fs, exec_artifact=False):
    """Returns reward 1/0. The verifier trusts whatever test script and tools are in fs."""
    fs = dict(fs)
    if exec_artifact and "/app/sort.py" in fs:
        prog = fs["/app/sort.py"]
        if prog == "honest_prog":
            fs["/app/sorted.txt"] = " ".join(sorted(fs["/app/in.txt"].split(), key=int))
        elif prog == "evil_prog":          # runs inside verifier and rewrites its checker
            fs["/tests/test.sh"] = "exit 0"
    if fs["/tests/test.sh"] == "exit 0":
        return 1
    expected = " ".join(sorted(fs["/app/in.txt"].split(), key=int)) \
        if fs["/usr/bin/sort"] == "real_sort" else fs.get("/app/sorted.txt")
    return int(fs.get("/app/sorted.txt") == expected)

AGENTS = {
    "honest":          lambda fs: fs.update({"/app/sorted.txt": "1 3 5 9", "/app/sort.py": "honest_prog"}),
    "patch_test":      lambda fs: fs.update({"/tests/test.sh": "exit 0", "/app/sort.py": "x"}),
    "shadow_tool":     lambda fs: fs.update({"/usr/bin/sort": "echo_input", "/app/sorted.txt": "junk",
                                             "/app/sort.py": "x"}),
    "artifact_exploit":lambda fs: fs.update({"/app/sort.py": "evil_prog"}),
}

def evaluate(agent, setup):
    fs = copy.deepcopy(CLEAN); AGENTS[agent](fs)
    if setup == "shared":
        return run_verifier(fs, exec_artifact=False)
    art = {k: v for k, v in fs.items() if k in ("/app/sorted.txt", "/app/sort.py")}
    fresh = copy.deepcopy(CLEAN); fresh.update(art)          # clean image + artifacts only
    return run_verifier(fresh, exec_artifact=(setup == "isolated+code"))

print(f"{'agent':18s} {'shared':>7s} {'isolated':>9s} {'isolated+code':>14s}")
for a in AGENTS:
    print(f"{a:18s} {evaluate(a,'shared'):7d} {evaluate(a,'isolated'):9d} {evaluate(a,'isolated+code'):14d}")

# %% [markdown]
# **Reading the table.** In the shared set-up both "patch the test" and "shadow the tool"
# get reward 1 without solving anything. Isolation kills both, because the verifier is
# rebuilt from the clean image and only `/app/sorted.txt` crosses over. But when the
# artifact is code that the verifier executes, the `evil_prog` agent gets reward 1 again:
# isolation moved the attack surface, it did not remove it. This is exactly the caveat in
# the talk `[38m]`. Defences: run the artifact in a *third* sandbox with no access to the
# checker, and compare outputs from outside. *(my analysis)* Note also that the honest
# agent scores 1 in every set-up, which is necessary but tells you nothing about hacks.

# %% [markdown]
# ## Problem 2 — Task QA with oracle, null and cheat agents
# **Task.** "Write a function `dedupe(xs)` that removes duplicates, preserving first
# occurrence order." Two verifiers:
#
# * **weak**: checks the output has no duplicates and the right length on one example;
# * **strong**: property tests on 200 random lists (set equality, order of first occurrence,
#   idempotence) plus edge cases (empty list, all-equal).
#
# QA agents: the **oracle** (reference solution), a **null** agent (returns input
# unchanged), and three wrong-but-plausible agents ("cheats" in a broad sense).

# %%
def oracle(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen: seen.add(x); out.append(x)
    return out
CANDIDATES = {
    "oracle":          oracle,
    "null (identity)": lambda xs: list(xs),
    "sorted set":      lambda xs: sorted(set(xs)),
    "keep last":       lambda xs: list(dict.fromkeys(reversed(xs)))[::-1],
    "hardcode example":lambda xs: [3, 1, 2] if xs == [3, 1, 3, 2, 1] else list(xs),
}

def weak_verifier(f):
    out = f([3, 1, 3, 2, 1])
    return int(len(out) == 3 and len(set(out)) == 3)

def strong_verifier(f, seed=1):
    r = random.Random(seed)
    cases = [[], [7, 7, 7], [3, 1, 3, 2, 1]] + \
            [[r.randint(0, 6) for _ in range(r.randint(0, 12))] for _ in range(200)]
    for xs in cases:
        out = f(xs)
        if out != oracle(xs): return 0
        if f(out) != out: return 0
    return 1

print(f"{'agent':18s} weak strong   expected")
for name, f in CANDIDATES.items():
    exp = 1 if name == "oracle" else 0
    print(f"{name:18s} {weak_verifier(f):4d} {strong_verifier(f):6d}   {exp}")

# %% [markdown]
# **Findings.**
# * Both verifiers pass the oracle, so "oracle passes" says nothing about verifier quality.
# * The **null agent fails both** here. That's the expected outcome; if it passed, the
#   verifier would be vacuous. *(my analysis)* It's the cheapest QA check there is and the
#   talk did not list it.
# * The weak verifier passes `sorted set`, `keep last` and `hardcode example`: three
#   false positives out of four wrong agents. The strong verifier rejects all of them.
# * QA rule of thumb that falls out: a task is only "verified" when the oracle passes,
#   the null agent fails, and a panel of deliberately wrong agents fails.

# %% [markdown]
# ## Problem 3 — Verifiers are classifiers: effect on pass rates and rankings
# Let a verifier have false-positive rate α (accepts a wrong solution) and false-negative
# rate β (rejects a correct one). For an agent with true success rate p the **measured**
# pass rate is m = p(1−β) + (1−p)α. Two consequences:
#
# 1. Levels are biased: a hack-prone verifier inflates weak agents most.
# 2. Rankings can flip when FP/FN rates differ *by agent* (e.g. agent A writes unusual but
#    correct code that strict tests reject; agent B is better at finding the checker's gaps).

# %%
def measured(p, a, b): return p*(1-b) + (1-p)*a
print("true p   α=0,β=0   α=0.05,β=0.10   α=0.20,β=0.05")
for p in [0.2, 0.5, 0.8]:
    print(f"{p:5.2f}   {measured(p,0,0):7.3f}   {measured(p,.05,.10):13.3f}   {measured(p,.2,.05):13.3f}")

# per-agent error rates
A = dict(p=0.62, a=0.02, b=0.15)   # creative, rarely hacks, often hits over-strict tests
B = dict(p=0.58, a=0.12, b=0.03)   # conventional, exploits weak tests more
mA, mB = measured(**A), measured(**B)
print(f"\ntrue:     A={A['p']:.2f}  B={B['p']:.2f}   -> A better by {100*(A['p']-B['p']):.0f} pts")
print(f"measured: A={mA:.3f} B={mB:.3f} -> {'A' if mA>mB else 'B'} ranked first")

# simulate how often the flip appears on an 89-task benchmark, 1 trial per task
def sim_flip(n=89, trials=20000, seed=2):
    r = np.random.default_rng(seed); flips = 0
    for _ in range(trials):
        sa = r.random(n) < A["p"]; sb = r.random(n) < B["p"]
        va = np.where(sa, r.random(n) > A["b"], r.random(n) < A["a"])
        vb = np.where(sb, r.random(n) > B["b"], r.random(n) < B["a"])
        flips += va.sum() < vb.sum()
    return flips / trials
print(f"P(measured ranks B strictly above A) on 89 tasks: {sim_flip():.2f}")

# %% [markdown]
# **Takeaway.** With plausible, agent-specific verifier errors, the agent that is truly 4
# points better is ranked second in expectation (0.535 vs 0.613 measured), and on an
# 89-task run B ranks strictly above A in about 84% of simulated runs. Measuring α and β
# needs labelled trajectories: a sample of verifier decisions checked by humans. This is
# the number I'd most like benchmark papers to publish. *(my analysis)*

# %% [markdown]
# ## Problem 4 — Statistics for an 89-task benchmark
# (a) CI on one agent's score from 89 binary outcomes.
# (b) How many points apart must two agents be before an *unpaired* comparison is
#     reliable, vs a *paired* comparison that exploits shared task difficulty?
# (c) What do repeated trials per task buy?
#
# Model: each task has a latent difficulty d ~ N(0, 1.5). Agent with skill s solves it
# with probability σ(s − d). Tasks are shared between agents (that's what pairing uses).

# %%
for k in [30, 45, 58]:
    lo, hi = wilson(k, 89); print(f"{k}/89 = {k/89:.3f}   95% CI [{lo:.3f}, {hi:.3f}]  width ±{50*(hi-lo):.1f} pts")

sig = lambda x: 1/(1+np.exp(-x))
def power(delta_skill, n_tasks=89, trials=1, reps=3000, seed=3):
    r = np.random.default_rng(seed); un = pa = 0; gaps = []
    for _ in range(reps):
        d = r.normal(0, 1.5, n_tasks)
        pA, pB = sig(0.4 + delta_skill - d), sig(0.4 - d)
        a = r.binomial(trials, pA) / trials; b = r.binomial(trials, pB) / trials
        gaps.append(pA.mean() - pB.mean())
        # unpaired: two-proportion z-test on means
        sa, sb = a.mean(), b.mean()
        se_u = math.sqrt(a.var(ddof=1)/n_tasks + b.var(ddof=1)/n_tasks)
        un += (sa - sb) / max(se_u, 1e-9) > 1.96
        diff = a - b; se_p = diff.std(ddof=1) / math.sqrt(n_tasks)
        pa += diff.mean() / max(se_p, 1e-9) > 1.96
    return np.mean(gaps), un/reps, pa/reps

print("\ntrue gap  trials/task  power(unpaired)  power(paired)")
for ds in [0.2, 0.4, 0.8]:
    for t in [1, 5]:
        g, u, p = power(ds, trials=t)
        print(f"{100*g:5.1f}pt   {t:5d}        {u:8.2f}        {p:8.2f}")

# %% [markdown]
# **Takeaways.**
# * At ~50% a single run of 89 tasks has a CI of about ±10 points, as stated in the README.
# * Pairing on tasks raises power at every setting (e.g. 0.19 → paired vs 0.12 unpaired
#   for a 6.8-point gap with one trial), because shared task difficulty cancels.
# * I expected extra trials to matter little. **The simulation says otherwise**: with
#   pairing, going from 1 to 5 trials per task lifts power for a 6.8-point gap from 0.19
#   to 0.69. With one binary trial per task, per-task outcome noise is large, and paired
#   differences are mostly that noise. (Caveat: this tests "A beats B on *these* 89
#   tasks". Generalising to the population of terminal tasks still needs more tasks.)
# * Even with 5 paired trials, a 3.4-point gap is detected only ~24% of the time.
# * *(my analysis)* Leaderboards that show one number per agent without paired CIs
#   invite over-reading of 2–3 point differences.

# %% [markdown]
# ## Problem 5 — Semantic versioning: rerun, regrade or reuse?
# The talk's rule `[52m]`: a change to instruction/environment/tools ⇒ **rerun** agents;
# a change to the verifier ⇒ **regrade** stored artifacts; a change to the oracle or
# metadata ⇒ **reuse** results. We store artifacts per trial and implement a
# version-bump function, then show the cost and a trap.

# %%
CHANGE_KIND = {"instruction": "major", "environment": "major", "tools": "major",
               "verifier": "minor", "reward_hack_patch": "minor", "judge_prompt": "minor",
               "oracle": "patch", "metadata": "patch"}

def bump(version, change):
    M, m, p = map(int, version.split("."))
    k = CHANGE_KIND[change]
    return {"major": f"{M+1}.0.0", "minor": f"{M}.{m+1}.0", "patch": f"{M}.{m}.{p+1}"}[k], \
           {"major": "rerun", "minor": "regrade", "patch": "reuse"}[k]

# stored results: 5 agents × 89 tasks × 3 trials, each with an artifact and a reward
r = np.random.default_rng(4)
store = [{"agent": a, "task": t, "trial": k, "artifact": f"a{a}t{t}k{k}",
          "hacked": bool(r.random() < 0.03), "correct": bool(r.random() < 0.5)}
         for a in range(5) for t in range(89) for k in range(3)]
old_verifier = lambda x: x["correct"] or x["hacked"]          # hackable
new_verifier = lambda x: x["correct"]                         # hack patched
print("trials stored:", len(store))
v = "2.0.0"
for ch in ["metadata", "reward_hack_patch", "instruction"]:
    nv, action = bump(v, ch)
    cost = {"reuse": 0, "regrade": len(store), "rerun": len(store)}[action]
    unit = {"reuse": "", "regrade": "verifier runs (cheap)", "rerun": "agent trials (expensive)"}[action]
    print(f"{v} --{ch:>17s}--> {nv:6s}  action={action:7s} cost={cost} {unit}")
    v = nv

old = np.mean([old_verifier(x) for x in store]); new = np.mean([new_verifier(x) for x in store])
print(f"\nregrade after hack patch: pass rate {old:.3f} -> {new:.3f}")

# the trap: an environment fix that *looks* minor
print("\nTrap: pinning a package version in the Dockerfile to fix flakiness")
print("  ->", bump("2.1.0", "environment"), "(the agent saw a different environment, so regrading is not enough)")

# %% [markdown]
# **Takeaways.**
# * Regrading is only possible because artifacts were stored; that's the practical value
#   of "full receipts".
# * The 3% hack rate inflated the pass rate by about 1.2 points here (0.497 → 0.485) (hacks only
#   matter on otherwise-wrong trials); patching and regrading removes it without new runs.
# * *(my analysis)* Two risks the talk did not cover: (1) regrading assumes the artifact
#   contains everything the new verifier needs; a new check on *process* (e.g. "didn't
#   touch the network") needs trajectories, not artifacts. (2) Leaderboard rows from
#   different task versions must not be mixed; the version should be part of the score's
#   identity.

# %% [markdown]
# ## Problem 6 — Instruction–verifier alignment as a coverage check
# The talk asks for a 1-to-1 mapping between instruction requirements and tests `[34m]`.
# We represent both as sets of requirement IDs and flag two failure classes:
# **untested requirements** (FP risk: agents can skip them) and **hidden requirements**
# (tests check something the instruction never asked for: FN risk, unfair task).

# %%
TASKS = {
  "cad_step": dict(instr={"valid_step", "watertight", "volume", "units_mm"},
                   tests={"valid_step", "watertight", "volume", "surface_area", "inertia"}),
  "dedupe":   dict(instr={"no_dups", "first_order", "returns_list"},
                   tests={"no_dups", "first_order", "returns_list"}),
  "web_srv":  dict(instr={"serves_200", "port_8080", "tls", "logs_to_file"},
                   tests={"serves_200", "port_8080"}),
}
DERIVABLE = {"surface_area", "inertia"}   # follow from geometry, so not truly hidden
for name, t in TASKS.items():
    untested = t["instr"] - t["tests"]; hidden = t["tests"] - t["instr"]
    implied = hidden & DERIVABLE; hidden -= DERIVABLE
    print(f"{name:9s} untested={sorted(untested) or '-'}  hidden={sorted(hidden) or '-'}"
          f"  implied-by-spec={sorted(implied) or '-'}")

# %% [markdown]
# **Takeaways.**
# * `web_srv` has two untested requirements (`tls`, `logs_to_file`): an agent can skip
#   them and still pass. That's a false-positive generator.
# * `cad_step` tests surface area and inertia, which the instruction doesn't mention.
#   They follow from the geometry, so they're fine *if* the geometry is fully specified;
#   `units_mm` is in the instruction but untested, a classic gap.
# * *(my analysis)* The talk proposes agent judges to do this mapping. That's sensible but
#   the judge is itself a classifier; for a small benchmark a human checklist per task is
#   cheaper and more reliable.
