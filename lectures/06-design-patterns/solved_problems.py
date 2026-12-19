# %% [markdown]
# # Lecture 6 — Solved problems: design patterns, with the costs written down
#
# The lecture lists patterns; this notebook puts **numbers** on them. Everything is
# offline (numpy + stdlib). Where an "LLM" appears it is either a probability model or a
# scripted policy, and I say which. These are models of the mechanics, not benchmark
# results: change the assumptions and the conclusions can flip, which is the point.
#
# 1. Voting: when does majority vote help, and when does it hurt?
# 2. Evaluator–optimizer and self-correction: the evaluator decides everything
# 3. Routing: what a cheap-model router really saves
# 4. ReAct vs ReWOO vs LLMCompiler: tokens, calls and latency on the phone task
# 5. Where ReWOO's up-front plan breaks
# 6. CodeAct vs JSON actions (and vs parallel JSON calls)
# 7. An OpenHands-style event log with pluggable renderers
# 8. Context strategies on a simulated coding trajectory: raw, compaction, masking,
#    batched masking, hybrid, with prompt caching and re-reads
# 9. Progressive disclosure: token savings and the "didn't know to ask" failure

# %%
import math, random, json, re, itertools
from dataclasses import dataclass, field
import numpy as np
rng = np.random.default_rng(0)
random.seed(0)
def ntok(s: str) -> int:
    """Crude token count (~4 chars/token). Good enough for relative comparisons."""
    return max(1, len(s) // 4)

# %% [markdown]
# ## Problem 1 — Majority voting needs independent errors
# **Setup.** A model answers a question correctly with probability `p_i` (per question).
# We sample N answers and take the majority (binary right/wrong, ties count as wrong).
#
# * **Independent case:** every question has `p_i = 0.6`.
# * **Correlated case:** same *average* accuracy 0.6, but questions are either easy
#   (`p_i = 0.95`) or hard (`p_i = 0.15`). The model is consistently right or consistently
#   wrong on a given question, which is what you see with one model at one temperature.
#
# **Solution.** Majority accuracy for one question is `P(Binomial(N, p_i) > N/2)`; average
# over questions.

# %%
def p_majority(p, N):
    return sum(math.comb(N, k) * p**k * (1-p)**(N-k) for k in range(N//2 + 1, N + 1))

w_easy = (0.6 - 0.15) / (0.95 - 0.15)          # mixture weight so the mean is 0.6
print(f"fraction of easy questions = {w_easy:.4f}")
print(" N   independent   correlated")
for N in [1, 3, 5, 11, 25, 101]:
    ind = p_majority(0.6, N)
    cor = w_easy * p_majority(0.95, N) + (1 - w_easy) * p_majority(0.15, N)
    print(f"{N:3d}   {ind:10.3f}   {cor:10.3f}")

# %% [markdown]
# **Takeaway.** With independent errors, voting drives accuracy toward 1. With
# correlated errors it converges to the **fraction of questions the model usually gets
# right** (0.5625), which is *below* the single-sample accuracy of 0.6. Voting removes
# noise, not bias. Use diverse models/prompts (Archon mixes several model families for
# this reason) or check per-question agreement before paying for N calls.

# %% [markdown]
# ## Problem 2 — Evaluator–optimizer and self-correction
# **Setup.** A generator answers correctly with probability `p0`. An evaluator then
# accepts or rejects:
#
# * it **accepts a correct** answer with probability `a` (true-accept rate),
# * it **rejects a wrong** answer with probability `b` (true-reject rate).
#
# On rejection the generator revises: a correct answer *stays* correct with probability
# `s`; a wrong one *becomes* correct with probability `r`. We stop on acceptance or after
# K rounds and return the current answer.
#
# Three settings (numbers are illustrative, chosen to match the *direction* of the
# papers, not their values):
#
# * **intrinsic** (Huang et al.): the model reviews itself. It is a poor judge (`a=0.75,
#   b=0.35`) and, when told something is wrong, often changes a right answer (`s=0.6`).
# * **external tests** (Reflexion on HumanEval, CRITIC): unit tests or tools are a good
#   judge (`a=0.97, b=0.85`) and the feedback says *what* failed (`r=0.35`).
# * **oracle** (Reflexion on HotpotQA used exact match vs the gold answer): `a=1, b=1`.
#
# **Solution.** Track the probability of being correct and not yet stopped. This is a
# two-state Markov chain; I compute it exactly and check with Monte Carlo.

# %%
def eval_opt_exact(p0, a, b, s, r, K):
    """Return final accuracy and expected number of generator calls."""
    c, w = p0, 1 - p0          # mass that is still running, split by correct/wrong
    done_correct = 0.0
    calls = 1.0
    for k in range(K):
        done_correct += c * a                 # accepted while correct
        c_rej, w_rej = c * (1 - a), w * b     # rejected -> revise
        # wrong & accepted leaves the loop wrong (contributes nothing)
        if k == K - 1:                        # out of rounds: return current answer
            return done_correct + c_rej, calls
        calls += c_rej + w_rej
        c, w = c_rej * s + w_rej * r, c_rej * (1 - s) + w_rej * (1 - r)
    return done_correct + c, calls

def eval_opt_mc(p0, a, b, s, r, K, n=200_000):
    correct = rng.random(n) < p0
    alive = np.ones(n, bool)
    for k in range(K):
        u = rng.random(n)
        accept = np.where(correct, u < a, u >= b) & alive
        alive &= ~accept
        if k == K - 1: break
        v = rng.random(n)
        newc = np.where(correct, v < s, v < r)
        correct = np.where(alive, newc, correct)
    return correct.mean()

settings = {
    "intrinsic":      dict(a=0.75, b=0.35, s=0.60, r=0.15),
    "external tests": dict(a=0.97, b=0.85, s=0.95, r=0.35),
    "oracle":         dict(a=1.00, b=1.00, s=1.00, r=0.35),
}
p0 = 0.70
print(f"single-shot accuracy p0 = {p0}")
for name, kw in settings.items():
    for K in [1, 2, 4]:
        acc, calls = eval_opt_exact(p0, K=K, **kw)
        mc = eval_opt_mc(p0, K=K, **kw)
        print(f"{name:15s} K={K}: accuracy {acc:.3f} (MC {mc:.3f}), expected generator calls {calls:.2f}")

# %% [markdown]
# **Takeaways.**
# * The **intrinsic** loop ends *below* the single shot (0.70), reproducing the
#   direction of Huang et al.: the judge rejects too many correct answers, and the
#   revision breaks some of them.
# * **External tests** give a real gain (0.70 → 0.87 at K=4) for 1.3–1.5 generator calls on average.
# * The **oracle** number is the largest, and it is the one you can't have in
#   production. When a paper's evaluator has access to the gold answer, read its gains
#   as an upper bound.
# * Note `K=1` means "evaluate once and return whatever we have", so it equals `p0`.
#   This is a fair baseline to always report.

# %% [markdown]
# ## Problem 3 — Routing: what does a cheap-model router actually save?
# **Setup.** 70% of queries are easy. The cheap model costs 1 unit and gets 95% of easy
# and 40% of hard queries; the strong model costs 15 units and gets 98% / 85%. A router
# (itself a cheap call, cost 0.2) flags a query as hard with recall `h` on hard queries
# and false-alarm rate `f` on easy ones.

# %%
def route(h, f, easy=0.7):
    hard = 1 - easy
    acc = easy * ((1-f)*0.95 + f*0.98) + hard * (h*0.85 + (1-h)*0.40)
    cost = 0.2 + easy * ((1-f)*1 + f*15) + hard * (h*15 + (1-h)*1)
    return acc, cost
print("policy                     accuracy   cost")
print(f"always cheap               {0.7*0.95+0.3*0.40:.3f}    1.00")
print(f"always strong              {0.7*0.98+0.3*0.85:.3f}   15.00")
for h, f in [(1.0, 0.0), (0.9, 0.1), (0.7, 0.2), (0.5, 0.3)]:
    a, c = route(h, f)
    print(f"router recall={h:.1f} FA={f:.1f}     {a:.3f}   {c:5.2f}")

# %% [markdown]
# **Takeaway.** A perfect router gets ~98% of the strong model's accuracy at ~36% of
# the cost. A mediocre router (recall 0.5, 30% false alarms) gives up about half of the
# accuracy gain over "always cheap" *and* costs more than the perfect router, because
# false alarms send easy queries to the expensive model. Measure the router's confusion
# matrix on your own traffic; don't assume it.

# %% [markdown]
# ## Problem 4 — ReAct vs ReWOO vs LLMCompiler on the phone task
# The CodeAct slide's task: *find the most cost-effective of USA, Japan, Germany, India
# to buy the phone "CodeAct 1".* Tools below are fake but shaped like the slide's API.
#
# The "LLM" is **scripted**: I write the actions each strategy would take. What we
# measure is the bookkeeping each strategy forces: how many LLM calls, how many input
# tokens (prompts are re-sent each call), and wall-clock latency under a simple cost
# model. That is where the papers' efficiency claims come from.

# %%
PRICES = {"USA": 999.0, "Japan": 129_800.0, "Germany": 949.0, "India": 84_900.0}
CURRENCY = {"USA": "USD", "Japan": "JPY", "Germany": "EUR", "India": "INR"}
RATES = {"USD": 1.0, "JPY": 0.0067, "EUR": 1.08, "INR": 0.012}
TAX = {"USA": 0.08, "Japan": 0.10, "Germany": 0.19, "India": 0.18}  # applied below for USA only, others VAT-inclusive

def lookup_phone_price(model, country): return PRICES[country]
def lookup_rate(currency): return RATES[currency]
def convert(amount, rate): return round(amount * rate, 2)
def estimate_final_price(usd, country): return round(usd * (1 + TAX[country]) if country == "USA" else usd, 2)

TOOLS = {f.__name__: f for f in [lookup_phone_price, lookup_rate, convert, estimate_final_price]}
SYSTEM = ("You are an agent. Tools: " + "; ".join(
    f"{n}({', '.join(f.__code__.co_varnames[:f.__code__.co_argcount])})" for n, f in TOOLS.items())
    + ". Think, then act. " + "Rules and examples ... " * 60)   # a realistic ~1k-token system prompt
TASK = "Determine the most cost-effective country to purchase 'CodeAct 1': USA, Japan, Germany, India."
COUNTRIES = list(PRICES)

def latency(in_tok, out_tok):            # seconds, illustrative
    return 0.4 + 0.0002 * in_tok + 0.02 * out_tok
TOOL_LAT = 0.3

def plan_steps():
    """The 16 tool calls any correct strategy must make, as (id, tool, args-with-refs)."""
    steps = []
    for c in COUNTRIES:
        steps += [(f"{c}_p", "lookup_phone_price", ("CodeAct 1", c)),
                  (f"{c}_r", "lookup_rate", (CURRENCY[c],)),
                  (f"{c}_u", "convert", (f"#{c}_p", f"#{c}_r")),
                  (f"{c}_f", "estimate_final_price", (f"#{c}_u", c))]
    return steps

def run_step(step, env):
    sid, tool, args = step
    args = [env[a[1:]] if isinstance(a, str) and a.startswith("#") else a for a in args]
    env[sid] = TOOLS[tool](*args)
    return env[sid]

def answer(env):
    best = min(COUNTRIES, key=lambda c: env[f"{c}_f"])
    return f"{best} at ${env[f'{best}_f']:.2f}"

def react():
    env, history, calls, tin, lat = {}, "", 0, 0, 0.0
    for step in plan_steps():
        thought = f"Thought: I need {step[1]} for {step[2]}.\nAction: {step[1]}{step[2]}\n"
        prompt = SYSTEM + TASK + history
        calls += 1; tin += ntok(prompt); lat += latency(ntok(prompt), ntok(thought))
        obs = run_step(step, env); lat += TOOL_LAT
        history += thought + f"Observation: {obs}\n"
    final = f"Final answer: {answer(env)}"
    prompt = SYSTEM + TASK + history
    calls += 1; tin += ntok(prompt); lat += latency(ntok(prompt), ntok(final))
    return answer(env), calls, tin, lat

def rewoo(parallel=False):
    env = {}
    plan = "".join(f"Plan: get {s[1]}\n#{s[0]} = {s[1]}{s[2]}\n" for s in plan_steps())
    p_prompt = SYSTEM + TASK
    calls, tin, lat = 1, ntok(p_prompt), latency(ntok(p_prompt), ntok(plan))
    if not parallel:                                        # ReWOO: worker runs sequentially
        for s in plan_steps(): run_step(s, env); lat += TOOL_LAT
    else:                                                   # LLMCompiler: run each DAG level in parallel
        steps, done = plan_steps(), set()
        while len(done) < len(steps):
            ready = [s for s in steps if s[0] not in done and all(
                not (isinstance(a, str) and a.startswith("#")) or a[1:] in done for a in s[2])]
            for s in ready: run_step(s, env); done.add(s[0])
            lat += TOOL_LAT                                  # one level = one tool latency
    evidence = "".join(f"#{k} = {v}\n" for k, v in env.items())
    s_prompt = "Solve the task using this evidence.\n" + TASK + plan + evidence  # solver needs no tool docs
    final = f"Final answer: {answer(env)}"
    calls += 1; tin += ntok(s_prompt); lat += latency(ntok(s_prompt), ntok(final))
    return answer(env), calls, tin, lat

print(f"{'strategy':12s} {'answer':22s} {'LLM calls':>9s} {'input tok':>10s} {'latency s':>10s}")
for name, fn in [("ReAct", react), ("ReWOO", rewoo), ("LLMCompiler", lambda: rewoo(parallel=True))]:
    ans, calls, tin, lat = fn()
    print(f"{name:12s} {ans:22s} {calls:9d} {tin:10d} {lat:10.1f}")

# %% [markdown]
# **Why.** ReAct re-sends the system prompt plus a growing history on every one of its
# 17 calls, so input tokens grow roughly as `n·S + n²·h/2` (S = system prompt, h =
# tokens added per step). ReWOO sends the system prompt **once** to the planner; the
# solver sees only the plan and evidence. LLMCompiler has the same tokens as ReWOO but
# executes the DAG level by level (3 levels: price+rate, convert, final; instead of 16
# sequential tool calls).
#
# *Caveats (my analysis):* (1) With prompt caching, ReAct's repeated prefix is cheap,
# which shrinks the cost gap a lot (Problem 8 models caching). (2) Modern APIs allow
# several tool calls per turn, so a ReAct agent can issue all four price lookups at once;
# Problem 6 counts that. (3) The token ratio here (~14×) depends on my system-prompt size;
# the ReWOO paper's "5×" is one benchmark, not a law.

# %% [markdown]
# ## Problem 5 — Where an up-front plan breaks
# Same task, but the shop API doesn't list "CodeAct 1" in India; it returns an error
# that tells you the local SKU. A ReAct agent reads the error and retries. A ReWOO plan
# was written before any observation, so the error just flows into the solver.

# %%
def lookup_phone_price_v2(model, country):
    if country == "India" and model == "CodeAct 1":
        return "ERROR: model not listed in IN; local SKU is 'CA-1 (IN)'"
    if model == "CA-1 (IN)": return 69_900.0
    return PRICES[country]

def run_v2(step, env):
    sid, tool, args = step
    args = [env[a[1:]] if isinstance(a, str) and a.startswith("#") else a for a in args]
    f = lookup_phone_price_v2 if tool == "lookup_phone_price" else TOOLS[tool]
    try: env[sid] = f(*args)
    except Exception as e: env[sid] = f"ERROR: {type(e).__name__}"
    return env[sid]

def rewoo_v2():
    env = {}
    for s in plan_steps(): run_v2(s, env)
    ok = {c: env[f"{c}_f"] for c in COUNTRIES if isinstance(env[f"{c}_f"], float)}
    best = min(ok, key=ok.get)
    return f"{best} at ${ok[best]:.2f} (India missing: {env['India_f']})"

def react_v2():
    env = {}
    for s in plan_steps():
        obs = run_v2(s, env)
        if isinstance(obs, str) and "local SKU is" in obs:        # scripted 'reasoning' on the observation
            sku = re.search(r"'(.+)'", obs).group(1)
            run_v2((s[0], s[1], (sku, s[2][1])), env)
    best = min(COUNTRIES, key=lambda c: env[f"{c}_f"])
    return f"{best} at ${env[f'{best}_f']:.2f}"

print("ReWOO :", rewoo_v2())
print("ReAct :", react_v2())

# %% [markdown]
# **Takeaway.** India at 69,900 INR is ≈ $839, cheaper than Japan (≈ $870). The planned
# workflow silently returns the wrong answer; the interleaved agent recovers. LLMCompiler
# would *replan* only if an external verifier flags the result, and here nothing looks
# wrong to a verifier that doesn't know India should have a price. That is the honest
# cost of "plan then execute": cheaper when the world matches the plan, wrong when it
# doesn't.

# %% [markdown]
# ## Problem 6 — CodeAct vs JSON actions vs parallel JSON
# Count agent **turns** (LLM calls) for the phone task under three action formats.
# The CodeAct agent writes one Python block that loops over countries. I execute it with
# only the tools in scope.
#
# ⚠️ `exec` with a trimmed namespace is **not** a sandbox: model-written code can still
# reach `__import__` via object introspection. Real CodeAct agents run code in a
# container or a locked-down interpreter.

# %%
code_action = '''
best = None
for c in ["USA", "Japan", "Germany", "India"]:
    local = lookup_phone_price("CodeAct 1", c)
    usd = convert(local, lookup_rate(CURRENCY[c]))
    final = estimate_final_price(usd, c)
    if best is None or final < best[1]:
        best = (c, final)
result = f"{best[0]} at ${best[1]:.2f}"
'''
ns = {"__builtins__": {"min": min, "round": round}, "CURRENCY": CURRENCY, **TOOLS}
exec(code_action, ns)
print("CodeAct result:", ns["result"])

turns = {
    "JSON, one call per turn": len(plan_steps()) + 1,
    # each level of the dependency chain can be batched: price+rate, convert, final, answer
    "JSON, parallel tool calls": 3 + 1,
    "CodeAct (one code block)": 1 + 1,
}
for k, v in turns.items(): print(f"{k:28s} {v:3d} turns")

# %% [markdown]
# **Takeaway.** The CodeAct paper compared against one-action-per-turn JSON, where the
# gap is 17 vs 2 turns. Parallel tool calling, now standard, closes most of it (4 vs 2).
# The remaining advantage of code is **control flow** (loops, `if`, intermediate
# variables) and composition, not just batching. That is a narrower but more durable
# claim than "fewer turns".

# %% [markdown]
# ## Problem 7 — An event log with pluggable renderers
# OpenHands keeps an append-only list of events and *renders* the LLM input from it.
# Below: an immutable log, observers (hooks) notified on append, and renderers that
# implement the context policies. The log never changes; only the view does.

# %%
@dataclass(frozen=True)
class Event:
    id: int
    source: str          # "user" | "agent" | "env" | "system"
    kind: str            # "message" | "action" | "observation" | "condensation"
    content: str
    tokens: int

class EventLog:
    def __init__(self): self._events, self._hooks = [], []
    def subscribe(self, fn): self._hooks.append(fn)
    def append(self, source, kind, content, tokens=None):
        e = Event(len(self._events), source, kind, content, tokens or ntok(content))
        self._events.append(e)
        for h in self._hooks: h(e)
        return e
    @property
    def events(self): return tuple(self._events)   # read-only view

def render_raw(events): return list(events)

def render_masked(events, keep_last=2, placeholder="[old observation omitted]"):
    obs_ids = [e.id for e in events if e.kind == "observation"]
    keep = set(obs_ids[-keep_last:])
    return [e if e.kind != "observation" or e.id in keep
            else Event(e.id, e.source, e.kind, placeholder, ntok(placeholder)) for e in events]

def render_condensed(events):
    """If a condensation event exists, replace everything it covers by its summary.
    The system prompt (first event) is always kept."""
    cond = [e for e in events if e.kind == "condensation"]
    if not cond: return list(events)
    last = cond[-1]; upto = int(re.search(r"covers<=(\d+)", last.content).group(1))
    head = [e for e in events if e.source == "system" and e.kind == "message"]
    tail = [e for e in events if e.id > upto and e.kind != "condensation"]
    return head + [last] + tail

log = EventLog()
alerts = []
log.subscribe(lambda e: alerts.append(e.id) if e.kind == "action" and "rm -rf" in e.content else None)
log.append("system", "message", "You are a coding agent.")
log.append("user", "message", "Make a page listing 1..10 on port 5000.")
log.append("agent", "action", "write app.py")
log.append("env", "observation", "wrote 40 lines " + "x" * 2000)
log.append("agent", "action", "run python app.py")
log.append("env", "observation", "Serving on :5000 " + "log " * 800)
log.append("agent", "action", "rm -rf build/")
log.append("env", "observation", "ok")
log.append("system", "condensation", "covers<=5 summary: created app.py, server runs on 5000")
log.append("agent", "action", "curl localhost:5000")
log.append("env", "observation", "<ul><li>1</li>...</ul>")

for name, view in [("raw", render_raw(log.events)), ("masked", render_masked(log.events)),
                   ("condensed", render_condensed(log.events))]:
    print(f"{name:9s} events={len(view):2d} tokens={sum(e.tokens for e in view):5d}")
print("log still has", len(log.events), "events; hook flagged event ids", alerts)

# %% [markdown]
# **Takeaway.** Because the log is the source of truth, you can switch policies, replay
# a run with a different renderer, and audit exactly what happened, which compaction
# alone (overwriting history) can't give you. The hook shows the "external observer"
# point from the lecture: a monitor sees every action as it is appended. *(my
# analysis)* The renderer is now critical code: a bug there silently changes what the
# model sees. Test renderers like any other code.

# %% [markdown]
# ## Problem 8 — Context strategies on a simulated coding trajectory
# **Model (assumptions, all adjustable):**
# * 80 turns. Each turn the agent writes ~150 tokens (thought + action) and gets an
#   observation whose size is log-normal (median ~500, heavy tail: whole files, test logs).
# * System prompt 2,000 tokens. Context limit 32k.
# * **Prompt caching:** input tokens that extend the previous call's prefix cost 0.1;
#   anything after the first changed block costs 1.0 (re-prefill). Output costs 4.0.
# * **Re-reads:** at each turn, with probability 0.15 the agent needs an old observation
#   (uniform over observations older than 5 turns). If the current view doesn't contain it
#   verbatim (masked, or summarised away with prob 0.5), the agent spends an extra turn
#   re-running the tool, which re-adds that observation.
#
# **Strategies.**
# * `raw`: keep everything (a run that exceeds the limit is counted as an overflow failure, but we keep simulating so costs are comparable).
# * `compaction`: when the view exceeds 75% of the limit, summarise all but the last 6
#   turns into 1,500 tokens. The summary call reads the whole view.
# * `mask-every-turn`: observations older than the last 10 turns become a 10-token stub.
# * `mask-batched`: same, but masking is applied only every 10 turns (cache friendly).
# * `hybrid`: batched masking, plus compaction if still over 75%.

# %%
def simulate(strategy, T=80, seed=0, limit=32_000, p_need=0.15, keep=10, batch=10):
    """Run one trajectory. Never stops early: if the view exceeds `limit` we record that the
    run *would* have overflowed (a failure) but keep going, so costs stay comparable."""
    r = np.random.default_rng(seed)
    obs_sizes = np.clip(r.lognormal(np.log(500), 1.0, T).astype(int), 20, 12_000)
    view = [("sys", 2000, None)]                 # blocks: (kind, tokens, turn)
    masked, lost = set(), set()                  # masked stubs; details lost in a summary
    st = dict(cost=0.0, peak=0, rereads=0, calls=0, overflow=False, prev=[])
    def call(blocks, out_tok):
        common = 0
        for a, b in zip(st["prev"], blocks):     # cached prefix = identical leading blocks
            if a != b: break
            common += a[1]
        total = sum(b[1] for b in blocks)
        st["cost"] += 0.1 * common + 1.0 * (total - common) + 4.0 * out_tok
        st["peak"] = max(st["peak"], total); st["prev"] = list(blocks); st["calls"] += 1
        if total > limit: st["overflow"] = True
    def apply_mask(t):
        for i, (k, n, tt) in enumerate(view):
            if k == "obs" and tt < t - keep and n > 10:
                view[i] = ("obs", 10, tt); masked.add(tt)
    def compact(t):
        nonlocal view
        call(view, 1500)                                     # the summary call reads everything
        cut = [b for b in view[1:] if b[2] is not None and b[2] < t - 6]
        for b in cut:
            if b[0] == "obs" and b[1] > 10 and r.random() < 0.5: lost.add(b[2])
        view = [view[0], ("summary", 1500, t)] + [b for b in view[1:] if b[2] is not None and b[2] >= t - 6]
    for t in range(T):
        if strategy == "mask-every-turn": apply_mask(t)
        if strategy in ("mask-batched", "hybrid") and t % batch == 0: apply_mask(t)
        if strategy in ("compaction", "hybrid") and sum(b[1] for b in view) > 0.75 * limit: compact(t)
        call(view, 150)
        view += [("act", 150, t), ("obs", int(obs_sizes[t]), t)]
        if t > 5 and r.random() < p_need:                     # needs an old observation
            need = int(r.integers(0, t - 5))
            gone = need in masked or need in lost
            if gone:                                          # re-run the tool: extra turn
                st["rereads"] += 1
                call(view, 150)
                view += [("act", 150, t), ("obs", int(obs_sizes[need]), t)]
                masked.discard(need); lost.discard(need)
    return dict(cost=st["cost"] / 1000, peak=st["peak"], rereads=st["rereads"],
                calls=st["calls"], overflow=st["overflow"])

print(f"{'strategy':16s} {'cost(k)':>8s} {'peak ctx':>9s} {'re-reads':>9s} {'calls':>6s} overflow")
for s_ in ["raw", "compaction", "mask-every-turn", "mask-batched", "hybrid"]:
    runs = [simulate(s_, seed=k) for k in range(30)]
    m = {k: np.mean([x[k] for x in runs]) for k in ["cost", "peak", "rereads", "calls", "overflow"]}
    print(f"{s_:16s} {m['cost']:8.0f} {m['peak']:9.0f} {m['rereads']:9.1f} {m['calls']:6.1f} {m['overflow']:.0%}")

# %% [markdown]
# Now the same agent with a **128k** window and a longer task (150 turns), closer to the
# SWE-agent setting in *The Complexity Trap*.

# %%
print(f"{'strategy':16s} {'cost(k)':>8s} {'peak ctx':>9s} {'re-reads':>9s} overflow")
for s_ in ["raw", "compaction", "mask-every-turn", "mask-batched", "hybrid"]:
    runs = [simulate(s_, seed=k, limit=128_000, T=150) for k in range(30)]
    print(f"{s_:16s} {np.mean([x['cost'] for x in runs]):8.0f} {np.mean([x['peak'] for x in runs]):9.0f}"
          f" {np.mean([x['rereads'] for x in runs]):9.1f} {np.mean([x['overflow'] for x in runs]):.0%}")

# %% [markdown]
# **Reading the two tables** (30 simulated trajectories each; my model, not the paper's data):
# * `raw` overflows a 32k window in every run, and most 150-turn runs overflow even 128k.
# * **Masking every turn is the most expensive strategy** despite the small context: each
#   time the oldest unmasked observation becomes a stub, the cached prefix ends there and
#   everything after it is re-prefilled at full price. Batching the masking every 10 turns
#   cuts the cost by more than half. This is the KV-cache trade-off Michael mentioned at
#   `[66m]`, with a number on it.
# * With the **128k window**, batched masking is the cheapest and costs about 60% of raw,
#   in the same direction as *The Complexity Trap*'s "halves cost". Compaction only
#   triggers late (at 96k), so it saves less, and the hybrid never needs its compaction
#   step, so it equals batched masking.
# * With the **tight 32k window**, masking alone is not enough: thought/action tokens are
#   never masked, and a few huge recent observations still overflow (67% of runs).
#   Compaction or the hybrid is needed. So "masking is as good as summarising" depends on
#   window size and trajectory length.
# * Masking causes **2–5× more re-reads** than compaction in this model, because a masked
#   observation is gone while a summary keeps half the details. Re-reads are where the
#   savings leak; the next cell raises how often old information is needed.

# %%
print("sensitivity at 32k: the agent needs old observations more often (p_need = 0.4)")
for s_ in ["compaction", "mask-batched", "hybrid"]:
    runs = [simulate(s_, seed=k, p_need=0.4) for k in range(30)]
    print(f"{s_:16s} cost {np.mean([x['cost'] for x in runs]):6.0f}k  re-reads {np.mean([x['rereads'] for x in runs]):5.1f}"
          f"  overflow {np.mean([x['overflow'] for x in runs]):.0%}")

# %% [markdown]
# With frequent look-backs, compaction is now cheaper than batched masking or the hybrid
# (fewer re-reads). Takeaway: pick the context strategy from **your** agent's traces
# (observation sizes, how often it looks back, window, cache pricing), not from one
# paper's benchmark.

# %% [markdown]
# ## Problem 9 — Progressive disclosure (skills)
# **Setup.** 40 skills; each has a ~40-token description and a ~1,500-token body. A task
# uses 2 skills. Option A: put every body in the system prompt. Option B: put only the
# descriptions there and load a body when the model asks for it.
#
# The risk of B: the model must recognise from the description that it needs a skill.
# Below, a keyword "selector" stands in for the model (scripted, not an LLM).

# %%
skills = {f"skill_{i}": ("handles " + w, 1500) for i, w in enumerate(
    ["pdf forms", "excel formulas", "docx tracked changes", "pptx layouts", "csv cleaning",
     "git bisect", "docker builds", "sql migrations"] + [f"topic{i}" for i in range(32)])}
desc_tokens = 40 * len(skills)
all_bodies = sum(b for _, b in skills.values())
print(f"A: all bodies in prompt   = {all_bodies + desc_tokens:6d} tokens on every call")
print(f"B: descriptions + 2 loads = {desc_tokens + 2*1500:6d} tokens (after loading)")

def select(task, skills):
    return [k for k, (d, _) in skills.items() if any(w in task for w in d.split()[1:])]
for task in ["fill the pdf forms for the visa", "fix the broken spreadsheet totals"]:
    print(f"{task!r:40s} -> {select(task, skills)}")

# %% [markdown]
# **Takeaway.** B is ~13× cheaper per call here. But the second task needed the Excel
# skill and got nothing: "spreadsheet totals" doesn't match "excel formulas". Real
# models match more cleverly than keywords, but the failure mode is the same:
# **progressive disclosure moves the problem from context size to skill discovery**, so
# descriptions must be written for the way users phrase tasks. Evaluate skill
# triggering like you would evaluate retrieval (Lecture 3).
