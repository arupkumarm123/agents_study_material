# %% [markdown]
# # Lecture 5 — Solved problems: build the framework abstractions yourself
#
# The best way to understand DSPy/LangGraph/Temporal is to build tiny versions. Offline;
# the "LM" is a simulated extractor whose accuracy depends on what its instruction says,
# so prompt optimization has something real to find. (Real LMs are noisier; the mechanics
# are the same.)
#
# 1. Signatures + an adapter (render prompt, parse output, fall back, validate types)
# 2. Modules: Predict and ChainOfThought, composed in a `forward()`
# 3. A minimal optimizer: search instructions on a train set, report test accuracy with a CI
# 4. A LangGraph-style state graph with conditional edges
# 5. Durable execution: retries with backoff and an event history (Temporal-style)
# 6. Tracing spans for observability

# %%
import re, json, math, random, time, datetime as dt, typing
from dataclasses import dataclass, field
random.seed(0)

# %% [markdown]
# ## Problem 1 — Signatures and an adapter
# A signature declares fields and types; the docstring is the instruction. The adapter
# renders a prompt, parses `[[ ## field ## ]]` blocks (DSPy's chat format), falls back to
# JSON, and validates types.

# %%
class Field:
    def __init__(self, kind, type_, desc=""): self.kind, self.type, self.desc = kind, type_, desc
def In(t=str, desc=""): return Field("in", t, desc)
def Out(t=str, desc=""): return Field("out", t, desc)

class Signature:
    @classmethod
    def fields(cls, kind): return {k: v for k, v in vars(cls).items() if isinstance(v, Field) and v.kind == kind}
    @classmethod
    def instruction(cls): return (cls.__doc__ or "").strip()

class ExtractEvent(Signature):
    """Extract event details from the email."""
    email = In(str)
    date = Out(typing.Optional[str], "YYYY-MM-DD")
    start_time = Out(typing.Optional[str], "HH:MM")
    duration_minutes = Out(typing.Optional[int])

def render(sig, inputs, instruction=None):
    lines = [f"Your objective: {instruction or sig.instruction()}", "Output fields:"]
    lines += [f"- {k} ({getattr(f.type, '__name__', str(f.type))}){': ' + f.desc if f.desc else ''}" for k, f in sig.fields("out").items()]
    lines += [f"[[ ## {k} ## ]]\n{v}" for k, v in inputs.items()]
    return "\n".join(lines)

def coerce(value, t):
    if value in (None, "None", "null", ""): return None
    base = [a for a in typing.get_args(t) if a is not type(None)] or [t]
    return base[0](value)

def parse(sig, text):
    outs = sig.fields("out")
    found = dict(re.findall(r"\[\[ ## (\w+) ## \]\]\s*\n(.*?)(?=\n\[\[|\Z)", text, re.S))
    if not all(k in found for k in outs):                 # fallback: JSON adapter
        try: found = json.loads(text[text.index("{"): text.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError): raise ValueError("unparseable LM output")
    return {k: coerce(str(found.get(k)).strip() if found.get(k) is not None else None, f.type) for k, f in outs.items()}

print(render(ExtractEvent, {"email": "Meeting Friday at 10am"}))
print(parse(ExtractEvent, "[[ ## date ## ]]\n2026-10-09\n[[ ## start_time ## ]]\n10:00\n[[ ## duration_minutes ## ]]\nNone"))
print(parse(ExtractEvent, 'Sure! {"date": "2026-10-09", "start_time": "10:00", "duration_minutes": 30}'))

# %% [markdown]
# ## A simulated LM
# It parses emails with rules, but makes the *mistakes small models make* unless the
# instruction tells it otherwise: 12-hour times stay unconverted, relative dates aren't
# resolved, and missing durations get guessed.

# %%
TODAY = dt.date(2026, 10, 5)  # a Monday
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def sim_lm(prompt):
    instr = prompt.split("\n")[0].lower(); email = prompt.split("[[ ## email ## ]]\n")[1].lower()
    m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", email)
    start = None
    if m:
        h, mm, ap = int(m.group(1)), m.group(2) or "00", m.group(3)
        if "24-hour" in instr: h = h % 12 + (12 if ap == "pm" else 0)
        start = f"{h:02d}:{mm}"
    date = None
    if (d := re.search(r"(\d{4}-\d{2}-\d{2})", email)): date = d.group(1)
    else:
        for i, wd in enumerate(WEEKDAYS):
            if wd in email:
                date = (TODAY + dt.timedelta(days=(i - TODAY.weekday()) % 7)).isoformat() if "relative" in instr else wd
    dur = re.search(r"(\d+)\s*(?:minutes|min)", email); hr = re.search(r"(\d+)\s*hour", email)
    duration = int(dur.group(1)) if dur else 60 * int(hr.group(1)) if hr else (None if "none if" in instr else 60)
    return f"[[ ## date ## ]]\n{date}\n[[ ## start_time ## ]]\n{start}\n[[ ## duration_minutes ## ]]\n{duration}"

# %% [markdown]
# ## Problem 2 — Modules and composition

# %%
class Predict:
    def __init__(self, sig, lm=sim_lm, instruction=None): self.sig, self.lm, self.instruction = sig, lm, instruction
    def __call__(self, **inputs): return parse(self.sig, self.lm(render(self.sig, inputs, self.instruction)))

class ChainOfThought(Predict):
    """Same contract; the prompt asks for a 'reasoning' field first (ignored by our sim LM)."""
    def __call__(self, **inputs):
        prompt = render(self.sig, inputs, self.instruction).replace("Output fields:", "Output fields:\n- reasoning (str): think step by step first")
        return parse(self.sig, self.lm(prompt))

class UpdateCalendar:
    def __init__(self): self.extract = ChainOfThought(ExtractEvent); self.calendar = []
    def forward(self, email):
        d = self.extract(email=email)
        if not (d["date"] and d["start_time"]): return {"event": None, "status": "no event found"}
        self.calendar.append(d); return {"event": d, "status": "added"}

prog = UpdateCalendar()
print(prog.forward("Thesis committee meeting on Friday at 2pm for 1 hour."))
print(prog.forward("Your OpenRouter credits have arrived!"))

# %% [markdown]
# Note the bug: "Friday" and "2pm" pass straight through as `friday` / `02:00`. That's what
# an un-optimized small model does. Let's measure it.

# %% [markdown]
# ## Problem 3 — A minimal instruction optimizer
# Data: 50 synthetic emails with gold labels, split 30/20. Metric: exact match on
# (date, start_time, duration). Candidate instructions come from a "proposer" (here a fixed
# list; GEPA/MIPRO would generate them by reflecting on failures). Select on **train**,
# report on **test** with a Wilson 95% CI.

# %%
def make_email(i):
    wd = random.choice(WEEKDAYS[:5]); h = random.randint(1, 11); ap = random.choice(["am", "pm"])
    use_abs = random.random() < 0.3; dur = random.choice([None, 30, 45, 90])
    date = (TODAY + dt.timedelta(days=(WEEKDAYS.index(wd) - TODAY.weekday()) % 7)).isoformat()
    when = date if use_abs else wd
    text = f"Hi! Event #{i} is on {when} at {h}{ap}" + (f", lasting {dur} minutes." if dur else ".")
    gold = {"date": date, "start_time": f"{h % 12 + (12 if ap == 'pm' else 0):02d}:00", "duration_minutes": dur}
    return text, gold

data = [make_email(i) for i in range(50)]; train, test = data[:30], data[30:]

def accuracy(instruction, split):
    p = Predict(ExtractEvent, instruction=instruction)
    return sum(p(email=e) == g for e, g in split) / len(split)

def wilson(p, n, z=1.96):
    c = (p + z*z/(2*n)) / (1 + z*z/n); h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n); return max(0, c-h), min(1, c+h)

candidates = [
    ExtractEvent.instruction(),
    "Extract event details. Use a 24-hour clock.",
    "Extract event details. Use a 24-hour clock and resolve relative weekdays to dates.",
    "Extract event details. Use a 24-hour clock, resolve relative weekdays to dates, and use None if no duration is stated.",
]
scores = [(accuracy(c, train), c) for c in candidates]
for s, c in scores: print(f"train={s:.2f}  {c}")
best = max(scores)[1]
for label, instr in [("baseline", candidates[0]), ("optimized", best)]:
    acc = accuracy(instr, test); lo, hi = wilson(acc, len(test))
    print(f"{label:9s} test acc = {acc:.2f}  (95% CI {lo:.2f}-{hi:.2f}, n={len(test)})")

# %% [markdown]
# **Takeaways.** (1) The optimizer only *selects*; the gains come from the proposer finding
# instructions that fix real failure modes, which is why GEPA reflects on failed traces.
# (2) Even a perfect 20/20 has a CI reaching down to the low 80s. (3) The metric defines
# "correct": change it and the optimizer optimizes something else.

# %% [markdown]
# ## Problem 4 — A LangGraph-style state graph

# %%
END = "__end__"
class StateGraph:
    def __init__(self): self.nodes, self.edges, self.cond = {}, {}, {}
    def add_node(self, name, fn): self.nodes[name] = fn
    def add_edge(self, a, b): self.edges[a] = b
    def add_conditional_edges(self, a, router): self.cond[a] = router
    def invoke(self, state, start, max_steps=20):
        node, trace = start, []
        for _ in range(max_steps):
            if node == END: return state, trace
            update = self.nodes[node](state); state = {**state, **update}; trace.append((node, list(update)))
            node = self.cond[node](state) if node in self.cond else self.edges.get(node, END)
        raise RuntimeError("step budget exceeded")

extract_lm = Predict(ExtractEvent, instruction=best)
g = StateGraph()
g.add_node("extract", lambda s: {"details": extract_lm(email=s["email"])})
g.add_node("pick_emoji", lambda s: {"emoji": "🦷" if "dentist" in s["email"].lower() else "📅"})
g.add_node("add_to_calendar", lambda s: {"status": f"added {s['details']['date']} {s['details']['start_time']} {s['emoji']}"})
g.add_conditional_edges("extract", lambda s: "pick_emoji" if s["details"]["date"] and s["details"]["start_time"] else END)
g.add_edge("pick_emoji", "add_to_calendar"); g.add_edge("add_to_calendar", END)

for email in ["Dentist appointment confirmed for Thursday at 3pm.", "OpenRouter credits have arrived."]:
    state, trace = g.invoke({"email": email}, "extract")
    print(trace, "->", state.get("status", "no event"))

# %% [markdown]
# ## Problem 5 — Durable execution with retries and an event history
# A flaky activity times out twice before succeeding. Temporal-style execution retries with exponential
# backoff, records every attempt, and lets a crashed workflow *resume* from history instead of
# re-running completed activities.

# %%
@dataclass
class History:
    events: list = field(default_factory=list)
    def completed(self, name):
        return next((e["result"] for e in self.events if e["activity"] == name and e["status"] == "completed"), None)

def run_activity(hist, name, fn, max_attempts=5, base_delay=0.01):
    if (done := hist.completed(name)) is not None:
        hist.events.append({"activity": name, "status": "replayed"}); return done
    for attempt in range(1, max_attempts + 1):
        try:
            r = fn(); hist.events.append({"activity": name, "status": "completed", "attempt": attempt, "result": r}); return r
        except Exception as e:
            hist.events.append({"activity": name, "status": "failed", "attempt": attempt, "error": str(e)})
            time.sleep(base_delay * 2 ** (attempt - 1))
    raise RuntimeError(f"{name} exhausted retries")

_calls = {"n": 0}
def flaky_emoji():                      # fails on its first two calls, like a transient outage
    _calls["n"] += 1
    if _calls["n"] <= 2: raise TimeoutError("emoji service timeout")
    return "📅"

hist = History()
run_activity(hist, "extract", lambda: "details")
run_activity(hist, "pick_emoji", flaky_emoji)
print("-- worker crashes here; a new worker replays history --")
run_activity(hist, "extract", lambda: 1 / 0)      # would crash if re-executed; replay skips it
run_activity(hist, "add_to_calendar", lambda: "ok")
for e in hist.events: print({k: v for k, v in e.items() if k != "result"})

# %% [markdown]
# **Takeaway.** Completed activities are *replayed from history*, not re-executed, so
# non-idempotent side effects (sending an email, charging a card) don't happen twice.

# %% [markdown]
# ## Problem 6 — Tracing spans

# %%
TRACE = []
def traced(name):
    def deco(fn):
        def wrap(*a, **k):
            t0 = time.perf_counter(); err = None
            try: return fn(*a, **k)
            except Exception as e: err = repr(e); raise
            finally: TRACE.append({"span": name, "ms": round(1000 * (time.perf_counter() - t0), 2), "error": err})
        return wrap
    return deco

@traced("lm.extract")
def traced_extract(email): return extract_lm(email=email)
@traced("tool.calendar_add")
def traced_add(d):
    if d["date"] is None: raise ValueError("no date")
    return "ok"

for email in ["Standup on Monday at 9am for 15 minutes.", "No event here."]:
    try: traced_add(traced_extract(email))
    except ValueError: pass
for s in TRACE: print(s)

# %% [markdown]
# **Takeaway.** Even this tiny trace answers the questions you'll ask in production: which
# step failed, how often, and how long each step took.
