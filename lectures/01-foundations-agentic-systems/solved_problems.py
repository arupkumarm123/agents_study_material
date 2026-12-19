# %% [markdown]
# # Lecture 1 — Solved problems: the agent loop from scratch
#
# Everything here runs **offline**: the "LLM" is a scripted stand-in so you can see the
# mechanics without an API key. At the end there's an optional cell to plug in a real
# model via `litellm`.
#
# Problems
# 1. Build a ReAct loop (thought → action → observation) with two tools.
# 2. Quantify compounding error, and what retries/verification buy you.
# 3. Self-consistency: when does majority voting help, and when does it hurt?
# 4. Episodic memory retrieval with recency + importance + relevance (Generative Agents).
# 5. Validate tool-call arguments before executing them.

# %%
import re, json, math, random
from collections import Counter
random.seed(0)

# %% [markdown]
# ## Problem 1 — A minimal ReAct agent
#
# **Task.** Answer the lecture's HotpotQA example: *"Aside from the Apple Remote, what
# other device can control the program Apple Remote was originally designed to interact
# with?"* using a `search` tool over a tiny wiki and a `finish` action.
#
# **Approach.** The loop owns control flow; the model only emits text in the format
# `Thought: ... / Action: tool[arg]`. The loop parses the action, runs the tool, appends
# `Observation: ...`, and stops on `finish` or a step budget.

# %%
WIKI = {
    "apple remote": "The Apple Remote is a remote control introduced in October 2005 by Apple, "
                    "originally designed to control the Front Row media center program.",
    "front row (software)": "Front Row is a discontinued media center software. It is controlled "
                            "by an Apple Remote or the keyboard function keys.",
}

def search(q: str) -> str:
    key = q.strip().lower()
    if key in WIKI:
        return WIKI[key]
    similar = [k for k in WIKI if key.split()[0] in k]
    return f"Could not find [{q}]. Similar: {similar}"

TOOLS = {"search": search}

class ScriptedLLM:
    """Stands in for an LLM: returns the next scripted step given the transcript so far.
    A real model would generate these; the loop code would not change."""
    def __init__(self, steps): self.steps, self.i = steps, 0
    def __call__(self, transcript: str) -> str:
        out = self.steps[min(self.i, len(self.steps) - 1)]; self.i += 1
        return out

script = [
    "Thought: I need to find what Apple Remote was designed to control.\nAction: search[Apple Remote]",
    "Thought: It controls Front Row. Search Front Row.\nAction: search[Front Row]",
    "Thought: Not found; try the disambiguated title.\nAction: search[Front Row (software)]",
    "Thought: Front Row is controlled by Apple Remote or keyboard function keys.\nAction: finish[keyboard function keys]",
]

ACTION_RE = re.compile(r"Action:\s*(\w+)\[(.*)\]\s*$", re.S)

def react(question, llm, max_steps=6, verbose=True):
    transcript = f"Question: {question}\n"
    for step in range(1, max_steps + 1):
        out = llm(transcript)
        transcript += out + "\n"
        m = ACTION_RE.search(out)
        if not m:
            transcript += "Observation: Invalid action format. Use Action: tool[arg].\n"
            continue
        tool, arg = m.group(1), m.group(2)
        if tool == "finish":
            if verbose: print(transcript)
            return arg, step
        obs = TOOLS[tool](arg) if tool in TOOLS else f"Unknown tool {tool}"
        transcript += f"Observation: {obs}\n"
    if verbose: print(transcript)
    return None, max_steps

answer, steps = react("Aside from the Apple Remote, what other device can control the program "
                      "Apple Remote was originally designed to interact with?", ScriptedLLM(script))
print("ANSWER:", answer, "| steps:", steps)

# %% [markdown]
# **Takeaways.** (a) The *environment feedback* ("Could not find... Similar:") is what lets
# the agent recover in step 3; CoT-only reasoning has no such signal. (b) The loop needs a
# step budget and a handler for malformed actions; both are agent-engineering decisions,
# not model decisions.

# %% [markdown]
# ## Problem 2 — Compounding error
#
# **Question.** A task needs `n` sequential steps; each succeeds independently with
# probability `p`. (a) End-to-end success? (b) If each step has a verifier that catches a
# failure with probability `c` and allows up to `r` retries, what's the new per-step success?
#
# **Solution.** (a) `p**n`. (b) A step fails for good only if every attempt fails *and*
# either the verifier misses one failure (silently accepted) or retries run out.
# Per attempt: succeed `p`; fail-and-caught `(1-p)c` → retry; fail-and-missed `(1-p)(1-c)` → error.
# So `P(step ok) = p * sum_{k=0..r} ((1-p)c)^k`.

# %%
def step_success(p, c=0.0, r=0):
    q = (1 - p) * c
    return p * sum(q**k for k in range(r + 1))

for p in (0.90, 0.95, 0.99):
    row = [f"n={n}: {p**n:5.1%}" for n in (5, 10, 20, 50)]
    print(f"p={p}:", " | ".join(row))

print()
p, n = 0.95, 20
for c, r in [(0, 0), (0.5, 1), (0.8, 2), (0.95, 3)]:
    ps = step_success(p, c, r)
    print(f"verifier catch={c:.2f}, retries={r}: per-step={ps:.4f}, 20-step success={ps**n:.1%}")

# %%
# Monte-Carlo check of the formula
def simulate(p, c, r, n, trials=20000):
    ok = 0
    for _ in range(trials):
        good = True
        for _ in range(n):
            for attempt in range(r + 1):
                if random.random() < p: break          # success
                if random.random() >= c: good = False; break  # failure slipped through
            else:
                good = False                            # retries exhausted
            if not good: break
        ok += good
    return ok / trials
print("simulated:", simulate(0.95, 0.8, 2, 20), " formula:", step_success(0.95, 0.8, 2) ** 20)

# %% [markdown]
# **Takeaway.** Going from 95% → 99% per step matters more than adding steps of cleverness,
# and a *good verifier* (high `c`) is what makes retries worth anything. This is why later
# lectures spend so much time on evaluators. Caveat: real step failures are **not
# independent**: a wrong early assumption poisons later steps, so `p**n` is optimistic in
# some ways and pessimistic in others (the agent can sometimes recover).

# %% [markdown]
# ## Problem 3 — Self-consistency (majority vote)
#
# **Question.** Each sampled chain is correct with probability `p`; wrong answers are spread
# over `m` distinct wrong values. What's the accuracy of a majority vote over `k` samples?
#
# **Solution by simulation.** Note the case people forget: if wrong answers are
# *concentrated* (m=1) and p < 0.5, voting makes things **worse**.

# %%
def vote_accuracy(p, k, m, trials=20000):
    hits = 0
    for _ in range(trials):
        votes = Counter("right" if random.random() < p else f"wrong{random.randrange(m)}" for _ in range(k))
        top = votes.most_common()
        best = [a for a, c in top if c == top[0][1]]
        hits += random.choice(best) == "right"
    return hits / trials

for p, m in [(0.6, 1), (0.4, 1), (0.4, 5), (0.3, 10)]:
    accs = [f"k={k}: {vote_accuracy(p, k, m):.2f}" for k in (1, 5, 15)]
    print(f"p={p}, wrong-answer spread m={m}:", " | ".join(accs))

# %% [markdown]
# **Takeaway.** Voting amplifies whichever answer is *most common*. It helps when errors are
# diverse (many different wrong answers) and hurts when the model is confidently,
# consistently wrong. You cannot know which regime you're in without an eval set.

# %% [markdown]
# ## Problem 4 — Episodic memory retrieval (Generative Agents scoring)
#
# Park et al. score each memory by `α·recency + β·importance + γ·relevance`, with recency
# decaying exponentially per hour since last access. Below, relevance is a bag-of-words
# cosine stand-in for an embedding model.

# %%
def cosine(a, b):
    A, B = Counter(a.lower().split()), Counter(b.lower().split())
    num = sum(A[w] * B[w] for w in A)
    return num / (math.sqrt(sum(v * v for v in A.values())) * math.sqrt(sum(v * v for v in B.values())) or 1)

memories = [  # (text, hours_ago, importance 1-10)
    ("ate breakfast cereal in the kitchen", 1, 1),
    ("Isabella invited me to the valentine party at the cafe", 30, 8),
    ("talked with Klaus about his research paper on gentrification", 5, 5),
    ("the cafe is out of coffee beans", 2, 3),
]

def retrieve(query, k=2, decay=0.99, w=(1, 1, 1)):
    scored = []
    for text, hrs, imp in memories:
        rec, impn, rel = decay ** hrs, imp / 10, cosine(query, text)
        scored.append((w[0] * rec + w[1] * impn + w[2] * rel, text, round(rec, 2), impn, round(rel, 2)))
    return sorted(scored, reverse=True)[:k]

for row in retrieve("what party is at the cafe?"):
    print(row)
print("--- recency-heavy weights")
for row in retrieve("what party is at the cafe?", w=(3, 1, 1)):
    print(row)

# %% [markdown]
# **Takeaway.** Retrieval quality depends on hand-set weights; shift them and different
# "memories" surface. That's an un-learned hyperparameter hiding inside most memory systems.

# %% [markdown]
# ## Problem 5 — Validate tool arguments before execution
#
# The lecture's tool-call anatomy: select → args → **validate** → execute → return.
# Implement the validate step for a small JSON-schema subset and return errors the model
# can act on (rather than crashing).

# %%
READ_FILE_SCHEMA = {"name": "read_file", "parameters": {
    "type": "object", "required": ["path"],
    "properties": {"path": {"type": "string"}, "max_bytes": {"type": "integer", "minimum": 1}}}}

PY = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict}

def validate(args: dict, schema: dict):
    errs, params = [], schema["parameters"]
    for r in params.get("required", []):
        if r not in args: errs.append(f"missing required '{r}'")
    for k, v in args.items():
        spec = params["properties"].get(k)
        if spec is None: errs.append(f"unexpected argument '{k}'"); continue
        if not isinstance(v, PY[spec["type"]]) or (spec["type"] == "integer" and isinstance(v, bool)):
            errs.append(f"'{k}' should be {spec['type']}, got {type(v).__name__}")
        elif "minimum" in spec and v < spec["minimum"]:
            errs.append(f"'{k}' must be >= {spec['minimum']}")
    return errs

for call in ['{"path": "test.py"}', '{"path": 3}', '{"file": "test.py"}', '{"path": "a", "max_bytes": 0}']:
    print(call, "->", validate(json.loads(call), READ_FILE_SCHEMA) or "OK")

# %% [markdown]
# **Takeaway.** Returning *specific* validation errors as the observation lets the model
# self-correct on the next turn; constrained decoding (Lecture 2) prevents some of these
# errors from being generated at all.

# %% [markdown]
# ## Optional — run Problem 1 with a real model
# Set e.g. `ANTHROPIC_API_KEY` and `pip install litellm`, then flip `USE_REAL_LLM`.

# %%
USE_REAL_LLM = False
if USE_REAL_LLM:
    import litellm
    SYSTEM = ("Answer by interleaving lines 'Thought: ...' and 'Action: search[query]' or "
              "'Action: finish[answer]'. Emit exactly one Thought and one Action per turn.")
    def real_llm(transcript):
        r = litellm.completion(model="anthropic/claude-sonnet-5-5", max_tokens=200,
                               messages=[{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": transcript}])
        return r.choices[0].message.content.split("Observation:")[0].strip()
    print(react("Aside from the Apple Remote, what other device can control the program "
                "Apple Remote was originally designed to interact with?", real_llm))
