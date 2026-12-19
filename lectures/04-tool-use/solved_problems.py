# %% [markdown]
# # Lecture 4 — Solved problems: tool calling from the inside
#
# Offline and dependency-free. Problems:
# 1. A function-calling harness: auto-generate JSON schemas from Python signatures, validate, dispatch.
# 2. Toolformer's usefulness filter on a toy language model.
# 3. Gorilla/BFCL-style AST matching: correct vs wrong vs hallucinated calls.
# 4. A minimal in-process MCP-style JSON-RPC server with `tools/list`, `tools/call` and auth.
# 5. pass@k vs pass^k: why reliability is a different number.
# 6. Relevance detection: refusing when no tool fits.

# %%
import ast, inspect, json, math, typing
from collections import Counter
import numpy as np
rng = np.random.default_rng(0)

# %% [markdown]
# ## Problem 1 — A function-calling harness
# Build a registry where `@tool` turns a typed Python function into a JSON schema (what you'd
# send to a model), and `dispatch()` validates a model's call before executing it.

# %%
PY2JSON = {int: "integer", float: "number", str: "string", bool: "boolean"}
REGISTRY = {}

def tool(fn):
    sig, hints = inspect.signature(fn), typing.get_type_hints(fn)
    props, required = {}, []
    for name, p in sig.parameters.items():
        t = hints[name]
        if typing.get_origin(t) is typing.Literal:
            props[name] = {"type": "string", "enum": list(typing.get_args(t))}
        else:
            props[name] = {"type": PY2JSON[t]}
        if p.default is inspect.Parameter.empty: required.append(name)
    REGISTRY[fn.__name__] = {"fn": fn, "schema": {"name": fn.__name__, "description": (fn.__doc__ or "").strip(),
                             "parameters": {"type": "object", "properties": props, "required": required}}}
    return fn

@tool
def get_weather(city: str, units: typing.Literal["metric", "imperial"] = "metric") -> str:
    """Current weather for a city."""
    return f"{city}: 21C, sunny" if units == "metric" else f"{city}: 70F, sunny"

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers exactly."""
    return a * b

print(json.dumps(REGISTRY["get_weather"]["schema"], indent=1))

# %%
def check(args, schema):
    errs, P = [], schema["parameters"]
    errs += [f"missing '{r}'" for r in P["required"] if r not in args]
    for k, v in args.items():
        spec = P["properties"].get(k)
        if not spec: errs.append(f"unknown argument '{k}'"); continue
        ok = {"integer": isinstance(v, int) and not isinstance(v, bool), "number": isinstance(v, (int, float)),
              "string": isinstance(v, str), "boolean": isinstance(v, bool)}[spec["type"]]
        if not ok: errs.append(f"'{k}' must be {spec['type']}")
        if "enum" in spec and v not in spec["enum"]: errs.append(f"'{k}' must be one of {spec['enum']}")
    return errs

def dispatch(call_json: str):
    try: call = json.loads(call_json)
    except json.JSONDecodeError as e: return {"error": f"invalid JSON: {e.msg}"}
    entry = REGISTRY.get(call.get("name"))
    if not entry: return {"error": f"no tool named {call.get('name')!r}; available: {list(REGISTRY)}"}
    errs = check(call.get("arguments", {}), entry["schema"])
    if errs: return {"error": "; ".join(errs)}
    try: return {"result": entry["fn"](**call["arguments"])}
    except Exception as e: return {"error": f"tool raised {type(e).__name__}: {e}"}

for c in ['{"name":"multiply","arguments":{"a":17423,"b":892}}',
          '{"name":"get_weather","arguments":{"city":"Stanford","units":"kelvin"}}',
          '{"name":"get_wether","arguments":{"city":"Stanford"}}',
          '{"name":"multiply","arguments":{"a":"3","b":4}}', '{"name": multiply}']:
    print(f"{c:62s} -> {dispatch(c)}")

# %% [markdown]
# **Takeaway.** Every error message is written for the *model* to read next turn: name the
# problem and the legal options. `17423 × 892 = 15,541,316` exactly, the lecture's example.

# %% [markdown]
# ## Problem 2 — Toolformer's filter
# Keep an API call at position i iff `L⁻ − L⁺ ≥ τ_f`, where `L⁺` is the weighted loss of the
# continuation given the call *and its result*, and `L⁻ = min(L(no call), L(call, no result))`.
# We use a toy LM that assigns higher probability to tokens it has "seen" in its context.

# %%
def toy_lm_logprob(context, token, vocab_size=1000):
    """Unigram-with-copy toy: tokens present in the context are 30x more likely."""
    seen = Counter(context.lower().split())
    weight = 30 if token.lower() in seen else 1
    return math.log(weight / (vocab_size + 29 * len(seen)))

def weighted_loss(prefix, continuation, decay=0.8):
    toks, loss, ws = continuation.split(), 0.0, []
    for j, t in enumerate(toks):
        w = decay ** j; ws.append(w)
        loss -= w * toy_lm_logprob(prefix + " " + " ".join(toks[:j]), t)
    return loss / sum(ws)

prefix, continuation = "Pittsburgh is known as", "the Steel City"
call_no_result = '[QA("What other name is Pittsburgh known by?")]'
call_with_result = '[QA("What other name is Pittsburgh known by?") -> the Steel City]'
L_none = weighted_loss(prefix, continuation)
L_noresult = weighted_loss(prefix + " " + call_no_result, continuation)
L_plus = weighted_loss(prefix + " " + call_with_result, continuation)
L_minus = min(L_none, L_noresult)
print(f"L(no call)={L_none:.2f}  L(call, no result)={L_noresult:.2f}  L+(call+result)={L_plus:.2f}")
print(f"usefulness L- - L+ = {L_minus - L_plus:.2f} -> keep if >= tau_f (e.g. 1.0): {L_minus - L_plus >= 1.0}")

useless = '[Calculator(2+2) -> 4]'
print("calculator call usefulness:", round(L_minus - weighted_loss(prefix + " " + useless, continuation), 2))

# %% [markdown]
# **Takeaway.** The QA call is kept because its *result* makes "the Steel City" predictable;
# the calculator call is discarded. Note the baseline includes "call without result" so the
# model can't get credit merely for the call's text leaking hints.

# %% [markdown]
# ## Problem 3 — AST matching (Gorilla / BFCL)
# Parse a generated call and compare to an API database: unknown function path =
# **hallucination**; known function but wrong/missing args = **error**; else **correct**.

# %%
API_DB = {
    "torch.hub.load": {"required": {"repo_or_dir", "model"}, "values": {"repo_or_dir": {"snakers4/silero-models", "pytorch/vision"}}},
    "transformers.pipeline": {"required": {"task", "model"}, "values": {"task": {"automatic-speech-recognition", "translation"}}},
}

def call_name(node):
    parts = []
    while isinstance(node, ast.Attribute): parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name): parts.append(node.id)
    return ".".join(reversed(parts))

def ast_judge(code, intent_task=None):
    call = ast.parse(code, mode="eval").body
    name = call_name(call.func)
    if name not in API_DB: return "hallucination", name
    kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    spec = API_DB[name]
    if not spec["required"] <= set(kw): return "error: missing args", sorted(spec["required"] - set(kw))
    for k, allowed in spec["values"].items():
        if kw.get(k) not in allowed: return "hallucination: unknown value", (k, kw.get(k))
    if intent_task and kw.get("task") not in (None, intent_task): return "error: wrong API for intent", kw.get("task")
    return "correct", name

cases = [
    ('torch.hub.load(repo_or_dir="snakers4/silero-models", model="silero_stt")', None),
    ('torch.hub.load(repo_or_dir="pytorch/asr", model="asr", source="local")', None),   # the lecture's example
    ('transformers.pipeline(task="translation", model="t5-small")', "automatic-speech-recognition"),
    ('speechlib.transcribe(file="a.wav")', None),
    ('transformers.pipeline(task="automatic-speech-recognition")', None),
]
for code, intent in cases: print(f"{code:78s} -> {ast_judge(code, intent)}")

# %% [markdown]
# ## Problem 4 — An MCP-style server, in process
# JSON-RPC 2.0 messages for `tools/list` and `tools/call`, with an **inbound** token check so
# only the TA agent can call `post_grade`. The server holds the **outbound** LMS credential;
# the agent never sees it.

# %%
class MiniMCPServer:
    def __init__(self, lms_token, acl):
        self._lms_token, self.acl = lms_token, acl   # outbound secret stays server-side
        self.tools = {
            "list_assignments": ({"type": "object", "properties": {}}, lambda: ["HW1", "HW2"]),
            "post_grade": ({"type": "object", "properties": {"student": {"type": "string"}, "grade": {"type": "number"}},
                            "required": ["student", "grade"]}, lambda student, grade: f"posted {grade} for {student}"),
        }
    def handle(self, raw, agent_token):
        req = json.loads(raw); rid = req.get("id")
        allowed = self.acl.get(agent_token, set())
        if req["method"] == "tools/list":
            tools = [{"name": n, "inputSchema": s} for n, (s, _) in self.tools.items() if n in allowed]
            return json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}})
        if req["method"] == "tools/call":
            name, args = req["params"]["name"], req["params"].get("arguments", {})
            if name not in allowed:
                return json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32001, "message": f"not authorized for {name}"}})
            out = self.tools[name][1](**args)
            return json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": str(out)}]}})
        return json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}})

srv = MiniMCPServer(lms_token="SECRET-LMS", acl={"student-agent": {"list_assignments"}, "ta-agent": {"list_assignments", "post_grade"}})
call = lambda method, params, tok, i=1: srv.handle(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}), tok)
print("student sees:", call("tools/list", {}, "student-agent"))
print("student post_grade:", call("tools/call", {"name": "post_grade", "arguments": {"student": "s1", "grade": 100}}, "student-agent"))
print("TA post_grade:", call("tools/call", {"name": "post_grade", "arguments": {"student": "s1", "grade": 92}}, "ta-agent"))

# %% [markdown]
# **Takeaway.** Filtering `tools/list` by caller means the model never even *sees* tools it
# can't use, which is both safer and cheaper in context. Real MCP adds OAuth, transports,
# resources, prompts and more, but the request/response shape is this.

# %% [markdown]
# ## Problem 5 — pass@k vs pass^k
# With n trials and c successes, unbiased estimates: `pass@k = 1 − C(n−c,k)/C(n,k)` and
# `pass^k = C(c,k)/C(n,k)`.

# %%
def comb(n, k): return math.comb(n, k) if 0 <= k <= n else 0
def pass_at(n, c, k): return 1 - comb(n - c, k) / comb(n, k)
def pass_hat(n, c, k): return comb(c, k) / comb(n, k)

n = 8
print(" c | " + " | ".join(f"k={k}: pass@k  pass^k" for k in (1, 2, 4, 8)))
for c in (8, 7, 6, 4):
    print(f" {c} | " + " | ".join(f"     {pass_at(n,c,k):.2f}    {pass_hat(n,c,k):.2f}" for k in (1, 2, 4, 8)))

# %% [markdown]
# **Takeaway.** An agent that succeeds 6/8 times looks great on pass@4 (1.00) and poor on
# pass^4 (0.21). Customers experience something closer to pass^k.

# %% [markdown]
# ## Problem 6 — Relevance detection
# BFCL includes queries where *no* available function applies. A good policy refuses
# instead of forcing a call. Here's a crude keyword router showing the shape of the check.

# %%
TOOL_KEYWORDS = {"add": {"add", "plus", "sum", "+"}, "get_weather": {"weather", "temperature", "forecast"}}
def route(query):
    toks = set(query.lower().replace("?", " ").replace("*", " * ").replace("+", " + ").split())
    hits = [t for t, kws in TOOL_KEYWORDS.items() if toks & kws]
    return hits[0] if hits else "NO_TOOL: none of the available tools can do this"
for q in ["What is 2 + 3?", "What is 2 * 3?", "weather in Paris?"]:
    print(f"{q:20s} -> {route(q)}")

# %% [markdown]
# **Takeaway.** "What is 2*3" with only `add` available should be refused (or solved without
# tools if allowed), not mapped to `add(2, 3)`. Models over-call tools when the prompt
# implies they should use one; test for it explicitly.
