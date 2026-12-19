# %% [markdown]
# # Lecture 2 — Solved problems: LLM internals that matter to agent builders
#
# Pure NumPy, no API keys. Problems:
# 1. Sampling: temperature (the right and the wrong way), top-k, top-p.
# 2. Causal self-attention from scratch, and linear attention as an RNN (prove both forms agree).
# 3. KV-cache memory arithmetic for real model shapes.
# 4. Roofline: why prefill is compute-bound and decode is memory-bound.
# 5. Speculative decoding: expected tokens per target forward pass.
# 6. Repeated sampling: the unbiased pass@k estimator.
# 7. Constrained decoding: a tiny JSON finite-state machine.
# 8. Prefix caching: append vs insert.

# %%
import numpy as np, math, json, re
rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Problem 1 — Temperature, top-k, top-p
# The slide says "divide the probabilities by T and renormalize". Let's test that claim
# against the correct method (divide the **logits**).

# %%
vocab = ["be", "begin", "go", "start", "get", "become", "enter", "take", "end", "graduate"]
probs = np.array([.1501, .0855, .0627, .0496, .0390, .0342, .0313, .0220, .0192, .0180])
probs = probs / probs.sum()
logits = np.log(probs)

def softmax(x): e = np.exp(x - x.max()); return e / e.sum()

for T in (0.5, 1.0, 2.0):
    wrong = (probs / T) / (probs / T).sum()   # slide's wording
    right = softmax(logits / T)              # correct
    print(f"T={T}: wrong top-3={wrong[:3]}  correct top-3={right[:3]}")

# %% [markdown]
# The "wrong" version is identical for every T: scaling all probabilities by a constant
# and renormalizing is a no-op. Correct temperature sharpens (T<1) or flattens (T>1).

# %%
def top_k(p, k):
    q = np.zeros_like(p); idx = np.argsort(p)[::-1][:k]; q[idx] = p[idx]; return q / q.sum()

def top_p(p, thresh):
    order = np.argsort(p)[::-1]; cum = np.cumsum(p[order])
    keep = order[: np.searchsorted(cum, thresh) + 1]
    q = np.zeros_like(p); q[keep] = p[keep]; return q / q.sum()

print("top-k=3 keeps:", [vocab[i] for i in np.nonzero(top_k(probs, 3))[0]])
print("top-p=0.5 keeps:", [vocab[i] for i in np.nonzero(top_p(probs, 0.5))[0]])
print("entropy (bits) T=0.5/1/2:", [round(float(-(q*np.log2(q)).sum()), 2) for q in (softmax(logits/.5), probs, softmax(logits/2))])

# %% [markdown]
# ## Problem 2 — Causal attention, and linear attention as an RNN
# **(a)** Implement `softmax(QKᵀ/√d + mask) V`. **(b)** Implement linear attention with a
# feature map φ in its *parallel* form and its *recurrent* form (state `S`, normaliser `z`)
# and show they produce the same outputs. This is the core identity of Katharopoulos et al.

# %%
n, d = 6, 4
X = rng.normal(size=(n, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) / math.sqrt(d) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv

def causal_softmax_attention(Q, K, V):
    scores = Q @ K.T / math.sqrt(Q.shape[1])
    scores = np.where(np.tril(np.ones_like(scores)) == 1, scores, -np.inf)
    A = np.exp(scores - scores.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    return A @ V, A

out, A = causal_softmax_attention(Q, K, V)
print("attention matrix (rows sum to 1, upper triangle is 0):\n", A)

# %%
phi = lambda x: np.where(x > 0, x + 1, np.exp(x))  # elu(x)+1, keeps features positive

def linear_attention_parallel(Q, K, V):
    Qf, Kf = phi(Q), phi(K)
    scores = np.tril(Qf @ Kf.T)                     # causal, no softmax
    return (scores @ V) / scores.sum(1, keepdims=True)

def linear_attention_recurrent(Q, K, V):
    S = np.zeros((K.shape[1], V.shape[1])); z = np.zeros(K.shape[1]); outs = []
    for t in range(len(Q)):
        k, q = phi(K[t]), phi(Q[t])
        S += np.outer(k, V[t]); z += k              # constant-size state, like an RNN
        outs.append(q @ S / (q @ z))
    return np.array(outs)

p_out, r_out = linear_attention_parallel(Q, K, V), linear_attention_recurrent(Q, K, V)
print("parallel == recurrent:", np.allclose(p_out, r_out))
print("state size is d x d =", (d, d), "regardless of sequence length n =", n)

# %% [markdown]
# **Takeaway.** The recurrent form needs O(d²) memory however long the input; softmax
# attention keeps all n keys (the KV cache). The fixed state is why linear models struggle
# to recall a specific "needle" from far back.

# %% [markdown]
# ## Problem 3 — KV-cache size
# `bytes = 2 (K and V) × layers × kv_heads × head_dim × tokens × bytes_per_value`.
# Shapes below are illustrative of public 8B/70B-class models with grouped-query attention.

# %%
def kv_cache_gb(layers, kv_heads, head_dim, tokens, bytes_per=2, batch=1):
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per * batch / 1e9

for name, L, H, D in [("8B-class (32L, 8 KV heads)", 32, 8, 128), ("70B-class (80L, 8 KV heads)", 80, 8, 128),
                      ("same 8B without GQA (32 KV heads)", 32, 32, 128)]:
    print(f"{name:36s}", " | ".join(f"{t//1000}k tok: {kv_cache_gb(L, H, D, t):6.1f} GB" for t in (8_000, 128_000, 1_000_000)))

# %% [markdown]
# **Takeaway.** A 1M-token context on a 70B-class model needs hundreds of GB just for the
# cache of *one* sequence. Agents that keep huge transcripts pay for it in memory, which
# shows up as price and latency.

# %% [markdown]
# ## Problem 4 — Roofline: prefill vs decode
# Arithmetic intensity = FLOPs / bytes moved. For a matmul of `n` tokens through a weight
# matrix `d×d` (fp16): FLOPs ≈ 2·n·d², bytes ≈ 2·d² (weights dominate when n is small).
# So intensity ≈ n FLOPs/byte. A GPU with 1000 TFLOP/s and 3.35 TB/s has a ridge point of
# ~300 FLOPs/byte.

# %%
peak_flops, bandwidth = 1000e12, 3.35e12
ridge = peak_flops / bandwidth
print(f"ridge point ≈ {ridge:.0f} FLOPs/byte")
for label, n_tokens in [("decode, batch 1", 1), ("decode, batch 64", 64), ("prefill 2k-token prompt", 2048)]:
    intensity = n_tokens  # from the derivation above
    bound = "memory-bound" if intensity < ridge else "compute-bound"
    achieved = min(peak_flops, intensity * bandwidth)
    print(f"{label:26s} intensity≈{intensity:5d}  -> {bound:13s} ({achieved/peak_flops:5.1%} of peak FLOPs)")

# %% [markdown]
# **Takeaway.** Single-stream decoding uses well under 1% of the GPU's compute: it's
# waiting on memory. That's why batching and speculative decoding (which turn decode into
# mini-prefills) help so much.

# %% [markdown]
# ## Problem 5 — Speculative decoding
# If each draft token is accepted independently with probability α and the draft proposes
# k tokens, the expected number of tokens produced per target forward pass is
# `(1 − α^(k+1)) / (1 − α)` (accepted prefix plus the one token the target always adds).

# %%
def expected_tokens(alpha, k): return (1 - alpha ** (k + 1)) / (1 - alpha)

def simulate(alpha, k, trials=100_000):
    total = 0
    for _ in range(trials):
        acc = 0
        while acc < k and rng.random() < alpha: acc += 1
        total += acc + 1
    return total / trials

for alpha in (0.6, 0.8, 0.9):
    print(f"α={alpha}: " + " | ".join(f"k={k}: {expected_tokens(alpha,k):.2f}" for k in (2, 4, 8)),
          f"(sim k=4: {simulate(alpha,4):.2f})")

# %% [markdown]
# **Takeaway.** Gains saturate: with α=0.6, going from k=4 to k=8 barely helps, and each
# draft token still costs draft-model compute. Predictable domains (code) have higher α.

# %% [markdown]
# ## Problem 6 — pass@k without bias
# Draw n samples, c are correct. The naive estimate `1-(1-c/n)^k` is biased; the standard
# unbiased estimator (Chen et al., 2021) is `1 - C(n-c, k) / C(n, k)`.

# %%
def pass_at_k(n, c, k):
    if n - c < k: return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

n, c = 20, 3
for k in (1, 5, 10):
    print(f"k={k}: unbiased={pass_at_k(n,c,k):.3f}  naive={1-(1-c/n)**k:.3f}")

# %% [markdown]
# **Takeaway.** Repeated sampling is only "free accuracy" if you have a verifier that can pick
# the right one; pass@k measures *coverage*, not what a user would see.

# %% [markdown]
# ## Problem 7 — Constrained decoding with a finite-state machine
# Force output of the form `{"intent": <one of meeting|intro|follow-up>}`. Like SGLang, we
# skip the model entirely for forced characters and only "ask the model" at branch points.

# %%
CHOICES = ["meeting", "intro", "follow-up"]
fake_model_scores = {"meeting": 0.7, "intro": 0.2, "follow-up": 0.1}  # stand-in for LM log-probs

def constrained_generate(scores):
    out, model_calls = '{"intent": "', 0
    prefix, candidates = "", CHOICES[:]
    while len(candidates) > 1:
        next_chars = {c[len(prefix)] for c in candidates if len(c) > len(prefix)}
        if len(next_chars) == 1:                   # forced: no model call needed
            ch = next_chars.pop()
        else:                                      # branch: let the model choose among *legal* options only
            model_calls += 1
            ch = max(next_chars, key=lambda x: sum(scores[c] for c in candidates if c[len(prefix)] == x))
        prefix += ch; candidates = [c for c in candidates if c.startswith(prefix)]
    return out + candidates[0] + '"}', model_calls

s, calls = constrained_generate(fake_model_scores)
print(s, "| valid JSON:", json.loads(s), "| model calls at branch points:", calls)

# %% [markdown]
# ## Problem 8 — Append vs insert: prefix-cache hit rate
# A cached prefix is reusable only up to the first token that changed.

# %%
def cache_hit_tokens(old, new):
    n = 0
    for a, b in zip(old, new):
        if a != b: break
        n += 1
    return n

history = ["SYS"] * 2000 + [f"turn{i}" for i in range(3000)]
appended = history + ["DOC"] * 500
inserted = ["DOC"] * 500 + history
print("append: reuse", cache_hit_tokens(history, appended), "of", len(history), "cached tokens")
print("insert at front: reuse", cache_hit_tokens(history, inserted), "of", len(history))

# %% [markdown]
# **Takeaway.** Keep stable content (system prompt, tool definitions) first and append new
# material. Even editing the system prompt mid-session throws the whole cache away.
