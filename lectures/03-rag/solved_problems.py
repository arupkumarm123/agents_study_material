# %% [markdown]
# # Lecture 3 — Solved problems: RAG from scratch
#
# Offline, NumPy only. The "dense embedding" is a **toy**: words map to concept vectors
# through a small synonym table (plus hashed vectors for other words). It's enough to show
# *why* dense retrieval catches paraphrases and misses rare literals; swap in a real
# embedding model (e.g. `sentence-transformers`) to reproduce with real numbers.
#
# 1. Chunking strategies change what can be retrieved
# 2. BM25 from scratch (and the negative-IDF trap)
# 3. Dense retrieval: where it wins and loses vs BM25
# 4. Hybrid search with Reciprocal Rank Fusion + retrieval metrics
# 5. Contextual retrieval: prepend context to chunks
# 6. ColBERT-style late interaction (MaxSim) vs single-vector
# 7. A CRAG-style agentic retrieval loop with a stopping rule

# %%
import re, math, hashlib
import numpy as np
from collections import Counter, defaultdict

def tokenize(text): return re.findall(r"[a-z0-9]+", text.lower())

# %% [markdown]
# ## Problem 1 — Chunking
# The lecture's example: *"Grading. The project milestone is due Week 6, Thursday 11:59pm.
# Late days may not be applied to the milestone. The final report is due Week 10."*
# Query: "Can I use late days on the milestone?" Which chunker gives one chunk that contains
# both the deadline and the late-day rule?

# %%
SYLLABUS = """# Logistics
Lectures are Mon/Wed 1:30-2:50pm in Skilling Auditorium. Office hours are hybrid.
# Grading
The project milestone is due Week 6, Thursday 11:59pm. Late days may not be applied to the milestone. The final report is due Week 10.
# Late policy
Each student has 3 free late days. Peer review and final project papers cannot be turned in late."""

def fixed_chunks(text, size, overlap=0):
    words = text.split(); step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]

def heading_chunks(text):
    return [c.strip() for c in re.split(r"(?=^# )", text, flags=re.M) if c.strip()]

def answers(chunk): return "Week 6" in chunk and "may not be applied" in chunk

for name, chunks in [("fixed 12 words", fixed_chunks(SYLLABUS, 12)),
                     ("fixed 12, overlap 4", fixed_chunks(SYLLABUS, 12, 4)),
                     ("by heading", heading_chunks(SYLLABUS))]:
    print(f"{name:20s} -> {len(chunks)} chunks; a single chunk holds both facts: {any(answers(c) for c in chunks)}")

# %% [markdown]
# **Takeaway.** Structure-aware chunking keeps related facts together. Overlap only helps when
# the two facts are within `overlap` words of a boundary. Notice the *Late policy* section is
# also relevant but separate; that's what retrieving top-k > 1 is for.

# %% [markdown]
# ## A small corpus for the remaining problems

# %%
DOCS = {
    "d1": "Error E1042 means the GPU ran out of memory during the forward pass. Reduce batch size.",
    "d2": "Error E2001 means the tokenizer file is missing. Reinstall the package.",
    "d3": "The price of the Pro plan is 20 dollars per month, billed annually.",
    "d4": "Office hours are least crowded on Thursday at 9am with about 3 students waiting.",
    "d5": "To lower memory use, enable gradient checkpointing and mixed precision.",
    "d6": "Refunds are available within 14 days of purchase for annual plans.",
    "d7": "The queue on Tuesday at 4pm averages 14 students waiting.",
    "d8": "Our company revenue grew by 3 percent over the previous quarter.",
    "d9": "In Q2 2023 BetaCo revenue fell by 2 percent.",
}
QUERIES = {  # query -> set of relevant docs (our hand labels)
    "what does E1042 mean": {"d1"},
    "how much does the subscription cost": {"d3"},
    "which office hour is least busy": {"d4"},
    "my model is out of memory, how do I fix it": {"d1", "d5"},
    "can I get my money back": {"d6"},
}

# %% [markdown]
# ## Problem 2 — BM25 from scratch
# `score(D,Q) = Σ IDF(q) · f(q,D)(k₁+1) / (f(q,D) + k₁(1 − b + b·|D|/avgdl))`.
# We implement both the slide's IDF `ln((N−n+0.5)/(n+0.5))` and Lucene's non-negative
# `ln(1 + (N−n+0.5)/(n+0.5))`.

# %%
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75, lucene_idf=True):
        self.ids = list(docs); self.toks = [tokenize(docs[i]) for i in self.ids]
        self.N = len(self.toks); self.avgdl = sum(map(len, self.toks)) / self.N
        self.df = Counter(t for d in self.toks for t in set(d)); self.k1, self.b, self.lucene = k1, b, lucene_idf
    def idf(self, t):
        n = self.df.get(t, 0); x = (self.N - n + 0.5) / (n + 0.5)
        return math.log(1 + x) if self.lucene else math.log(x)
    def score(self, q, i):
        d = self.toks[i]; tf = Counter(d); s = 0.0
        for t in tokenize(q):
            f = tf.get(t, 0)
            if f: s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
        return s
    def search(self, q, k=3):
        return sorted(((self.score(q, i), self.ids[i]) for i in range(self.N)), reverse=True)[:k]

bm25 = BM25(DOCS)
print("IDF('the') classic vs lucene:", round(BM25(DOCS, lucene_idf=False).idf("the"), 3), round(bm25.idf("the"), 3))
print("IDF('e1042'):", round(bm25.idf("e1042"), 3))
for q in QUERIES: print(f"{q!r:48s} -> {bm25.search(q)}")

# %% [markdown]
# **Takeaway.** BM25 nails the literal `E1042` but can't connect "subscription cost" to "Pro
# plan price" (it ranks d2 first on filler words like "the") or "money back" to "refunds" (score 0). With the classic IDF, a term in more than half
# the documents gets a *negative* weight and actively pushes documents down.

# %% [markdown]
# ## Problem 3 — A toy dense retriever

# %%
SYNONYMS = [  # each group shares a concept vector (stand-in for what a trained encoder learns)
    {"price", "cost", "costs", "much", "dollars", "billed"}, {"plan", "subscription", "pro"},
    {"refunds", "refund", "money", "back"}, {"crowded", "busy", "queue", "waiting"},
    {"memory", "oom"}, {"fix", "reduce", "lower", "enable"}, {"error", "means", "mean"},
]
DIM = 64
def _vec(seed):
    r = np.random.default_rng(int(hashlib.md5(seed.encode()).hexdigest()[:8], 16)); v = r.normal(size=DIM); return v / np.linalg.norm(v)
CONCEPT = {w: _vec(f"group{gi}") for gi, g in enumerate(SYNONYMS) for w in g}
STOP = set("the a an is are of to on in at with for by my how do does i can what which it get our".split())

def token_vecs(text):
    return [CONCEPT.get(t, _vec(t)) * (0.3 if t not in CONCEPT else 1.0) for t in tokenize(text) if t not in STOP]

def embed(text):
    v = np.mean(token_vecs(text), axis=0); return v / np.linalg.norm(v)

DOC_VECS = {i: embed(t) for i, t in DOCS.items()}
def dense_search(q, k=3):
    qv = embed(q); return sorted(((float(qv @ v), i) for i, v in DOC_VECS.items()), reverse=True)[:k]

for q in QUERIES: print(f"{q!r:48s} -> {[(round(s,2), i) for s, i in dense_search(q)]}")

# %% [markdown]
# **Takeaway.** Dense retrieval finds the paraphrases (cost→price, money back→refunds) but
# treats `E1042` as just another unknown token: it can't tell E1042 from E2001 reliably.
# That asymmetry is the whole argument for hybrid search.

# %% [markdown]
# ## Problem 4 — Hybrid search with RRF, and the metrics

# %%
def rrf(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1): scores[doc] += 1 / (k + rank)
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])]

def full_rank_bm25(q): return [i for _, i in bm25.search(q, k=len(DOCS))]
def full_rank_dense(q): return [i for _, i in dense_search(q, k=len(DOCS))]
def hybrid(q): return rrf([full_rank_bm25(q), full_rank_dense(q)])

def hit_at_k(r, rel, k): return float(any(d in rel for d in r[:k]))
def mrr_at_k(r, rel, k): return next((1 / (i + 1) for i, d in enumerate(r[:k]) if d in rel), 0.0)
def recall_at_k(r, rel, k): return len(set(r[:k]) & rel) / len(rel)
def ndcg_at_k(r, rel, k):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(r[:k]) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return dcg / idcg

for name, fn in [("BM25", full_rank_bm25), ("dense", full_rank_dense), ("hybrid RRF", hybrid)]:
    m = np.mean([[f(fn(q), rel, 2) for f in (hit_at_k, mrr_at_k, recall_at_k, ndcg_at_k)] for q, rel in QUERIES.items()], axis=0)
    print(f"{name:10s} Hit@2={m[0]:.2f}  MRR@2={m[1]:.2f}  Recall@2={m[2]:.2f}  nDCG@2={m[3]:.2f}")

# %% [markdown]
# **Takeaway.** RRF combines *ranks*, so it needs no score calibration between BM25 (unbounded)
# and cosine (−1..1). On a 5-query toy set these numbers are illustrative only; with real
# systems you'd want hundreds of labeled queries and confidence intervals.

# %% [markdown]
# ## Problem 5 — Contextual retrieval
# Chunk `d8` ("Our company revenue grew by 3 percent...") lost its context: *which* company,
# *which* quarter? Prepend context (in practice an LLM writes it from the whole document; here
# we write it by hand) and re-index.

# %%
q = "ACME Q2 2023 revenue growth"
CTX = dict(DOCS); CTX["d8"] = "From ACME Corp's Q2 2023 SEC filing. " + DOCS["d8"]
print("plain BM25:      ", BM25(DOCS).search(q, 2))
print("contextual BM25: ", BM25(CTX).search(q, 2))

# %% [markdown]
# **Takeaway.** The fix is at **index time**, once per chunk. The query side is unchanged.

# %% [markdown]
# ## Problem 6 — Late interaction (MaxSim) vs one vector per passage
# Single-vector embeddings average away a key token in a long passage; MaxSim lets each query
# token find its best match.

# %%
def maxsim(q, d):
    Q, D = np.array(token_vecs(q)), np.array(token_vecs(d))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True); D /= np.linalg.norm(D, axis=1, keepdims=True)
    return float((Q @ D.T).max(axis=1).sum())

long_doc = ("Welcome to the course handbook covering lectures projects grading exams readings "
            "teams deadlines office locations and many other topics. Refunds of lab fees are possible.")
short_doc = "Refunds are possible for lab fees."
unrelated = "Lectures are held in the auditorium."
query = "can I get a refund"
for name, d in [("long doc (relevant)", long_doc), ("short doc (relevant)", short_doc), ("unrelated", unrelated)]:
    print(f"{name:22s} single-vector cos={float(embed(query) @ embed(d)):.2f}   MaxSim={maxsim(query, d):.2f}")

# %% [markdown]
# **Takeaway.** Both relevant docs contain the same evidence sentence, but single-vector
# cosine penalises the long one because its vector is an average over many topics. MaxSim
# scores them equally: each query token finds its best match regardless of what else the
# document says. Cost: you store a vector *per token*.

# %% [markdown]
# ## Problem 7 — CRAG-style agentic retrieval
# Decision 1: retrieve? Decision 2: what query? Decision 3: is it good enough? An evaluator
# grades retrieved docs; if confidence is low, rewrite the query and retry, with a hard stop.

# %%
REWRITES = {"busy": "crowded waiting", "least": "least crowded"}

def evaluator(q, doc_text):
    """Stand-in for a small relevance model: fraction of non-stopword query terms covered."""
    qt = [t for t in tokenize(q) if t not in STOP]; dt = set(tokenize(doc_text))
    return sum(t in dt for t in qt) / max(1, len(qt))

def agentic_retrieve(question, max_rounds=3, accept=0.6):
    query, log = question, []
    for rnd in range(1, max_rounds + 1):
        top = bm25.search(query, k=1)[0][1]
        conf = evaluator(query, DOCS[top]); log.append((rnd, query, top, round(conf, 2)))
        if conf >= accept: return top, log                       # good enough: stop
        query = " ".join(REWRITES.get(t, t) for t in tokenize(query))  # rewrite and retry
    return None, log                                             # stop rule: give up, say so

doc, log = agentic_retrieve("which office hour is least busy")
for row in log: print(row)
print("answer doc:", doc, "->", DOCS.get(doc))

# %% [markdown]
# **Takeaway.** The loop needs (a) an evaluator you trust, (b) a rewrite policy, and (c) a stop
# rule that can return "not found" instead of hallucinating. Self-RAG trains (a)+(1) into the
# generator; CRAG bolts on (a); Search-R1 learns (1)+(2) with RL.
