# Lecture 3 — Building Blocks: Retrieval-Augmented Generation (RAG)

| | |
|---|---|
| Date | Wed Sep 30, 2026 |
| Lecturer | Diyi Yang (plus course-project overview) |
| Slides | [lecture03.pdf](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf) (63 slides) |
| Video | [youtu.be/psLc-46GqY0](https://youtu.be/psLc-46GqY0) |
| Readings | Lewis et al. *RAG* (NeurIPS 2020) · Karpukhin et al. *DPR* (EMNLP 2020) · Khattab & Zaharia *ColBERT* (SIGIR 2020) |

> **Source note.** Slides + full YouTube captions + readings. `[mm]` = minute in the
> video. *(my analysis)* marks my commentary.

---

## 1. Simple introduction

LLMs answer from memory, which can be stale, private-data-blind, or just made up.
**RAG** fixes this by *looking things up first*: find the few most relevant passages in
your own documents, put them in the prompt, and let the model answer from that evidence.
Two big wins: when facts change you **update the index, not the weights**, and answers
can **cite** their sources so a human can check them. `[08m]`

The engineering is in three places: **what you index** (how you chunk and enrich
documents), **how you search** (keyword, dense vectors, late interaction, reranking), and
**when the agent decides to search** (agentic RAG).

## 2. What the lecture covers

1. **Project guidance** `[00m]`: 1–3 person teams; "a demo that works once will not score
   highly"; define tasks, data and success early; report baselines and failure analysis.
2. **Why retrieval** `[06m]`: the "least crowded office hour" example (fluent guess vs.
   answer grounded in a queue log). Dynamic and interpretable.
3. **Retriever–reader** `[08m]`: DrQA (TF-IDF retriever + neural reader); the retriever
   narrows millions of docs to K, the reader does fine-grained work.
4. **RAG (Lewis et al.)** `[10m]`: `p(y|x) ≈ Σ_z∈topK p(z|x)·p(y|x,z)`; RAG-Sequence vs
   RAG-Token; retriever = DPR (MIPS over a frozen document index), generator = BART;
   query encoder and generator trained jointly by marginal likelihood. Naive → advanced
   (pre-/post-retrieval steps) → modular RAG. `[18m]`
5. **Indexing** `[22m]`: embedding types (static, contextual, passage, multimodal, graph);
   chunking (fixed-size 100–500 tokens with 10–20% overlap, semantic, context-enriched,
   LLM-driven); **contextual retrieval** (Anthropic: prepend 50–100 tokens of LLM-written
   context to each chunk, index both with embeddings and BM25); **late chunking** (embed the
   whole doc, then mean-pool token vectors per chunk; biggest gains for small chunks);
   **RAPTOR** trees; **GraphRAG** communities; vector search (exact O(N·d), IVF, PQ,
   **HNSW**).
6. **Retrieval** `[48m]`: **BM25** (IDF × saturating TF; k₁ and b); **DPR** (bi-encoder,
   contrastive loss with in-batch + BM25 hard negatives; ~1,000 labeled pairs already beat
   BM25); metrics (Hit@k, Failed@k, nDCG@k, MRR@k, Recall@k); **hybrid + reciprocal rank
   fusion** (k=60); **cross-encoders** for reranking; **ColBERT** late interaction (MaxSim);
   a latency/strengths/failure table.
7. **Agentic RAG** `[68m]`: three decisions (retrieve or not, what to query, is it good
   enough); **Self-RAG** (reflection tokens trained into the generator), **CRAG**
   (lightweight evaluator gates retrieval: correct / incorrect → web search / ambiguous →
   both), **Search-R1** (learn when and what to search with outcome-reward RL).
8. **Failure modes** `[74m]`: retrieval-side (recall ceiling, stale index, permission
   leaks), reader-side (lost in the middle, distraction, conflicting evidence), loop-side
   (compounding error, no stopping rule, prompt injection via documents).

### Things only said aloud

- **Frontier models still need RAG** for private data (e.g. a finance firm's internal DB);
  web search is built in for public facts. `[20m]`
- **Production systems mostly use the simple methods** (fixed chunks, BM25 + dense)
  because they're fast and cover most questions; RAPTOR/GraphRAG are for thematic,
  multi-document questions. `[40m]`
- **The contextualising LLM needn't be frontier-grade**: pick a small, capable model and
  decide with a Pareto analysis of retrieval quality vs cost. `[42m]`
- **Compounding error is RAG's core weakness**: a bad first retrieval dooms the answer;
  agentic critique steps are the mitigation. `[44m]`
- **Quiz posed in class:** in DPR, which side is expensive, offline passage encoding or
  online query encoding? (Offline: it's done once for millions of passages.) `[54m]`
- **Search-R1** isn't hand-designed: the policy decides when to search; only the outcome
  (final answer correct?) is rewarded. `[72m]`

## 3. Key concepts

| Concept | One-liner |
|---|---|
| Bi-encoder | Encode query and doc separately → precompute docs → fast, coarser |
| Cross-encoder | Encode query+doc together → most accurate → can't precompute → rerank only |
| Late interaction (ColBERT) | One vector per token, precompute docs, score with Σ max sim |
| BM25 | `Σ IDF(q)·tf(k₁+1)/(tf + k₁(1−b+b·|D|/avgdl))`; great for exact terms, IDs |
| Hybrid + RRF | `score(d) = Σ_r 1/(k + rank_r(d))`; merges ranks, not incomparable scores |
| Contextual retrieval | Prepend chunk-specific context before indexing |
| Hit@k / MRR / nDCG | "found at all?" / "how high is the first hit?" / "graded relevance by rank" |
| ANN (HNSW, IVF, PQ) | Trade a little recall for big speed-ups |

## 4. Research areas and open problems

- Learned sparse/dense/late-interaction retrievers; retrieval for code, tables, multimodal.
- Index design: chunking, contextualisation, hierarchical (RAPTOR) and graph (GraphRAG).
- Agentic retrieval: learning *when* and *what* to search (Self-RAG, CRAG, Search-R1, deep
  research agents).
- Robustness: conflicting evidence, poisoned corpora, prompt injection through documents.
- Evaluation: retrieval metrics vs end-to-end answer quality; attribution/citation accuracy.
- Access control: retrieval that respects per-user permissions.

## 5. Paper analysis

### Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP* (NeurIPS 2020)
- **Idea.** Combine parametric memory (BART) with non-parametric memory (dense index of
  21M Wikipedia passages via DPR), trained end-to-end by marginalising over retrieved
  passages; document encoder frozen, query encoder and generator fine-tuned.
- **Results.** SOTA at the time on open-domain QA (Natural Questions, TriviaQA, WebQuestions,
  CuratedTrec); generations judged more factual and specific than BART alone; the index can
  be **hot-swapped** to update knowledge without retraining.
- **Critique *(my analysis)*.** Modern "RAG" usually means *prompting a frozen LLM with
  retrieved text*, which is not this paper's jointly trained model. The paper's lasting
  ideas are the retrieve-then-generate decomposition and index hot-swapping; its training
  recipe is rarely used today.

### Karpukhin et al., *Dense Passage Retrieval* (EMNLP 2020)
- **Idea.** Two BERT encoders; score = dot product; train with a contrastive loss over one
  positive, in-batch negatives and one BM25 hard negative.
- **Results.** Top-20 retrieval accuracy beats BM25 by 9–19 points absolute on most QA sets
  (SQuAD is the exception, where question/passage lexical overlap favours BM25); strong
  results with only ~1k training pairs.
- **Critique *(my analysis)*.** Dense retrievers are domain-sensitive: trained on Wikipedia
  QA, they often lose to BM25 zero-shot on other domains (the BEIR benchmark later showed
  this). That's the real reason hybrid search is the default.

### Khattab & Zaharia, *ColBERT* (SIGIR 2020)
- **Idea.** Late interaction: keep contextualised embeddings for every token, precompute
  document tokens offline, score with `Σ_i max_j q_i·d_j`.
- **Results.** Accuracy close to BERT cross-encoder reranking on MS MARCO at ~two orders of
  magnitude lower latency; supports end-to-end retrieval via vector-similarity indexes.
- **Critique *(my analysis)*.** Storage is the catch: one vector per token makes the index
  many times larger than single-vector indexes (ColBERTv2's residual compression and
  PLAID were later fixes). Worth it when precision matters more than storage.

### Also cited
DrQA (Chen et al., 2017) · REALM · Anthropic *Contextual Retrieval* (2024) · Late chunking
(Günther et al., 2024) · RAPTOR (Sarthi et al.) · GraphRAG (Edge et al., 2024) · HNSW
(Malkov & Yashunin) · Poly-encoders (Humeau et al., 2020) · Self-RAG (Asai et al., 2024)
· CRAG (Yan et al., 2024) · Search-R1 (Jin et al., 2025).

## 6. Critical review *(my analysis)*

- **"IDF turns negative above 50% document frequency."** True for the classic
  Robertson–Spärck Jones IDF on the slide, but most production engines (Lucene,
  Elasticsearch) use `ln(1 + (N − n + 0.5)/(n + 0.5))`, which never goes negative,
  precisely because negative weights for common words cause odd rankings.
- **Contextual retrieval cost is stated as "per search per segment".** The LLM call
  happens **once per chunk at indexing time**, not per search; with prompt caching of the
  whole document it's cheap. The real cost is re-indexing when documents change.
- **Search-R1 training detail is skipped.** Retrieved tokens are **masked out of the loss**
  in Search-R1; without masking, the policy is trained to "generate" text it didn't
  produce. Important if you try to reproduce it.
- **Metrics without end-to-end evaluation.** The lecture teaches five retrieval metrics but
  little on whether better Recall@k improves *answers*. In practice, rerankers and long
  context make "is the evidence anywhere in top-50" (recall) matter more than MRR.
- **Lost in the middle** is listed as a failure mode without the caveat that newer
  long-context models show much weaker positional bias; test it on your model rather than
  assuming it.
- **Caption errors to ignore:** the captions write "BERT" for the BART generator and "graph
  rank" for GraphRAG.

## 7. Self-check questions

1. Why is the document encoder frozen in RAG training but the query encoder isn't?
2. Compute BM25 by hand for a 2-term query over 3 tiny docs (notebook problem 2 checks you).
3. When does BM25 beat DPR, and when the reverse? Give one query of each kind.
4. Why can't a cross-encoder be used for first-stage retrieval over 10M passages?
5. What does RRF fix that a weighted sum of BM25 and cosine scores doesn't?
6. Name the three decisions of agentic RAG and the system that learns each (Self-RAG, CRAG,
   Search-R1).

See [`solved_problems.ipynb`](solved_problems.ipynb) and [`exercises.md`](exercises.md).
