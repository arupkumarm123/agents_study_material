# Episode 3 — Retrieval-augmented generation
Source: lectures/03-rag/README.md (CS329Z Lecture 3, Diyi Yang). Hosts: Maya (explainer), Sam (skeptic).

MAYA: Welcome to Agents, Unpacked. I'm Maya.
SAM: And I'm Sam. Today, retrieval-augmented generation, better known as RAG. Lecture three, taught by Diyi Yang.
MAYA: Here's the core idea. Language models answer from memory, and that memory can be stale, blind to your private data, or just made up. RAG fixes this by looking things up first. Find the few most relevant passages in your own documents, put them in the prompt, and let the model answer from that evidence.
SAM: And the two big wins?
MAYA: When facts change, you update the index, not the weights. And answers can cite their sources, so a human can check them.
SAM: Diyi had a nice example about this.
MAYA: Yes, "which office hour is least crowded?" A model without retrieval gives a fluent guess. A model grounded in the actual queue log gives a real answer. Retrieval makes the system dynamic and interpretable.
SAM: So where does the engineering actually live?
MAYA: Three places. What you index, meaning how you chunk and enrich documents. How you search: keywords, dense vectors, late interaction, reranking. And when the agent decides to search, which is agentic RAG.
SAM: Let's start with history, because the word RAG means something different now than it did in the paper.
MAYA: The classic setup is retriever plus reader. DrQA used a keyword retriever over Wikipedia and a neural reader. The retriever narrows millions of documents down to a handful, and the reader does the fine-grained work. Then Lewis and colleagues' RAG paper in 2020 combined a dense retriever, DPR, over twenty-one million Wikipedia passages, with a BART generator, and trained them together by marginalising over the retrieved passages.
SAM: And my critique of that paper is exactly about naming. Modern "RAG" usually means prompting a frozen model with retrieved text. That is not what this paper did. It jointly trained a query encoder and a generator. The ideas that survived are retrieve-then-generate and hot-swapping the index. The training recipe is rarely used today.
MAYA: Now indexing. Chunking first. A common default is fixed-size chunks of one hundred to five hundred tokens with ten to twenty percent overlap. There's also semantic chunking and LLM-driven chunking.
SAM: And the cool one is contextual retrieval.
MAYA: From Anthropic. For each chunk, an LLM writes fifty to one hundred tokens of context saying where this chunk sits in the document, and you index the enriched chunk with both embeddings and BM25. There's also late chunking: embed the whole document first, then pool token vectors per chunk, so each chunk knows its surroundings. And for big thematic questions there's RAPTOR, which builds a tree of summaries, and GraphRAG, which builds a knowledge graph with community summaries.
SAM: The spoken lecture added a reality check here.
MAYA: Right. Production systems mostly use the simple methods, fixed chunks plus keyword plus dense search, because they're fast and they cover most questions. RAPTOR and GraphRAG are for thematic, multi-document questions.
SAM: And I want to fix one misconception from the slides. The cost of contextual retrieval was described as per search. It's not. The LLM call happens once per chunk, at indexing time. With prompt caching of the whole document, it's cheap. The real cost is re-indexing when documents change.
MAYA: Good. Then search algorithms. BM25 is the classic keyword scorer: inverse document frequency times a saturating term frequency, with two knobs, k one and b. It's great for exact terms, IDs, error codes.
SAM: Nitpick. The slide says the IDF weight goes negative for words in more than half the documents. True for the textbook formula, but Lucene and Elasticsearch use a variant that never goes negative, exactly because negative weights produce odd rankings.
MAYA: Then dense retrieval, DPR, from Karpukhin and colleagues. Two BERT encoders, one for questions, one for passages, scored by dot product. Trained contrastively, with other passages in the batch as negatives plus a hard negative from BM25. It beat BM25 by nine to nineteen points on top-twenty accuracy on most QA sets, and even about a thousand training pairs were enough to beat BM25.
SAM: Except on SQuAD, where questions and passages share lots of words, so BM25 wins. And bigger picture: dense retrievers are domain-sensitive. Trained on Wikipedia QA, they often lose to BM25 zero-shot on other domains, which the BEIR benchmark showed later. That's the real reason hybrid search is the default.
MAYA: Hybrid search means running both and merging with reciprocal rank fusion. Each document gets one over sixty plus its rank, summed across retrievers. You merge ranks, not incomparable scores.
SAM: Then rerankers.
MAYA: A cross-encoder reads the query and document together. It's the most accurate, but you can't precompute anything, so you only use it to rerank the top few dozen. And between the two extremes is ColBERT, from Khattab and Zaharia. It keeps one vector per token, precomputes documents, and scores by summing, for each query token, its best match in the document. Near cross-encoder accuracy at about a hundredth of the latency.
SAM: The catch with ColBERT is storage. One vector per token makes the index many times larger. Later versions added compression to fix that. Worth it when precision matters more than disk.
SAM: Quick detour before agents. How do you actually search millions of vectors fast?
MAYA: Exact search compares the query with every vector, which is linear in the corpus size. So we use approximate nearest neighbour search. IVF clusters the vectors and only searches the nearest clusters. Product quantisation compresses vectors into short codes. And HNSW builds a layered graph you can walk greedily from coarse to fine. All of them trade a little recall for big speed-ups.
SAM: And that recall loss is invisible unless you measure it. If you tune HNSW for speed, run the exact search on a sample and check how many true neighbours you're losing. That's a cheap test almost nobody runs.
MAYA: Also, the spoken lecture made a point about choosing the model that writes the chunk context: it doesn't need to be frontier-grade. Pick a small capable model and decide with a Pareto analysis of retrieval quality versus cost.
SAM: Which is the theme of this whole course. Cost is a metric, not an afterthought.
MAYA: Then agentic RAG. Three decisions: should I retrieve at all, what should I query, and is what I got good enough? Self-RAG trains reflection tokens into the generator. CRAG uses a lightweight evaluator to judge retrieval as correct, incorrect, which triggers web search, or ambiguous. And Search-R1 learns when and what to search using reinforcement learning, rewarding only whether the final answer is correct.
SAM: Missing detail worth knowing: in Search-R1, the retrieved tokens are masked out of the loss. Otherwise you'd be training the policy to "generate" text it didn't actually write. If you try to reproduce it, that matters.
MAYA: Now the challenges, which the lecture splits into three groups. Retrieval side: a recall ceiling, a stale index, and permission leaks, where a user sees documents they shouldn't. Reader side: lost in the middle, distraction by irrelevant passages, and conflicting evidence. And loop side: compounding errors, no stopping rule, and prompt injection hidden inside documents.
SAM: Diyi said aloud that compounding error is RAG's core weakness. A bad first retrieval dooms the answer.
MAYA: And on lost in the middle?
SAM: Listed without the caveat that newer long-context models show much weaker positional bias. Test it on your model, don't assume it. My other big critique is evaluation. The lecture teaches five retrieval metrics, Hit at k, nDCG, MRR, recall, and so on, but very little on whether better retrieval metrics actually improve answers. With rerankers and long contexts, recall in the top fifty often matters more than where the first hit lands.
MAYA: And the research frontiers. Learned sparse, dense and late-interaction retrievers, including for code, tables and images. Smarter indexing. Agentic retrieval, learning when and what to search, which is what deep research agents do. Robustness to poisoned corpora and injection. Evaluating citations and attribution. And access control, retrieval that respects per-user permissions.
SAM: That last one is underrated. In an enterprise, a permission leak through RAG is a much bigger incident than a slightly worse answer.
MAYA: One more spoken point: do frontier models still need RAG? Diyi's answer was yes, for private data, like a finance firm's internal database. Web search is now built in for public facts.
SAM: Agreed. Long context doesn't replace retrieval either. Context rot from last episode says stuffing everything in is expensive and unreliable.
MAYA: The lecture opened with project advice too, which applies to anyone building a RAG system. "A demo that works once will not score highly." Define the task, data and success criteria early, report baselines, and do failure analysis.
SAM: For RAG specifically, I'd make failure analysis concrete. For every wrong answer, label it: was the evidence never retrieved, retrieved but ranked low, or retrieved and ignored by the reader? Those three buckets point to completely different fixes.
MAYA: Quiz to take away. In DPR, which side is expensive: encoding passages offline, or encoding queries online?
SAM: Offline. You encode millions of passages, but only once. Queries are one at a time.
MAYA: Next episode: tool use, from Toolformer to MCP. Thanks for listening.
