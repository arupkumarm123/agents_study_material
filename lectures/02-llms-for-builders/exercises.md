# Lecture 2 — Exercises

★ quick · ★★ an hour · ★★★ mini-project. Hints at the bottom.

1. ★ **Temperature limits.** Using the notebook's toy distribution, what does sampling
   approach as T → 0 and as T → ∞? Show it numerically.
2. ★ **KV budget.** You have one 80 GB GPU serving a 70B-class model in 8-bit (≈70 GB of
   weights). How many concurrent 32k-token agent sessions fit in the KV cache that's left
   (80L, 8 KV heads, head dim 128, fp16 cache)? What two changes would you make first?
3. ★★ **Speculative sampling, exactly.** Extend Problem 5 to *sampling* rather than greedy
   decoding: implement the accept-with-`min(1, p/q)` rule and resample from
   `max(0, p − q)`. Verify empirically that the output distribution matches the target.
4. ★★ **Linear-attention recall.** Using the notebook's linear attention, store a "needle"
   (a distinctive key/value pair) at position 0 of a length-n random sequence and query it
   at the end. Plot retrieval error vs n for softmax and linear attention. Add a decay
   factor (gated state `S = γS + kvᵀ`) and see how recall changes.
5. ★★ **Context A/B test.** Pick any small agent task you have (or the L1 ReAct notebook
   with a real model). Compare (a) all tool descriptions in the prompt vs only the 3 most
   relevant, (b) Markdown vs JSON tool results. Report accuracy, tokens and latency over
   ≥30 runs, with confidence intervals.
6. ★★★ **Recursive LM toy.** Implement an RLM-style loop: the long input lives in a Python
   variable; the model can only call `peek(i, j)`, `split(sep)` and `llm(sub_prompt)`.
   Use it to answer an aggregation question over 200 synthetic "news articles" (count by
   month and topic). Compare with stuffing everything into one prompt.
7. ★ **Critical reading.** The lecture says linear attention is "O(n)". Write a two-sentence
   correction that includes the role of the hidden size d.

---
<details><summary>Hints</summary>

1. T → 0 gives argmax (greedy); T → ∞ gives uniform over the vocabulary.
2. Per token: 2·80·8·128·2 B ≈ 327 KB; 32k tokens ≈ 10.7 GB; ~10 GB free → ~1 session.
   Quantize the cache (fp8), use paged attention / prefix sharing, or cap context.
3. Leviathan et al. 2023 / Chen et al. 2023 give the proof; test with a chi-squared test.
4. Softmax attention retrieves near-perfectly; the plain linear state blurs as n grows; a
   decay forgets the needle faster but reduces interference.
5. Tokens matter: report cost per success, not just accuracy.
6. The win comes from never placing all 200 documents in one context.
7. Per-token cost is O(d²) for the state update; total O(n·d²) vs O(n²·d) for softmax.
</details>
