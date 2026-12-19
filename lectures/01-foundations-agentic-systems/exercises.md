# Lecture 1 — Exercises

Difficulty: ★ quick · ★★ an hour · ★★★ mini-project. Hints are at the bottom.

1. ★ **Classify systems.** For each, say *workflow* or *agent* and justify: (a) a RAG
   chatbot that always retrieves then answers; (b) Agentless (localise → repair → validate,
   fixed order); (c) Claude Code; (d) a support bot that routes to one of four fixed
   handlers using an LLM classifier.
2. ★ **Compounding.** You need ≥80% end-to-end success on a 25-step task. What per-step
   success is required? If you can only reach 97%, how good must a 2-retry verifier be?
   Use `step_success` from the notebook.
3. ★★ **Break the ReAct loop.** In the notebook's `react()`, add: (a) a check that the
   same action isn't repeated 3 times in a row (loop detection), (b) truncation of long
   observations to N characters with a note that they were truncated, (c) a cost counter
   (tokens ≈ characters/4). Write a scripted LLM that triggers each guard.
4. ★★ **Self-consistency regime.** Using `vote_accuracy`, find the smallest `p` at which
   k=15 voting beats k=1 when m=1, m=3 and m=10. Explain the pattern in one paragraph.
5. ★★ **Memory weights.** Make `retrieve()` learn its three weights: label 10 (query,
   correct-memory) pairs by hand and grid-search weights that maximise top-1 accuracy.
   What does this say about the defaults in Generative Agents?
6. ★★★ **Real model, real tools.** Swap the scripted LLM for a real one and replace the
   tiny wiki with the Wikipedia REST search API. Measure success on 20 HotpotQA dev
   questions with ReAct vs. CoT-only, and report accuracy **and** cost (Kapoor et al.).
7. ★ **Critical reading.** Kapoor et al. argue for cost-accuracy Pareto fronts. Name one
   situation where reporting only accuracy is fine, and one where it is misleading.

---
<details><summary>Hints</summary>

1. Ask "who picks the next step?". (d) is a workflow with an LLM component.
2. `p = 0.8**(1/25) ≈ 0.9911`. Then search `c` in `step_success(0.97, c, 2)**25 >= 0.8`.
3. Keep the last three `(tool, arg)` pairs in a deque.
4. With m=1 the break-even is p=0.5; with more spread, voting helps below 0.5 because the
   wrong votes split.
5. If tuned weights differ a lot by query type, a single global weighting is a weak design.
6. Log every transcript; failures are more instructive than the averages.
7. Fine: offline research comparing models with identical cost. Misleading: picking a
   production agent where one system is 50× more expensive.
</details>
