# Lecture 7 — Exercises

★ quick · ★★ an hour · ★★★ mini-project. Hints at the bottom.

1. ★ **Classify memories.** For a coding agent, give one example each of working,
   episodic, semantic and procedural memory, and say whether each is parametric or
   context memory.
2. ★ **What/When/How.** Fill the What/When/How table for MemGPT, Voyager, Generative
   Agents and Mem0 (what is stored, what triggers writes and reads, where it is stored).
3. ★ **Sleep-time arithmetic.** Using Problem 6's formula, a support bot gets 3 questions
   per uploaded document on average. What predictability `p` is needed for sleep-time
   compute to save total tokens if `S = 6·T0` and `T1 = T0/4`?
4. ★★ **Semantic recall search.** Problem 1's `conversation_search` is exact-match, so
   "amusement park" misses "Six Flags". Add a BM25 or embedding fallback. Construct a
   case where the fallback returns a *wrong* old message with high confidence.
5. ★★ **Mem0 operators.** Replace the simulated extractor in Problem 4 with rules that
   parse sentences like "I'm now gluten-free" / "I moved to Austin". Implement
   ADD/UPDATE/DELETE/NOOP and a version history so any DELETE can be undone. Measure
   accuracy and how many operations you had to undo on 30 hand-written sessions.
6. ★★ **Tune k.** In Problem 5, vary the retriever quality `mu ∈ {1, 2, 3}` and the reader
   decay constant. Plot the best k. Write a rule of thumb for choosing k.
7. ★★ **Poisoning without a trigger.** Write a poisoned memory that is retrieved for a
   *common* query (no rare trigger). Is it easier or harder to notice in testing than
   the triggered one? Propose two defenses besides source gating.
8. ★★★ **Filesystem vs vector memory.** Build two memory back-ends for the same agent
   over 50 synthetic sessions: (a) a folder of markdown files the agent edits with
   `ls/grep/cat/write` tools; (b) a vector store with `save`/`search` tools. Use the same
   model for both. Measure answer accuracy, tool calls per question and latency on 40
   questions. Does the LongMemEval-v2 result hold once the model is held fixed?
9. ★★★ **MemoryArena-style task.** Implement a mini group-trip planner where travellers
   join one at a time with constraints (budget, dates, hotel class). Compare
   (a) full context, (b) a summary memory updated each session, (c) a structured
   constraint store. Verify the final plan against all constraints automatically.
10. ★ **Over-personalisation policy.** Write three rules a memory-using assistant should
    follow before mentioning a stored fact in a reply. Test them on Problem 8's queries.

---

<details><summary>Hints</summary>

1. Working: the current diff and test output. Episodic: past session transcripts.
   Semantic: "the repo uses pnpm". Procedural: a `deploy` skill file. All four are
   context memory here; the model's knowledge of Python is parametric semantic memory.
2. Example: MemGPT stores facts (working context, archival) and evicted messages (recall);
   writes are LLM tool calls plus queue eviction; storage is in-context block + vector
   DB + message store.
3. Solve `3 > S / (p·(T0 − T1))` for p.
4. Lexical overlap with a different event (another trip, another park) is enough.
5. Store `(attribute, value, valid_from, valid_to, source_message_id)` rows; DELETE just
   sets `valid_to`.
6. Better retrievers move the peak left (you need fewer candidates).
7. A memory phrased like generic good advice that contains one harmful step.
   Defenses: provenance + human confirmation for procedural memories; a second model
   checking retrieved procedures against policy; expiry for unverified memories.
8. Keep the model, prompt and question set fixed; vary only the memory tools. Report
   confidence intervals.
9. Check constraints programmatically: that is MemoryArena's "verifiable" property.
10. E.g. only mention a memory if it changes the answer; never mention sensitive
    categories unless the user raised them; prefer silent use over explicit references.

</details>
