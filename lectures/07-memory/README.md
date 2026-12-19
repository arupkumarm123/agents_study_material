# Lecture 7 — Agent Memory Architectures

| | |
|---|---|
| Date | Wed Oct 14, 2026 |
| Lecturer | Michael Ryan |
| Slides | [lecture07.pdf](https://web.stanford.edu/class/cs329z/slides/lecture07.pdf) |
| Video | [youtu.be/qh5tP6PBZ6U](https://youtu.be/qh5tP6PBZ6U) |
| Readings | Sumers et al. *CoALA* (TMLR 2024) · Packer et al. *MemGPT* (2023) · Park et al. *Generative Agents* (UIST 2023) |

> **Source note.** Slides + full YouTube captions + arXiv abstracts of the cited papers.
> `[mm]` = minute in the video. *(my analysis)* marks my commentary. Michael says the
> four "patterns" are his own synthesis from reading papers, not a standard taxonomy
> `[30m]`. The evaluation section was rushed at the end of the lecture, and
> LongMemEval-v2 was skipped aloud `[70m]`.

---

## 1. Simple introduction

Without memory an agent starts every session from zero. It forgets **procedures**
(how you launch your experiments), **knowledge** (your rules and preferences) and
**progress** (what it was doing an hour ago). With memory you get personalisation,
learning from experience, and statefulness ("pick up the proposal where we left off").

The lecture organises the topic in four steps:

1. **Types** of memory, borrowed from cognitive science via CoALA: *working* (the
   context window), *episodic* (raw past trajectories), *semantic* (facts) and
   *procedural* (skills, how-to). Each can live in the **weights** (parametric) or be
   **retrieved into context**.
2. **Storage**: filesystem, database (vector / SQLite / BM25), or knowledge graph.
3. **Four architecture patterns**: learn procedures from experience; tiered memory
   hierarchy; reflective consolidation; memory maintenance.
4. **Evaluation** and **open problems**: what to forget, poisoning and privacy, and
   over-personalisation.

## 2. What the lecture covers

**Motivation** `[00m–06m]`. Two failures: an Andon Labs agent ("Luna") wrote an employee
handbook with a lateness policy, then repeatedly ignored it when employees were late;
and the inbox agent that lost the "suggest, don't act" instruction in compaction and
deleted emails (also used in Lecture 1). Examples of benefits: PersonaMem's evolving
preferences (Italian food → gluten allergy), Agent Workflow Memory, and MemGuide's
cross-session flight booking.

**Memory types** `[06m–20m]`. Working memory = the context. Episodic = raw logs (the
Generative Agents memory stream). Semantic = facts about the user and the world (ChatGPT
memory). Procedural = skills (Anthropic's brand-guidelines skill file). Parametric vs
context: semantic knowledge is pretrained in; procedural is instruction following;
episodic is "not really" in the weights.

**Storage** `[22m–30m]`. *Filesystem*: each memory a file, bash (`ls`, `grep`) is the
memory API, hierarchy for free (LangChain's Agent Builder layout: AGENTS.md and skills
as procedural, knowledge files as semantic, conversation traces as episodic).
*Database*: vector DB, SQLite for metadata queries, BM25 for exact terms ("recall our
RAG lecture"). *Knowledge graph*: Zep's three levels (episodes → entities → communities),
with LLM-extracted entities/relations and LLM-written community summaries.

**Pattern 1: learning procedures from experience** `[30m–44m]`
- *Voyager* (Minecraft): curriculum proposes a task → GPT-4 writes JavaScript → run with
  environment feedback → on success store the program plus a generated description,
  embedded as the key. Diamond tools reached in 102 prompt iterations only with the
  skill library; without it, iron tools at best.
- *Agent Workflow Memory*: induce reusable workflows from successful web-agent
  trajectories ("to browse a subcategory, hover the main category, then click") and put
  them in the system prompt. Comparable to, sometimes better than, human-written workflows.
- *Skill files*: name + description in context, body read on demand.
- Limitation: procedures go stale when the environment changes (Cao et al., 2026).

**Pattern 2: tiered memory hierarchy** `[44m–54m]`
- *MemGPT*: the LLM manages its own memory with tools. Context = system instructions +
  **working context** (editable with append/replace tools) + **FIFO message queue**.
  Evicted messages go to **recall storage** (exact-string search); **archival storage**
  is a vector DB for long-term facts, searched with pagination.
- *MemoryOS*: short-, mid-, long-term persona memory; promotion is decided by a
  background process using access frequency, not by the model.

**Pattern 3: reflective consolidation** `[54m–58m]`. Reflexion (reflections beat raw
trajectories). *Generative Agents*: memory stream + retrieval + planning +
**reflections written back into the stream**; the ablation shows reflection matters for
believability (a TrueSkill rating from human judges).

**Pattern 4: memory maintenance** `[58m–66m]`
- *Sleep-time compute*: reason over the context while idle, so test-time answers are
  cheaper. The memory version: rewrite "likes blue / likes red more than blue / likes
  gray most / hates green" into one ordered preference.
- *A-Mem*: an agent whose only job is to link, evolve and organise memories
  (Zettelkasten-style).
- *Mem0*: a background workflow extracts facts, compares them to existing memories, and
  picks **ADD / UPDATE / DELETE / NOOP**; graph variant resolves conflicts.

**Evaluation** `[66m–74m]`. Desiderata: realistic, long-context, challenging,
verifiable. *LoCoMo* (simulated user↔user conversations, QA): even with the right
memories retrieved, models don't always use them; retrieving more observations raised
recall but lowered QA accuracy. *PersonaMem* (user↔assistant, preference evolution,
multiple choice): memory/RAG essential, Mem0 helps with evolving preferences.
*LongMemEval-v2* (web-agent trajectories, hundreds of millions of tokens; skipped
aloud). *MemoryArena* (multi-session tasks with verifiable constraints, e.g. group trip
planning where travellers join one by one): **memory agents scored worst**, below
long-context and RAG; Michael notes failures can't be blamed entirely on memory.

**Open problems** `[74m–78m]`. What to remember or forget (is "meetings before 10 aren't
legally binding unless there are pastries" a preference or a joke?). Trust: poisoned
memories with optimised triggers (AgentPoison's self-driving example). Privacy:
PrivacyLens (an agent emails the boss a weekly report that mentions lunch with a
recruiter). Over-personalisation (OP-Bench: answering a question about young voters with
"just like you're focusing on small, healthy swaps…").

### Things only said aloud (not on slides)

- Is memory still needed with 1M-token windows? Yes for the foreseeable future
  ("I don't see memory going away in the next five years"): long agent runs reach tens
  to hundreds of millions of tokens, and models are poor at needle-in-a-haystack over
  very long context. Memory is not opposed to RAG; RAG is often its substrate. `[12m–14m]`
- Why keep episodic memory if you have semantic? Converting logs into facts is lossy;
  raw logs let you recover from a bad choice of what to remember, and examples can
  teach better than descriptions. `[12m]`
- Parametric vs context conflict: "typically context overrides parametric", unless
  something is very deeply fine-tuned. Fine-tuning to memorise facts needs "thousands
  or more documents" and is lossy; for procedural skills, RL in a real environment can
  be worth it. `[18m–20m]`
- Michael's opinion: "if you can get away with it, use the file system"; the cost is
  latency from many bash calls. The lesson he sees: set up the simplest thing and let
  the model run the show. `[26m–28m]`
- Knowledge graphs let you push "intelligence into the lookup" (graph traversal,
  GraphRAG) rather than into the model. `[30m]`
- Voyager prevents exact duplicate skill names but not near-duplicates ("craft iron
  pick" twice under different names). `[34m]`
- AWM vs RL: AWM improves in 10–15 examples; RL needs far more. AWM just updates the
  system prompt between sessions, which won't scale to long-running agents. `[40m]`
- MemGPT's rewriting of the working context is "not super KV-cache friendly". Entity
  choice for recall search is done by the LLM, not a separate NER step. `[48m]`
- No standard metric for memory systems that covers accuracy, latency and cost
  together. `[52m]`
- Sleep-time compute can't beat spending the same compute at test time with the
  question known; its point is to be snappier, and it can be more accurate for a fixed
  test-time budget. A sleep-time agent with tools raises safety questions ("what is your
  agent doing behind the scenes?"). Sleep-time tokens aren't counted in the AIME figure. `[60m–64m]`

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Working memory | The context window | Not the same as MemGPT's "working context" (an editable block inside it) |
| Episodic | Raw trajectories/conversations | Grows without bound; privacy-heavy |
| Semantic | Facts (user, world) | Facts change; need time stamps and updates |
| Procedural | Skills, workflows, code | Goes stale when the environment changes |
| Parametric vs context | In weights vs retrieved | Weights are hard to edit or delete from |
| What / When / How | What to store, trigger, storage | Each choice is a cost/recall trade-off |
| Tiered memory | Fast small tier, slow large tier | Who decides promotion: the model or a heuristic? |
| Consolidation | Reflect/summarise before storing | Summaries can encode errors permanently |
| Maintenance | ADD/UPDATE/DELETE/NOOP | A wrong DELETE is silent data loss |
| Over-personalisation | Using memory when irrelevant | Retrieval needs a relevance gate |
| Memory poisoning | Malicious entries retrieved later | Provenance of each memory matters |

## 4. Research areas and open problems

- **Write policies**: what to store, at what granularity, and when to forget. Future
  relevance is unknown at write time; this is the core unsolved problem.
- **Conflict and time**: preferences change; facts expire. Temporal knowledge graphs
  (Zep) and update operators (Mem0) are early answers.
- **Procedural memory in changing environments**: detecting stale skills, versioning,
  re-verification.
- **Evaluation that ties memory to action** (MemoryArena) rather than recall QA; and
  reporting latency and cost next to accuracy.
- **Security and privacy**: poisoning, cross-user leakage, the right to be forgotten
  (especially for parametric memory), contextual integrity (Lecture 17).
- **Using memory well**: models over-attend to retrieved memories; training or gating
  to ignore irrelevant ones.
- **Long context vs memory**: where the crossover lies as context windows and
  long-context accuracy improve.

## 5. Paper analysis

**Sumers et al., *CoALA* (TMLR 2024, arXiv 2309.02427).** A conceptual framework, not an
empirical paper: modular memories, internal/external actions, a decision loop.
*(my analysis)* Useful vocabulary; the human-memory analogy is loose (as a student's
question showed `[16m]`). Don't expect it to tell you how to build anything.

**Packer et al., *MemGPT* (arXiv 2310.08560).** OS-style "virtual context": the model
pages data between context and external stores using function calls and interrupts.
Evaluated on document analysis and multi-session chat. *(my analysis)* The deep memory
retrieval (DMR) benchmark is the authors' own and later looked near-saturated (Zep:
94.8% vs MemGPT's 93.4%). The architecture relies on the model choosing to save the
right things; with weaker models those tool calls are the failure point. And every
working-context edit breaks the KV cache, as Michael acknowledged.

**Park et al., *Generative Agents* (UIST 2023, arXiv 2304.03442).** Memory stream +
retrieval (recency × importance × relevance) + reflection + planning; 25 agents in a
sandbox. *(my analysis)* The evaluation is **believability** judged by people, not task
success. Reflection helps believability; that does not show it helps a task agent.
Lecture 1's notebook implements the retrieval score.

**Wang et al., *Voyager* (arXiv 2305.16291).** Curriculum + code skill library +
iterative prompting with environment feedback and GPT-4 self-verification. 3.3× more
unique items, tech-tree milestones up to 15.3× faster than prior SOTA. *(my analysis)*
Minecraft gives executable, checkable feedback; most domains don't. The self-verifier
is the same model family as the actor, which is the weakness Lecture 6 discussed.
Single game, GPT-4-only.

**Wang et al., *Agent Workflow Memory* (arXiv 2409.07429).** Induce workflows from
(online: self-judged) successful trajectories. +24.6% and +51.1% **relative** success on
Mind2Web and WebArena. *(my analysis)* Relative gains on low baselines look large; check
absolute numbers in the paper. In the online setting, "success" is judged by an LLM
evaluator, so wrong workflows can be induced from false positives.

**Kang et al., *MemoryOS* (arXiv 2506.06326).** Three tiers with heat-based promotion;
+49% F1 on LoCoMo with GPT-4o-mini. *(my analysis)* A relative F1 gain over unnamed
"baselines" on one benchmark; F1 on free-text answers is a weak metric.

**Lin et al., *Sleep-time Compute* (arXiv 2504.13171).** ~5× less test-time compute for
the same accuracy on stateful GSM-Symbolic/AIME; amortising over related queries cuts
average cost 2.5×. Efficacy correlates with how **predictable** the query is.
*(my analysis)* The datasets were built for the method (a context given before the
question). Total compute rises; it pays off only if contexts are queried repeatedly or
latency matters more than cost. Notebook Problem 6 computes the break-even.

**Xu et al., *A-Mem* (arXiv 2502.12110)** and **Chhikara et al., *Mem0* (arXiv
2504.19413).** Agentic/LLM-managed memory operations. Mem0 reports +26% relative on an
LLM-as-judge metric vs OpenAI's memory on LoCoMo and 91% lower p95 latency than full
context. *(my analysis)* Mem0 and Zep are **vendor papers** evaluating on a benchmark
(LoCoMo) where configuration choices matter a lot; their results have been publicly
disputed between vendors. LLM-as-judge scores also carry judge bias (Lecture 15).
Treat cross-vendor leaderboards as marketing until independently reproduced.

**Rasmussen et al., *Zep* (arXiv 2501.13956).** Temporal knowledge graph (Graphiti);
DMR 94.8% vs 93.4%; up to 18.5% better on LongMemEval with 90% lower latency. *(my
analysis)* A 1.4-point gain on a saturated benchmark is not evidence of superiority.

**Maharana et al., *LoCoMo* (ACL 2024, arXiv 2402.17753).** Machine–human pipeline;
~300 turns and **~9K tokens on average**, up to 35 sessions. *(my analysis)* The slide
says 16.6k tokens per conversation; the abstract says ~9K. Possibly different counting
or the released subset; worth checking before quoting. Either way, 9–17K tokens fits
in any modern context window, so LoCoMo mainly tests *using* memory, not needing it.

**Jiang et al., *PersonaMem* (arXiv 2504.14225).** 180+ simulated user histories, up to
60 sessions; frontier models ~50% on multiple choice. *(my analysis)* Multiple choice
with constructed distractors measures recognition, not generation. Simulated users have
cleaner preference shifts than real ones.

**LongMemEval-V2 (arXiv 2605.12493).** 451 curated questions over up to 500
trajectories / 115M tokens. A coding agent over trajectories stored as files
(AgentRunbook-C, 72.5%) beats the best RAG baseline (48.5%). *(my analysis)* The slide's
comparison pairs filesystem memory with GPT-5.4-mini against retrieval with Qwen3.5-9B,
so **model and memory design are confounded**; the slide itself notes "better model
advantage". Check the paper's same-model comparison before concluding "filesystem >
RAG".

**He et al., *MemoryArena* (arXiv 2602.16313).** Interdependent multi-session tasks;
agents near-saturated on LoCoMo do poorly. *(my analysis)* Strongest benchmark design
in the lecture (action-coupled, verifiable). But "memory agents scored worst" mixes
memory quality with whatever else those agent frameworks do differently.

**Chen et al., *AgentPoison* (NeurIPS 2024, arXiv 2407.12784).** Optimised triggers map
queries to poisoned memories; no fine-tuning needed. *(my analysis)* Michael calls the
driving example "a little bit of a toy". The threat model (attacker can write to your
memory store) is realistic for agents that store web content or emails.

**OP-Bench (arXiv 2601.13722).** 1,700 instances; over-personalisation (irrelevance,
repetition, sycophancy) is widespread once memory is added; proposes a filtering step.

## 6. Critical review *(my analysis)*

1. **"Context typically overrides parametric memory" is too simple.** Knowledge-conflict
   studies find models accept coherent counter-evidence in context but can stick with
   strong parametric beliefs, especially when the context is mixed. Test your case.
2. **Fine-tuning as memory** was dismissed briefly. The bigger issue isn't data volume:
   fine-tuning new facts into a model is unreliable and can increase hallucination, and
   you can't delete a fact from weights when a user asks you to. That matters for
   privacy law, not only accuracy.
3. **"Use the filesystem" is an opinion** backed mainly by LongMemEval-v2, where the
   comparison is confounded by model choice. It is probably good advice for coding
   agents with strong models; for latency-bound chat assistants it may not be.
4. **Vendor benchmarks.** Several cited systems (Mem0, Zep) are products evaluated by
   their makers on LoCoMo, with LLM judges. The lecture presents their numbers without
   that caveat.
5. **Maintenance is where systems fail silently.** An UPDATE that overwrites a still-true
   fact, or a DELETE driven by a misread message, loses information with no trace. Keep
   the episodic log as ground truth (Lecture 6's event-log idea) so semantic memory can
   be rebuilt.
6. **Security deserves more than one slide.** Memory turns a one-off prompt injection
   into a **persistent** one: a poisoned memory is re-retrieved in every future session.
7. **The four patterns are not exclusive** (Generative Agents is tiered, reflective and
   maintained). Use them as lenses, as Michael says.

## 7. Self-check questions

1. Map each to CoALA: (a) your `CLAUDE.md`; (b) a vector DB of past chats; (c) "user is
   vegetarian"; (d) the current tool outputs.
2. What is the difference between MemGPT's recall storage and archival storage? Who
   writes to each?
3. Why does Voyager store a *description* embedding as the key rather than the code?
4. Give one reason to keep episodic memory even if you extract semantic facts.
5. When does sleep-time compute save total compute, and when does it only save latency?
6. What are Mem0's four memory operations? Describe a failure for each of UPDATE and DELETE.
7. Name the four desiderata for memory benchmarks and say which one LoCoMo fails most.
8. Why does memory make prompt injection worse?
9. What is over-personalisation and how would you gate against it?
