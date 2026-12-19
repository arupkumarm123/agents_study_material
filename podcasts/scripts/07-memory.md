# Episode 7 — Agent memory
Source: lectures/07-memory/README.md (CS329Z Lecture 7, Michael Ryan). Hosts: Maya (explainer), Sam (skeptic).

MAYA: Welcome to Agents, Unpacked. I'm Maya.
SAM: I'm Sam. Today, memory. Lecture seven, Michael Ryan.
MAYA: Without memory, an agent starts every session from zero. It forgets procedures, like how you launch your experiments. It forgets knowledge, like your rules and preferences. And it forgets progress, what it was doing an hour ago.
SAM: The motivating failures were good.
MAYA: Two. An agent at Andon Labs wrote an employee handbook with a lateness policy, then kept ignoring that policy when employees were late. And again the inbox agent that lost its "suggest, don't act" instruction during compaction and deleted emails.
SAM: So first question people always ask: with million-token context windows, do we still need memory?
MAYA: Michael's answer was yes, for at least five years. Long agent runs reach tens to hundreds of millions of tokens, and models are poor at finding things in very long context. And memory isn't opposed to RAG. RAG is often its substrate.
SAM: Fair. Let's do the taxonomy.
MAYA: From the CoALA framework, borrowed from cognitive science. Working memory is the context window. Episodic is raw logs of past experience, like the memory stream in Generative Agents. Semantic is facts about the user and the world, like ChatGPT's memory. Procedural is skills, like a skill file. And each can live in the weights or be retrieved into context.
SAM: My note on CoALA: it's a conceptual framework, not an empirical paper. Useful vocabulary, and the human analogy is loose. It won't tell you how to build anything.
MAYA: There was a good spoken question: why keep episodic logs if you've extracted the facts?
SAM: And the answer was right. Turning logs into facts is lossy. Raw logs let you recover from a bad choice about what to remember, and examples can teach better than descriptions.
MAYA: Also: when context and weights conflict, context typically wins. And fine-tuning to memorise facts needs thousands of documents and is lossy. For procedural skills, reinforcement learning in a real environment can be worth it.
SAM: Storage next.
MAYA: Three options. A filesystem, where each memory is a file and bash commands like ls and grep are the memory API. A database: a vector store, SQLite for metadata, BM25 for exact terms. Or a knowledge graph, like Zep's three levels: episodes, entities, communities.
SAM: Michael's opinion was memorable.
MAYA: "If you can get away with it, use the file system." The cost is latency from many bash calls. Set up the simplest thing and let the model run the show.
SAM: Then the four architecture patterns, which Michael said are his own synthesis, not a standard taxonomy. Good that he flagged it.
MAYA: Pattern one: learning procedures from experience. Voyager, in Minecraft: a curriculum proposes a task, GPT-4 writes code, it runs with environment feedback, and on success the program is stored with a description as its key. Diamond tools were reached only with the skill library. Then Agent Workflow Memory: induce reusable workflows from successful web trajectories and put them in the system prompt. And skill files.
SAM: Critiques. Minecraft gives executable, checkable feedback, most domains don't. Voyager's self-verifier is the same model family as the actor. Voyager blocks exact duplicate skill names, but not near-duplicates. And Agent Workflow Memory's gains are relative, plus twenty-four and fifty-one percent, on low baselines. In the online setting, success is judged by an LLM, so it can induce wrong workflows from false positives. And procedures go stale when the environment changes.
MAYA: Pattern two: tiered memory. MemGPT, where the model manages its own memory with tools, like an operating system paging memory. The context holds instructions, an editable working context, and a message queue. Evicted messages go to recall storage, and long-term facts go to archival storage, a vector database.
SAM: MemGPT relies on the model choosing to save the right things. With weaker models, those tool calls are the failure point. Every edit to working context breaks the KV cache, which Michael acknowledged. And its benchmark is the authors' own and near saturated: Zep later reported ninety-four point eight versus MemGPT's ninety-three point four. A one point four point gain on a saturated benchmark isn't evidence of anything.
MAYA: MemoryOS is the contrast: promotion between tiers is decided by a background process using access frequency, not by the model.
SAM: Which raises a key design question: who decides promotion, the model or a heuristic?
MAYA: Pattern three: reflective consolidation. Generative Agents: twenty-five agents in a sandbox, with a memory stream, retrieval scored by recency, importance and relevance, plus planning, and reflections written back into the stream. Ablations showed reflection matters.
SAM: For believability, judged by people. Not task success. That's a different claim.
MAYA: Pattern four: memory maintenance. Sleep-time compute reasons over context while idle, so test-time answers are cheaper. Example: rewrite "likes blue, likes red more than blue, likes gray most, hates green" into one ordered preference. A-Mem links and evolves memories like a Zettelkasten. And Mem0 runs a background workflow that extracts facts and chooses add, update, delete or no-op.
SAM: Sleep-time compute: about five times less test-time compute for the same accuracy, but total compute rises. Michael said aloud that it can't beat spending the same compute at test time with the question known. It's about latency. And a sleep-time agent with tools raises the question: what is your agent doing behind your back? On Mem0 and Zep, they're vendor papers on a benchmark where configuration matters a lot, and results have been publicly disputed. Treat cross-vendor leaderboards as marketing until reproduced.
MAYA: And a wrong delete in Mem0 is silent data loss.
SAM: Exactly.
MAYA: Then evaluation. LoCoMo: simulated conversations with QA. Even with the right memories retrieved, models don't always use them, and retrieving more raised recall but lowered accuracy. PersonaMem: evolving preferences, multiple choice. LongMemEval version two: web-agent trajectories up to over a hundred million tokens. And MemoryArena: multi-session tasks with checkable constraints, like a group trip where travellers join one by one. Memory agents scored worst there, below long context and RAG.
SAM: My notes. The slide says LoCoMo conversations are about sixteen thousand tokens, the abstract says about nine thousand. Either way, that fits any modern window, so it tests using memory, not needing it. PersonaMem is multiple choice, so it measures recognition, not generation. For LongMemEval version two, the slide compares a filesystem agent on one model against RAG on a smaller model, so model and memory design are confounded. MemoryArena is the strongest design here, action-coupled and verifiable. And Michael was careful: failures can't be blamed entirely on memory.
MAYA: Also said aloud: there's no standard metric covering accuracy, latency and cost together.
SAM: Which is a research project waiting to happen.
MAYA: Open problems. What to remember or forget. Michael's example: is "meetings before ten aren't legally binding unless there are pastries" a preference or a joke? Trust: poisoned memories with optimised triggers, like AgentPoison. Privacy: an agent emails the boss a weekly report that mentions lunch with a recruiter. And over-personalisation: answering a question about young voters with "just like you're focusing on small, healthy swaps".
SAM: The research list: write policies, the core unsolved problem, since future relevance is unknown at write time. Conflict and time, because preferences change and facts expire. Stale procedural memory. Evaluation that ties memory to action and reports cost. Security, privacy, and the right to be forgotten, which is really hard for memory in the weights. Using memory well, since models over-attend to whatever you retrieve. And where long context crosses over memory.
MAYA: If you had to build one thing tomorrow?
SAM: Memory with provenance. Every entry records where it came from and when. That helps with poisoning, staleness and deletion all at once.
MAYA: Let me add one more concept before the quiz: the "what, when, how" of memory design. What do you store, facts, logs or skills? When do you write, every turn, at session end, or in a background job? And how do you store it, files, a database, or a graph?
SAM: Every one of those is a cost-versus-recall trade-off. Writing every turn is expensive and noisy. Writing at the end risks losing things when the session crashes. And background consolidation means a second model is silently rewriting your agent's beliefs.
MAYA: And reading has the same problem in reverse. LoCoMo showed retrieving more memories can lower accuracy.
SAM: Right. Using memory well is as hard as storing it. Models over-attend to whatever lands in context. A research direction I like is training models, or adding a gate, to ignore irrelevant memories.
MAYA: Quiz to take away. Your memory agent cheerfully recalls a user's diet when asked about election polling. Which open problem is that?
SAM: Over-personalisation. You need a relevance gate before injecting memories.
MAYA: Next episode: multi-agent systems. Thanks for listening.
