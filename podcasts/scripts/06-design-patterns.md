# Episode 6 — Agent design patterns
Source: lectures/06-design-patterns/README.md (CS329Z Lecture 6, Michael Ryan). Hosts: Maya (explainer), Sam (skeptic).

MAYA: Welcome to Agents, Unpacked. I'm Maya.
SAM: I'm Sam. Today: design patterns, the reusable shapes of agent systems. Lecture six, Michael Ryan.
MAYA: Quick review first. Workflows are predictable because control flow lives in your code. Agents are adaptable because control flow lives in the model. The lecture then covers three families: workflow patterns, reasoning-and-acting patterns, and context management.
SAM: Let's start with the five workflow patterns, from Anthropic's "Building Effective Agents".
MAYA: One, prompt chaining: a fixed sequence of smaller calls. Like the calendar demo from last time, extract the event in one call, pick an emoji in a second. It trades latency for accuracy.
SAM: With a spoken caveat: chaining is usually slower, except when two short calls with no reasoning replace one long reasoning call.
MAYA: Two, routing: classify the input, then send it to a specialised prompt or model. It's also a cost tool. Easy cases go to the cheap model.
SAM: Router errors are silent. If the router misclassifies, the downstream prompt just does its best on the wrong problem. Measure accuracy per route.
MAYA: Three, parallelisation, in two flavours. Sectioning, like running a safety classifier in parallel with the main call. And voting, same input N times, then aggregate.
SAM: And voting has a hidden assumption the lecture doesn't mention: independence. If you sample one model at one temperature, the errors are correlated. When the model is confidently wrong, voting makes it more confidently wrong.
MAYA: Four, orchestrator-workers. Like parallelisation, but an LLM decides at run time how many subtasks there are and what they are.
SAM: Unbounded fan-out means unbounded cost. Set a cap.
MAYA: And five, evaluator-optimizer: generate, critique, revise. Michael gave two conditions for it to work. The feedback must be expressible in words, and the evaluator must actually be able to give it. If you're optimising, say, human preference that the model can't judge, don't use it.
SAM: That's a really good rule. A weak or biased evaluator makes this loop worthless or actively harmful. My broader critique: none of these patterns came with a cost rule. Every pattern adds calls, and there's no "use it when the accuracy gain beats the cost". You have to compute that yourself.
MAYA: Then compositions. STORM writes Wikipedia-style articles using all of them. The model decides how many perspectives to research, each perspective runs a simulated conversation between a writer and an expert, and the writer ends the loop by saying "thank you", with a hard turn cap as backup.
SAM: STORM was evaluated partly with LLM-graded rubrics plus editor feedback, and the editors themselves flagged source bias and over-association of unrelated facts. Good example of composition, weak evidence that each component is necessary.
MAYA: And Archon searches over inference-time building blocks, generators, fusers, critics, rankers, verifiers, with Bayesian optimisation. The architecture it found for math mixes several models, and past some token budget it beat o1.
SAM: The comparison isn't compute-matched. Archon makes many calls across several models against single-call baselines. "Beats o1 past a token budget" is the honest phrasing, and to Michael's credit that's how he said it. Also the search is tuned on the same benchmarks it reports, so expect overfitting.
MAYA: Now reasoning and acting patterns. ReAct first. Michael made a point many people miss: in the original paper, ReAct prompting actually lost to simpler baselines at PaLM five-forty-B on some tasks. Fine-tuning on ReAct trajectories is what made it win.
SAM: Precise version: on HotpotQA, ReAct prompting was below chain of thought, on FEVER it was above, and the best prompted results combined both. The durable lesson is that the format gets learned in post-training. Which is exactly what happens today with agentic post-training.
MAYA: Reflexion: an evaluator scores a trial, the model writes a verbal reflection, and that reflection goes into memory for the next trial. Ablations show reflections beat simply replaying past trajectories.
SAM: Check the feedback source per task. On HumanEval, the signal is self-generated unit tests, which is honest. On HotpotQA, the evaluator was exact match against the gold answer. That's an answer key you will never have in deployment.
MAYA: Which leads to Huang and colleagues, "LLMs Cannot Self-Correct Reasoning Yet". Without external feedback, "review your answer" loops made math and commonsense results worse.
SAM: And Michael's two caveats are fair: it predates reasoning models, which self-correct inside their own reasoning, and you should benchmark before adding a reflection step.
MAYA: CRITIC shows the fix: give the verifier tools, like search or a code interpreter, and it works much better.
SAM: Small citation slip: the slide labelled CRITIC credits its table to the Huang paper's arXiv ID. But the real lesson stands. It's the feedback that improved, not the model's ability to critique itself.
MAYA: Then CodeAct: actions as Python code instead of JSON tool calls. The example was finding the cheapest of four countries to buy a phone. One code block loops over the countries and answers. Higher success, fewer turns. Up to twenty percent higher success across seventeen models.
SAM: "Up to" means best case, and the example is designed for loops. The hidden cost: you're executing arbitrary model-written code. You need a real sandbox.
MAYA: ReWOO plans the whole tool graph up front with placeholders, workers fill them in, and a solver answers. Five times more token-efficient and a bit more accurate than ReAct on HotpotQA.
SAM: Structural weakness: if step two's query depends on what step one found, a placeholder can carry the value, but the plan can't branch on it.
MAYA: And LLMCompiler is like ReWOO, but runs independent calls in parallel and replans when a verifier says the task failed. Up to three point seven times faster.
SAM: Bounded by how wide the task graph is, basically Amdahl's law. And Michael's view, which I share: native parallel tool calls in modern APIs give you much of this for free. Though I'd push back on his claim that planning patterns are superseded by code. A script written before seeing observations has the same weakness as ReWOO.
MAYA: Now the third family: context management. Two principles. Keep it focused, only what the task needs. And preserve continuity, don't drop requirements, goals, constraints or progress, and don't break the KV cache needlessly.
SAM: These two pull against each other, which is the interesting part.
MAYA: Patterns. The persistent event log, from OpenHands: every message, action and observation goes into an immutable stream, and each LLM call rebuilds its input from that stream. You can change rendering without losing history. Memory offloading, MemGPT-style, which is next episode. Compaction: summarise old turns once you pass a threshold, set below the model's true limit.
SAM: And compaction can drop constraints. That's the email-deleting story again.
MAYA: Then observation masking, from "The Complexity Trap". Observations, not reasoning, dominate the token budget, so just truncate or drop old tool outputs. Cost and solve rate roughly match LLM summarisation, and it's purely programmatic. Mask in batches, every five or ten turns, to protect the KV cache.
SAM: That evidence is narrow. It's SWE-agent on SWE-bench Verified, five model configurations, plus initial evidence on OpenHands. The lecture described it as covering coding and math and more. The abstract supports coding only. And there's a hidden failure: after masking, the agent may re-read the same file, eating your savings.
MAYA: Context isolation: sub-agents fill their own context and return a short summary. And progressive disclosure with skill files: only skill names and descriptions sit in the system prompt, contents load on demand. Michael's distinction: a tool acts on the environment, a skill adds instructions to the context.
SAM: Progressive disclosure has a quiet assumption: the model must know that it needs the skill. If the description is vague, it never loads.
MAYA: Last, the Pi case study. A minimal harness: no sub-agents, no permission checks, no plan mode. Four tools: read, bash, edit, write. A tree-structured history you can branch from. Michael's line: "The best models need a very simple harness, but bad models need better harnesses." He also called Pi's lack of safeguards actively bad for some applications.
SAM: I'd go further. Running an agent with full process permissions is fine in a disposable container and reckless on a laptop with your credentials. And "the best models need simple harnesses" was offered without data. It's a hypothesis.
MAYA: Which leads into research questions. When does scaffolding stop paying? Systematic ablations of harness features across model strengths are rare. Does external reflection add value on top of reasoning models? Can automatic architecture search avoid overfitting and use compute-matched baselines? How do you manage context under KV-cache constraints? Can we learn context policies instead of hand-writing rules? And when should you plan up front versus interleave?
SAM: My pick is learned context policies. Every pattern today is a hand-written rule. Teaching a model to manage its own context is wide open.
MAYA: Quiz to take away. You add five-way majority voting and accuracy barely moves. Most likely reason?
SAM: Correlated errors. Same model, same prompt, same mistakes. Diversify the samples or use a real verifier.
MAYA: Next episode: memory architectures. Thanks for listening.
