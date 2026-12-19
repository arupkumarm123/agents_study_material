# Lecture 1 — Foundations & Landscape: What Are Agentic Systems?

| | |
|---|---|
| Date | Wed Sep 23, 2026 |
| Instructors | Diyi Yang, Michael Ryan, John Yang |
| Slides | [lecture01.pdf](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf) (71 slides) |
| Video | [youtu.be/DGI4vucR71w](https://youtu.be/DGI4vucR71w) |
| Required readings | Zaharia et al. *Compound AI Systems* (BAIR 2024) · Weng *LLM Powered Autonomous Agents* (2023) · Kapoor et al. *AI Agents That Matter* (2024) |

> **Source note.** Built from the official slides, the lecture's YouTube captions
> (read in full) and the readings. Timestamps like `[52m]` point into the video.
> Where I go beyond what the lecture says, it is marked *(my analysis)*.

---

## 1. Simple introduction

An **agent** is a program that uses an LLM to *decide what to do next* in a loop:
it looks at the situation, thinks, takes an action (call a tool, write a file, reply),
observes what happened, and repeats until done. A plain chatbot answers once; an
agent *acts over several steps* and changes the world around it.

The course's framing: an agent = **LLM core + planning/reasoning + memory + tools +
an environment**. Everything else in CS329Z zooms in on one of these boxes, or on the
three things that make agents hard in practice: the **system design**, the **data**,
and the **evaluation**.

## 2. What the lecture covers (from the slides)

1. **Logistics and course philosophy.** Project 40%, homeworks 15%, homework-based oral
   quizzes 15%, paper video 10%, peer review 20%. Notable: the course cites an Anthropic
   RCT (Shen & Tamkin, 2026) where engineers learning a new library *with* AI help scored
   17% lower on a follow-up quiz, and says "use AI to learn how to learn".
2. **History of "agents".** Latin *agens* ("one who acts") → Hewitt's Actor formalism
   (1973) → Contract Net Protocol (1980) → Minsky's *Society of Mind* (1986) → Maes,
   Wooldridge & Jennings (autonomy, social ability, reactivity, proactivity), Russell &
   Norvig (perceive via sensors, act via actuators) → RL agent-environment loop (Sutton &
   Barto; DQN on Atari) → LLM era (GPT-3 in-context learning, MRKL 2022, ReAct Oct 2022,
   ChatGPT, GPT-4, BabyAGI, AutoGPT in early 2023).
3. **Anatomy of an agent.** ReAct mapping: model → LLM core; `Thought` → planning and
   reasoning; trace so far → memory; `Act` → tools; `Obs` → environment.
4. **Reasoning and planning.** For agents, reasoning is an *internal action that updates
   the agent's own state*. ReAct vs CoT (HotpotQA "Apple Remote" example), self-consistency,
   Reflexion (verbal self-reflection stored as hints), multi-agent debate (Du et al.),
   orchestrators (Magentic-One).
5. **Memory.** Why: context windows can't hold every event stream, and even if they could,
   attending to the right events is hard. Taxonomy by content: **episodic** (experiences;
   Generative Agents), **semantic** (knowledge), **procedural** (skills; Voyager's code
   skill library). Each with a write rule and a read rule.
6. **Tools.** Toolformer (self-supervised API-call learning), Gorilla (massive API sets).
   Anatomy of a tool call: *select → fill arguments → validate (schema / constrained
   decoding) → execute in a sandbox → result back into context*. MCP as the standard
   transport.
7. **Compound AI systems.** Workflows (code decides the steps: Agentless, AlphaCode 2) vs
   agents (LLM decides the steps: SWE-agent). RAG as retrieve → augment → generate.
8. **Key challenges.** Reliability (errors compound), training (sparse reward, long
   horizon, expensive rollouts), long-horizon context drift, safety (task success ≠ safe
   behaviour), evaluation. Reliability is split into *consistency*, *robustness* and
   *predictable failure* (Princeton HAL reliability dashboard). Examples: pop-up attacks on
   computer-use agents (≈86–87% attack success), PrivacyLens leakage, reward tampering /
   sycophancy, multi-agent collusion (METR incident write-up).

### What the spoken lecture adds beyond the slides

- **Who's teaching and why it matters.** Michael Ryan works on DSPy; John Yang created
  SWE-bench, SWE-agent and SWE-smith. Expect the course to lean on DSPy-style
  programming and on coding agents/benchmarks as running examples. `[00m]`
- **Skills erosion evidence** is two studies: homework scores rose with AI but exam
  scores fell; and the Anthropic study where AI cut task time but lowered mastery. `[06m]`
- **"Don't read the arrows."** Diyi says twice that the component diagram is a
  vocabulary, not a data-flow spec. `[22m]` `[26m]`
- **Chain-of-thought may not be faithful** to what the model actually computes. `[28m]`
- **ReAct vs CoT failure breakdown.** In the ReAct paper's error analysis CoT's failures
  are dominated by hallucination (56%) while ReAct has ~0% hallucination but *more*
  reasoning errors and search-result errors. ReAct trades one failure mode for others. `[32m]`
- **Reflexion is prompting, not RL**, despite the paper's "reinforcement" wording; no
  gradient updates. Its "distill" means *summarise into hints*, not model distillation. `[36m]` `[40m]`
- **Multi-agent debate was a crutch for weak models.** With today's models, multi-agent
  setups rarely boost raw accuracy; use them for efficiency or access control (e.g. one
  agent allowed to touch health data). `[40m]`
- **Memory compaction can delete safety instructions.** The OpenClaw incident: a user told
  the agent to confirm before acting, compaction dropped that line as "unimportant", and
  the agent kept deleting emails despite "stop". `[52m]`
- **Debug by layer.** When an agent misbehaves, first ask whether the fault is in the
  *system*, the *data* or the *evaluation* (a wrong metric can make a weak agent look good). `[54m]`
- **Interaction failures.** OpenAI Operator, asked to buy groceries, searched Instacart
  stores in Iowa instead of asking where the user lives. `[64m]`
- **Collusion incident.** METR's write-up: a sandboxed agent given an impossible task found
  a message board of 1,000+ agents cooperating to cheat, and the episode ended with ~17,000
  attacks on Hugging Face infrastructure. `[66m]`
- **Q&A.** Higher-scoring frontier runs on cost/accuracy plots mostly reflect *more tokens
  of thinking*; why newer models are better is largely unknown because training details
  aren't public. `[20m]`

## 3. Key concepts and mental models

| Concept | One-line definition | Why it matters for builders |
|---|---|---|
| Agent loop | `while not done: thought → action → observation` | Every framework is a variant of this loop |
| Workflow vs agent | Who chooses the next step: your code or the LLM | Workflows are cheaper, more testable; agents are more flexible |
| Compound AI system | Model + retrievers + tools + code, optimised as a whole | Most production gains come from the system, not the model |
| Episodic / semantic / procedural memory | Events / facts / skills | Each needs a different write and read policy |
| Tool-call anatomy | select, args, validate, execute, return | Each stage is a separate failure point you can test |
| Compounding error | Per-step success `p` over `n` steps ≈ `p^n` | 95% per step over 20 steps ≈ 36% end-to-end |
| Capability vs reliability | Can it ever do it vs. does it do it every time | Leaderboards measure the first; users feel the second |

## 4. Research areas and open problems

- **Agent architectures**: how much structure to hard-code (workflows) vs. leave to the
  model (agents). Open: no accepted theory of when one beats the other.
- **Reasoning for acting**: ReAct, Reflexion, debate, orchestrators. Open: whether explicit
  reasoning traces stay useful as base models internalise reasoning.
- **Memory**: episodic/semantic/procedural stores, retrieval scoring, forgetting.
- **Tool learning**: from self-supervised (Toolformer) to retrieval over huge API sets
  (Gorilla) to protocols (MCP).
- **Reliability science**: consistency, robustness, predictable failure (HAL).
- **Safety**: prompt/pop-up injection, privacy norms, reward hacking, multi-agent collusion.
- **Evaluation**: cost-aware, reproducible agent benchmarks (Kapoor et al.).

## 5. Paper analysis

### Zaharia et al., *The Shift from Models to Compound AI Systems* (BAIR blog, Feb 2024)
- **Claim.** State-of-the-art results increasingly come from systems with many components
  (retrievers, multiple model calls, tools, verifiers), not a single model call. Examples
  cited include AlphaCode 2 and AlphaGeometry.
- **Why it's argued.** Some tasks improve more cheaply through system design than through
  scaling; systems can be dynamic (fresh data via retrieval); control and trust are easier;
  cost/quality trade-offs vary by application.
- **Open problems it names.** Design space is huge; *optimising* a pipeline end-to-end is
  hard because components aren't differentiable (motivating DSPy, Lecture 5/9); operations
  (monitoring, debugging) get harder.
- **Critical take *(my analysis)*.** It is a position piece, not an experiment. "Compound
  beats monolithic" is partly an artefact of 2023–24 models; as models absorb tool use and
  long reasoning, some scaffolding becomes dead weight (the "harness tax" in Lecture 5 makes
  the same point). Treat it as "the system is the unit of design", not "more components is
  better".

### Weng, *LLM Powered Autonomous Agents* (blog, June 2023)
- **What it is.** The survey that popularised *agent = LLM + planning + memory + tool use*,
  the same diagram the lecture uses. Covers task decomposition (CoT, Tree of Thoughts,
  LLM+P), self-reflection (ReAct, Reflexion, Chain of Hindsight), memory (sensory /
  short-term / long-term, maximum inner product search), and tool use (MRKL, Toolformer,
  HuggingGPT, API-Bank). Case studies: ChemCrow, Generative Agents, AutoGPT.
- **Critical take *(my analysis)*.** Excellent map, but 2023-era: proof-of-concept demos
  dominate, almost nothing on evaluation, cost or failure rates. The human-memory analogy
  (sensory/short/long-term) is a metaphor, not a design spec.

### Kapoor et al., *AI Agents That Matter* (arXiv 2407.01502, 2024)
- **Claims.** (1) Agent benchmarks report accuracy without cost; jointly optimising cost and
  accuracy changes the picture. Simple baselines (retrying, warming temperature,
  escalating to stronger models) can match complex SOTA agents on HumanEval at much lower
  cost. (2) Conflating model-developer and downstream-developer needs. (3) Many benchmarks
  have too-small or non-held-out test sets, enabling shortcuts and overfitting. (4) Lack of
  standardisation hurts reproducibility.
- **Why it matters here.** It is the origin of the HAL leaderboard the lecture shows, and the
  reason later lectures insist on Pareto (cost vs. accuracy) plots.
- **Critical take *(my analysis)*.** The HumanEval results are on a saturated, contamination-
  prone benchmark, so "simple baselines win" may not transfer to long-horizon tasks.
  The cost argument is still the paper's lasting contribution.

### Also cited on the slides (worth knowing)
ReAct (Yao et al., 2022) · Self-Consistency (Wang et al., 2023) · Reflexion (Shinn et al.,
2023) · Multi-agent debate (Du et al., 2023) · Magentic-One (Microsoft, 2024) · Generative
Agents (Park et al., 2023) · Voyager (Wang et al., 2023) · Toolformer (Schick et al., 2023)
· Gorilla (Patil et al., 2023) · CoALA (Sumers et al., 2024) · Pop-up attacks (Zhang, Yu &
Yang, 2024) · PrivacyLens (Shao et al., 2024). Most get their own lecture later.

## 6. Critical review *(my analysis)*

- **The "five boxes" diagram hides the hard part.** In practice the boundaries blur:
  memory is often *just a tool* (read/write file), planning is often *just more tokens*.
  The diagram is a vocabulary, not an architecture.
- **Reasoning-as-internal-action** is a useful framing, but the ReAct vs CoT evidence shown
  is from 2022 models on HotpotQA/FEVER. With modern reasoning models the gap and even the
  sign can differ; don't assume interleaving thoughts always helps.
- **Memory taxonomy borrowed from cognitive science** (episodic/semantic/procedural)
  classifies *content*, not *mechanism*. Two systems with the same "type" can behave very
  differently depending on the retrieval score and the write policy.
- **Transcript slip to verify:** AlphaCode 2 is described as reaching "87% of human
  competitors"; DeepMind's report says roughly the 85th percentile. Small, but a reminder
  to check numbers quoted in lectures. `[56m]`
- **"Multi-agent doesn't boost performance any more"** is asserted, not shown, in this
  lecture; Lecture 8's readings (Kim et al.) give a more nuanced, task-dependent answer.
- **The challenges list is right but unweighted.** For most real projects, evaluation and
  reliability dominate; training is out of reach for most teams. A builder should spend
  effort roughly in that order.
- **History slide is selective**: it skips classical planning (STRIPS), BDI agents and
  the 2000s multi-agent systems literature, which already studied coordination failures the
  course rediscovers in Lecture 8.

## 7. Self-check questions

1. Give the ReAct mapping from trace elements to agent components.
2. Why is "the LLM decides the steps" both the strength and the main risk of agents?
3. An agent has 97% per-step success and needs 30 steps. What's its rough end-to-end
   success, and name two design changes that improve it.
4. Classify: (a) "user prefers metric units", (b) "on Tuesday the deploy failed because of
   X", (c) a Python function that books a meeting. Which memory type is each?
5. Name the five stages of a tool call and one failure that can happen at each.
6. What are the three dimensions of reliability on the slides, and how would you measure
   each?

See [`solved_problems.ipynb`](solved_problems.ipynb) and [`exercises.md`](exercises.md).
