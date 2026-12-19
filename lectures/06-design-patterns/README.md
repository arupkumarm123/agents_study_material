# Lecture 6 — Agent Design Patterns & Scaffolds

| | |
|---|---|
| Date | Mon Oct 12, 2026 |
| Lecturer | Michael Ryan |
| Slides | [lecture06.pdf](https://web.stanford.edu/class/cs329z/slides/lecture06.pdf) |
| Video | [youtu.be/JC_pLC5EX_w](https://youtu.be/JC_pLC5EX_w) |
| Readings | Yao et al. *ReAct* (ICLR 2023) · Anthropic *Building Effective Agents* (blog, Dec 2024) · LangChain *Context Engineering for Agents* (blog) · extra: Shinn et al. *Reflexion*, Wang et al. *CodeAct* |

> **Source note.** Slides + full YouTube captions + the arXiv abstracts of every paper
> cited on the slides. `[mm]` = minute in the video. *(my analysis)* marks my commentary,
> not the lecture's. Numbers quoted from papers are from their abstracts unless I say
> otherwise; I did not re-run any of them.

---

## 1. Simple introduction

Lecture 5 gave you the tools; this lecture gives you the **recipes**. A design pattern
is a reusable shape for an LLM system. The lecture has three groups of them:

1. **Workflow patterns** (your code decides the control flow): prompt chaining,
   routing, parallelization, orchestrator–workers, evaluator–optimizer. These are the
   five from Anthropic's *Building Effective Agents*.
2. **Reasoning/acting patterns** (the model decides): ReAct (think, then act),
   Reflexion (reflect on feedback and remember it), CodeAct (actions are code), and
   plan-then-execute (ReWOO, LLMCompiler).
3. **Context patterns** (what goes into each LLM call): event log, memory offloading,
   compaction, observation masking, context isolation (sub-agents, progressive
   disclosure via skill files).

It ends with a case study of **Pi**, a deliberately minimal coding-agent harness.

The opening quote (Martin Fowler) sets the tone: patterns are "half-baked"; you always
adapt them. That is the right attitude for everything below.

## 2. What the lecture covers

**Workflows vs agents (review).** Workflows are more predictable because control flow is
in code; agents are more adaptable because control flow is in the model. `[04m]`

**Five workflow patterns** `[06m–14m]`
- *Prompt chaining* trades latency for accuracy. Michael's example is the Lecture 5
  calendar demo: extract the event, then pick the emoji, as two calls. `[08m]`
- *Routing*: classify, then send to a specialised prompt or model. It is also a cost
  tool: easy cases go to a cheap model.
- *Parallelization*: **sectioning** (e.g. run a safety classifier in parallel with the
  main call) and **voting** (same input N times, aggregate).
- *Orchestrator–workers*: like parallelization, but the number and kind of subtasks is
  decided at run time by an LLM.
- *Evaluator–optimizer*: generate, critique, revise. It needs two conditions: feedback
  that can be **put into words**, and an evaluator that is **able to give it**. If what
  you optimise is, say, human preference that the model can't judge, don't use it. `[12m–14m]`

**Compositions** `[16m–32m]`
- *STORM* (Wikipedia-style article writing) mixes all of them: the LLM decides how many
  perspectives to generate (orchestrator–workers, with a max set as a hyperparameter);
  each perspective runs a simulated writer↔expert conversation; the writer ends the loop
  by saying "thank you", with a hard cap on turns as a backstop. `[18m–22m]`
- *Archon* searches over inference-time building blocks (generator, fuser, critic,
  ranker, verifier, unit-test generator) with Bayesian optimisation. The math
  architecture it found mixes GPT-4o, Llama 3.1, Qwen 2.5 and others with Claude as
  critic/ranker and GPT-4o as verifier. Past some token budget, it beat o1. Michael
  himself remarked that math is an odd place to show this off. `[24m–32m]`

**Reasoning/acting patterns** `[34m–54m]`
- *ReAct*: reasoning before acting helps. Michael points out the original paper found
  ReAct **prompting** lost to simpler baselines at PaLM-540B (he suspects a dataset
  artifact), and that **fine-tuning** on ReAct trajectories is what made it win. Today
  agentic post-training is standard. `[36m]`
- *Reflexion*: an evaluator scores a trial; the model writes a verbal reflection; the
  reflection is stored in memory (context) for the next trial. Ablation: reflection
  beats replaying past trajectories alone. `[38m–40m]`
- *LLMs Cannot Self-Correct Reasoning Yet* (Huang et al.): with no external feedback,
  "review your answer" loops made GSM8K and CommonsenseQA **worse**. Michael's two
  caveats: this predates reasoning models, which do self-correct inside their reasoning;
  and you should benchmark before adding a reflection step. `[40m–42m]`
- *CRITIC*: give the verifier tools (search, code interpreter) and it works much better. `[44m]`
- *CodeAct*: actions as Python code instead of JSON calls. Slide example: find the
  cheapest of four countries for a phone; one code block loops over countries and
  answers "Japan, $904". Higher success, fewer turns. `[44m–48m]`
- *ReWOO*: plan the whole tool graph up front with placeholders (#E1, #E2), let
  workers fill them, then a solver answers. Fewer tokens, higher accuracy than ReAct. `[50m–52m]`
- *LLMCompiler*: like ReWOO but runs independent calls in **parallel** and **replans**
  when an external verifier says the task failed. Michael's view: much of this has been
  absorbed by code generation and parallel tool calls; planning still matters for
  sub-agent orchestration. `[52m–54m]`

**Context management** `[56m–72m]`
- Principles: **keep it focused** (only what the task needs) and **preserve continuity**
  (don't drop requirements, goals, constraints, progress; and in practice, don't break
  the KV cache needlessly). `[56m–58m]`
- *Persistent event log* (OpenHands): every message, action and observation is appended
  to an immutable stream; each LLM call **rebuilds** its input from it (filter → group →
  convert to messages). Rendering can change without losing history, and hooks can
  watch the stream. `[58m–60m]`
- *Memory offloading* (MemGPT): store facts in memory/files so they can leave the
  context. Covered properly in Lecture 7. `[62m]`
- *Compaction*: summarise old reason/act/observe turns once a threshold is hit (set it
  below the model's true limit). It can be agentic, but you wait while it runs. `[62m–64m]`
- *Observation masking* (*The Complexity Trap*, arXiv 2508.21433): observations, not
  reasoning, dominate the token budget, so just truncate or drop old observations. Cost
  and solve rate are roughly the same as LLM summarisation, and it is programmatic. It
  fits the event log naturally; to protect the KV cache, mask in batches (every 5 or 10
  turns), not every turn. `[64m–66m]`
- *Context isolation*: sub-agents flood their own context and return a short summary;
  **progressive disclosure** via skill files: only skill names/descriptions sit in the
  system prompt; contents load on demand. `[66m–70m]`
- These patterns stack. LangChain's taxonomy: write / select / compress / isolate. `[70m]`

**Case study: Pi** `[72m–76m]`. A minimal harness: no sub-agents, no permission checks,
no plan mode, no to-dos, no background bash. Default tools are read, bash, edit, write.
ReAct loop with JSON tool calls (bash makes it CodeAct-like). Context is a **tree**
you can branch from (an event log); it has skills and standard compaction (a "first kept
entry" cut-off; everything before is summarised). No safeguards: it runs with the
permissions of its process.

### Things only said aloud (not on slides)

- Chaining is usually slower, *except* when two short no-reasoning calls replace one long
  reasoning call. `[08m]`
- Michael suspects ReAct's weak prompting result at 540B is a dataset artifact. `[36m]`
- Reflexion's "harness" was only prompting; CRITIC's verifier gets real tools. `[44m]`
- Skills vs tools: a tool **acts on the environment**; a skill **adds instructions to
  the context** and the agent still has to call tools. Skill names live in the system
  prompt, which survives compaction. `[68m–70m]`
- Why Pi is good despite being minimal: models have become good enough that elaborate
  scaffolding is less needed. "The best models need a very simple harness, but bad
  models need better harnesses." He calls Pi's lack of safeguards "actively bad" for
  some applications. `[74m–76m]`

## 3. Key concepts

| Concept | One-line meaning | Watch out for *(my analysis)* |
|---|---|---|
| Prompt chaining | Fixed sequence of smaller calls | Errors compound across steps (see Lecture 1) |
| Routing | Classifier picks prompt/model | Router errors are silent; measure per-route accuracy |
| Voting | N samples, aggregate | Helps only if errors are not strongly correlated |
| Orchestrator–workers | LLM decides subtasks at run time | Unbounded fan-out → cost; set a cap |
| Evaluator–optimizer | Critique-and-revise loop | Worthless or harmful with a weak/biased evaluator |
| ReAct | Thought → Action → Observation loop | Context grows every turn |
| Reflexion | Store verbal reflections across trials | Needs a trustworthy feedback signal |
| CodeAct | Actions are executable code | Needs a real sandbox |
| ReWOO | Plan with placeholders, execute, solve | Can't adapt when step 2 depends on what step 1 *found* |
| LLMCompiler | DAG of calls, run in parallel, replan | Speed-ups are "up to"; depend on DAG width |
| Event log | Immutable history; context is a rendering | Rendering bugs are invisible without tests |
| Compaction | LLM summary of old turns | Summary can drop constraints (continuity) |
| Observation masking | Drop/truncate old tool outputs | Agent may need to re-read what you dropped |
| Progressive disclosure | Load skills/tools on demand | The model must know *that* it needs the skill |

## 4. Research areas and open problems

- **When does scaffolding stop paying?** The Pi argument (strong models need less
  harness) is plausible but anecdotal. Systematic ablations of harness features across
  model strengths are rare.
- **Self-correction with reasoning models.** Huang et al. predates o1-style models.
  Whether *extrinsic* reflection loops still add value on top of internal reasoning is
  an empirical question per task.
- **Automatic architecture search** (Archon, also Lecture 9's optimisers). Open: search
  cost, overfitting to the benchmark used in the search, and compute-matched baselines.
- **Context management under KV-cache constraints.** How to mask or compact without
  constant re-prefill. Hybrid schemes (mask first, summarise later) are new.
- **Learned context policies.** All patterns here are hand-designed rules. Learning what
  to keep (or training the model to manage its own context) is open.
- **Planning vs reacting.** When is an up-front plan robust, and when must you interleave?
  Dynamic replanning is mostly "retry on verifier failure" today.

## 5. Paper analysis

**Anthropic, *Building Effective Agents* (2024, blog).** The source of the five patterns
and the "start simple" advice. *(my analysis)* It is practitioner guidance, not a
study: no controlled comparisons. Treat the taxonomy as vocabulary, not evidence.

**Yao et al., *ReAct* (ICLR 2023, arXiv 2210.03629).** Interleaves thoughts with actions.
*(my analysis)* The lecture's "prompting lost at 540B" is task-specific: on HotpotQA,
ReAct prompting was below chain-of-thought, while on FEVER it was above; the best
prompted results combined ReAct with CoT self-consistency. The fine-tuning results used
PaLM-8B/62B on a few thousand self-generated trajectories. That is still the durable
lesson: the format is learned in post-training.

**Shinn et al., *Reflexion* (NeurIPS 2023, arXiv 2303.11366).** Verbal reflections in
an episodic buffer; 91% pass@1 on HumanEval. *(my analysis)* Check the feedback source
for each task. On HumanEval the signal is self-generated unit tests (honest). On
HotpotQA, the evaluator was exact match against the **gold answer**, which is an oracle
you won't have in deployment. Huang et al. make exactly this criticism. The lecture
mentions "external feedback" but not that one of them was the answer key.

**Huang et al., *LLMs Cannot Self-Correct Reasoning Yet* (ICLR 2024, arXiv 2310.01798).**
Without external feedback, self-correction doesn't help and can hurt. *(my analysis)*
The slide labelled "CRITIC (2024)" credits its table to this same arXiv ID. CRITIC is
Gou et al., arXiv 2305.11738 (ICLR 2024); the table appears in Huang et al.'s
discussion of it. A small citation slip, worth knowing if you go looking.

**Gou et al., *CRITIC* (ICLR 2024, arXiv 2305.11738).** Verify with tools (search, code
interpreter), then revise. Gains on QA, program synthesis, toxicity. *(my analysis)* The
real lesson is that the *feedback* improved, not that the model became a better critic.

**Wang et al., *CodeAct* (ICML 2024, arXiv 2402.01030).** 17 LLMs; up to 20% higher
success than JSON/text actions. *(my analysis)* "Up to" means the best case; gains are
largest where tasks need loops or composition of many tools (the phone example is
designed that way). The paper also has to execute arbitrary model code: a real sandbox
is the hidden cost. The new benchmark (M3ToolEval) is by the same authors.

**Xu et al., *ReWOO* (arXiv 2305.18323).** Plan without observations, then execute.
5× token efficiency and +4% accuracy on HotpotQA. *(my analysis)* The token saving comes
from not re-sending the growing history at every step. The weakness is structural: if
step 2's *query* depends on step 1's *content*, a placeholder can carry the value but
the plan can't branch on it. The notebook shows a case where this fails.

**Kim et al., *LLMCompiler* (ICML 2024, arXiv 2312.04511).** Planner + task-fetching
unit + parallel executor; up to 3.7× latency, 6.7× cost, ~9% accuracy vs ReAct.
*(my analysis)* All "up to". Latency gain is bounded by the DAG's width (Amdahl's
law). Native parallel tool calling in today's APIs gets much of this for free, as the
lecture says.

**Shao et al., *STORM* (NAACL 2024, arXiv 2402.14207).** Perspective-guided simulated
conversations, then outline, then article. +25% "organized", +10% "broad coverage" vs
an outline-driven RAG baseline. *(my analysis)* Evaluated partly with LLM-graded rubrics
and editor feedback; the editors also flagged source bias transfer and
over-association of unrelated facts. Good example of composition, weak as evidence that
each component is necessary (ablations are limited).

**Saad-Falcon et al., *Archon* (arXiv 2409.15254).** Search over inference-time
techniques; average +15.1% over o1, GPT-4o, Claude 3.5 Sonnet. *(my analysis)* The
comparison is **not compute-matched**: Archon spends many calls across several models
against single-call baselines. "Beats o1 past a token budget" is the honest way to say
it, and the lecture does say it that way. Also, the search is tuned on the benchmarks it
is then reported on, so expect some overfitting.

**Lindenbauer et al., *The Complexity Trap* (arXiv 2508.21433).** Masking old
observations halves cost vs the raw agent and matches (sometimes slightly exceeds)
LLM summarisation; a hybrid saves another 7–11%. *(my analysis)* The study is SWE-agent
on **SWE-bench Verified** with five model configurations, plus "initial evidence" on
OpenHands. The lecture described it as covering "coding and math and all these things";
the abstract supports coding only. Don't generalise to chat or research agents, where
old observations may matter more.

**LangChain, *Context Engineering for Agents* (blog).** The write/select/compress/isolate
taxonomy. Useful vocabulary; no evaluation.

## 6. Critical review *(my analysis)*

1. **Patterns are presented without costs.** Each workflow pattern adds calls. The
   lecture says chaining trades latency for accuracy, but none of the patterns comes
   with a rule for *when the accuracy gain exceeds the cost*. Notebook Problem 1
   compute this for voting, evaluator–optimizer and routing.
2. **Voting needs independence.** Majority voting over samples from one model at one
   temperature has correlated errors. If the model is confidently wrong, voting makes it
   more confidently wrong. The lecture doesn't mention this.
3. **"Reflexion works because of external feedback"** is right but incomplete: the
   *quality* of feedback is what matters, and in one benchmark it was the gold label.
4. **Planning patterns "superseded by code generation"** is an opinion. Code is more
   flexible, but it also has the same weakness as ReWOO: a script written before seeing
   observations can't change strategy mid-run unless the agent loops.
5. **Observation masking evidence is narrow** (one benchmark family). And the cost
   metric hides a failure mode: after masking, an agent may re-read the same file, which
   the notebook shows can eat the savings.
6. **"Best models need simple harnesses"** was offered without data. It may be true for
   coding with frontier models; it is a hypothesis, and Lecture 5's "harness tax" blog
   was the only evidence pointed to.
7. **Pi's "no safeguards" deserves stronger warning.** Running an agent with full
   process permissions is fine in a disposable container and reckless on a laptop with
   credentials. Lecture 17 (safety) is where this belongs.
8. **Minor:** the CRITIC slide's citation is the Huang et al. paper (see §5).

## 7. Self-check questions

1. Where does control flow live in a workflow vs an agent? Give one task suited to each.
2. Name the two conditions for evaluator–optimizer to help. Give a task that fails one.
3. Why does ReAct use more tokens than ReWOO on a 5-step task? Write the token sum.
4. Give a task where ReWOO's up-front plan fails but ReAct succeeds.
5. What did Huang et al. find, and what is the difference between intrinsic and
   extrinsic self-correction?
6. Why is masking observations every turn bad for the KV cache, and what is the fix?
7. What is the difference between a skill and a tool?
8. List Pi's default tools and two things it deliberately lacks. What risk does that create?
9. Which context patterns does an event log make easier, and why?
