# Lecture 5 — Frameworks & Agent Design (DSPy, LangGraph, harnesses, orchestration)

| | |
|---|---|
| Date | Wed Oct 7, 2026 |
| Lecturer | Michael Ryan (live-coded) |
| Slides | [lecture05.pdf](https://web.stanford.edu/class/cs329z/slides/lecture05.pdf) (132 slides; many are demo backups) |
| Video | [youtu.be/q0Q-Hy8TTps](https://youtu.be/q0Q-Hy8TTps) |
| Code | [github.com/cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) (notebook, ≈$1 of OpenRouter credit) |
| Readings | Khattab et al. *DSPy* (ICLR 2024) · LangGraph overview (docs) · Arena.ai *Coding Agents' Harness Tax* (blog) |

> **Source note.** Slides + full YouTube captions + readings. Most of the lecture is a
> live demo, so the transcript carries much more than the slides. `[mm]` = minute in the
> video. *(my analysis)* marks my commentary. Michael discloses he worked on DSPy's
> optimizers. `[08m]`

---

## 1. Simple introduction

Frameworks are to agents what PyTorch is to backprop: they hide plumbing so you can
focus on the system. The lecture places them on an **agency spectrum**: *models* (one
call) → *workflows / compound systems* (your code holds the control flow) → *agents* (the
model holds the control flow). There are tools at each level, plus tools for
**reliability** (durable execution, e.g. Temporal) and **observability** (tracing, e.g.
MLflow, LangSmith, Langfuse).

The real message is about engineering: **building** an agent needs only a system;
**engineering** one needs the three pillars **system + data + evaluation/metric**, and a
build → run → evaluate → improve loop.

## 2. What the lecture covers

1. **Three pillars** `[02m]`: data (training data, rollouts, demos, feedback), system (model,
   compound system, agent), evaluation + metric (pass rate, exact match, LLM judge,
   cost/latency).
2. **Framework landscape** `[04m]`: model APIs (OpenAI, Anthropic, LiteLLM) → workflow
   frameworks (DSPy, LangGraph) → agent harnesses → reliability (Temporal) and
   observability (MLflow, LangSmith, Langfuse).
3. **DSPy, live** `[08m]`:
   - **Signatures** ("what"): typed inputs/outputs (`Literal`, `float`, `datetime`,
     `Optional`); the **docstring becomes the instruction**; field names and descriptions
     are the only other guidance the model gets. `[16m]`
   - **Adapters** deterministically render signatures into prompts and parse outputs,
     falling back from chat format to JSON; error if neither parses. `[14m]` `[20m]`
   - **Modules** ("how"): `Predict`, `ChainOfThought` (adds a reasoning field *before* the
     outputs), `BestOfN`; compose into `dspy.Module` with a PyTorch-style `forward()` and
     plain Python control flow. `[20m]` `[24m]`
   - **Optimizers**: 50 synthetic labeled emails (30 train / 20 test), exact-match metric
     on date, start time and duration, with optional **textual feedback** for the
     optimizer; GPT-5.4 Nano scores 100%, Gemma 3 12B 55% → **100% after GEPA rewrote only
     the instruction**. `[26m]`–`[32m]`
   - **Agents**: `dspy.ReAct(signature, tools=...)` in one line; `dspy.RLM` for very long
     inputs (the inbox is a variable the model inspects with code). `[36m]` `[38m]`
4. **LangGraph, live** `[42m]`: shared **state**, **nodes** that read/write state, **edges**
   (some conditional via a routing function), compile and visualise; `create_agent` builds
   a model↔tools loop. Same calendar program rewritten.
5. **Open-source harnesses** `[54m]`: Mini SWE-agent (bash only, linear history, every
   command in a fresh `subprocess.run`), OpenHands (event-sourced history, persistent tmux
   terminal, stuck-detector after 4 identical action/result repeats), Pi (four tools,
   <1k-token system prompt, no permission system, tree-structured history), OpenClaw
   (30-minute heartbeat, long-lived gateway, identity from Markdown files, nightly
   memory consolidation at 3 AM). Harness Tax and **Meta-Harness** (LLM writes its own
   harness). `[58m]`
6. **Orchestration & telemetry** `[62m]`: task horizons are growing (METR plot; note: *human*
   time), so infrastructure must survive failures. Temporal: activities (units that can
   fail) linked into workflows, worker queues, stored execution history, automatic retries
   (demo: emoji step retried three times). Observability UIs show inputs, outputs, tokens,
   latency, eval scores.
7. **Best practices** `[68m]`: keep it simple (a workflow may be enough; with lots of data
   a fine-tuned single model may beat both); make failures observable and recoverable
   (traces, timeouts, retry limits, budgets, feed errors back to the agent; *Shepherd*
   meta-agents); run evals on **your own domain**, not headline benchmarks; know what the
   abstraction hides ("show me the prompt"); dependency risk.

### Things only said aloud

- Observability *surfaces* problems for you; reliability tooling *handles* them
  automatically. Michael admits this taxonomy is his own. `[08m]`
- DSPy and LangGraph appear on agent-engineering job listings. `[06m]`
- **Optimizer cost**: a GEPA run makes hundreds of calls, on the order of a million tokens
  depending on budget; it's a one-off cost. `[32m]`
- **Overfitting**: train/dev/test discipline applies exactly as in ML. `[32m]`
- **Determinism** comes from DSPy's on-disk cache; without it, re-running the optimizer
  gives a different prompt. `[34m]`
- **Weird optimized prompts**: someone's math optimization once produced a Star Trek
  "you are a captain on a Starfleet" prompt that *did* improve accuracy. If your metric is
  hackable, you'll get hacked prompts. `[34m]`
- **DSPy vs LangGraph**: DSPy for Python control flow plus prompt optimization; LangGraph
  for robust, possibly distributed graph orchestration; you can put DSPy modules inside
  LangGraph nodes. LangGraph has no built-in optimizers "to my knowledge". `[50m]` `[52m]`
- **Meta-Harness vs Claude Code is an unfair comparison**: Meta-Harness optimised on
  Terminal-Bench tasks while Claude Code is general-purpose. `[60m]`
- **Using a consumer subscription instead of API keys** in open harnesses may violate
  providers' terms of service. `[62m]`

## 3. Key concepts

| Concept | One-liner |
|---|---|
| Agency spectrum | Where the control flow lives: your code (workflow) or the model (agent) |
| Signature | Declarative I/O contract: field names + types + docstring |
| Adapter | Deterministic signature → prompt → parsed output, with fallbacks |
| Module / `forward()` | Composable, PyTorch-like units with ordinary Python control flow |
| Optimizer | Searches prompts (instructions/demos) or weights against a metric on a train set |
| State graph | LangGraph: shared state, nodes, (conditional) edges |
| Harness | Everything around the LLM except the environment: tools, memory, context, execution |
| Durable execution | Persist history, retry failed activities, resume after crashes |
| Observability | Traces of calls, tools, state, tokens, latency, errors |

## 4. Research areas and open problems

- **Programming models for LM systems**: declarative signatures vs graphs vs free-form agents.
- **Automatic optimization** of prompts and weights for multi-stage programs (Lecture 9).
- **Harness design and meta-harnesses**: can agents design their own scaffolds without
  overfitting to a benchmark?
- **Agent reliability engineering**: durable execution, checkpoints, rollback, stuck
  detection, meta-agent supervision (Shepherd).
- **Observability for non-deterministic systems**: what to log, how to search millions of
  traces, privacy of logged data.

## 5. Paper and reading analysis

### Khattab et al., *DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines* (ICLR 2024)
- **Idea.** Treat LM pipelines as programs of *declarative modules* (signatures) with
  learnable parameters (demonstrations, instructions, weights). A **compiler**
  (teleprompter/optimizer) bootstraps demonstrations from the program's own successful
  traces and selects what maximizes a user metric.
- **Results (from the abstract).** Compiled programs let GPT-3.5 and Llama-2-13B-chat
  outperform standard few-shot prompting "generally by over 25% and 65%" and
  expert-written demonstration pipelines "by up to 5–46% and 16–40%" on math word problems
  (GSM8K) and multi-hop QA (HotPotQA); small models like T5-770M become competitive with
  proprietary-model pipelines.
- **Critique *(my analysis)*.** Baselines are hand-written 2023 prompts; with modern
  instruction-following models the gap from "compiling" shrinks for simple tasks (the
  lecture's own demo shows GPT-5.4 Nano at 100% with a one-line docstring). DSPy's lasting
  value is engineering discipline: separating *what* (signature) from *how* (module) from
  *tuning* (optimizer + metric), which makes model swaps cheap.

### LangGraph overview (LangChain docs)
- **What it is.** A low-level orchestration framework for long-running, stateful agents:
  graphs of nodes over shared state, with **durable execution** (checkpointing),
  **human-in-the-loop** interrupts, short- and long-term memory, streaming, and debugging
  via LangSmith. Inspired by Pregel/Apache Beam; doesn't abstract prompts.
- **Critique *(my analysis)*.** Making control flow an explicit graph is great for review
  and for resuming after failures, but it pushes you toward pre-declared structure; for
  open-ended agents the graph degenerates into "model ↔ tools" and the value is mostly
  checkpointing and human interrupts.

### Arena.ai, *Coding Agents' Harness Tax* (blog)
- **Claim (as presented in Lectures 2 and 5).** On Terminal-Bench, the same model scores
  differently depending on the harness; the minimal 4-tool Pi harness beat the Codex and
  Claude Code harnesses for most models (Claude Fable was the exception).
- **Critique *(my analysis)*.** One benchmark, one task family, and harness-model
  co-design effects (a vendor's model is tuned to its own harness) are confounded. The
  defensible takeaway: **the harness is a first-class variable; measure it**.

### Also cited
Meta-Harness (arXiv 2603.28052) · Shepherd meta-agents (arXiv 2605.10913) · GEPA
(Lecture 9) · Recursive Language Models · Hamel Husain *"Fuck You, Show Me The Prompt"*
(blog) · METR task-horizon measurements.

## 6. Critical review *(my analysis)*

- **The 55% → 100% optimizer result is on 20 synthetic test emails.** With n=20, a 100%
  score has a 95% confidence interval of roughly 83–100%, and the emails were generated
  synthetically (likely by an LLM), so the test set may be easier and more uniform than
  real inboxes. It's a fine demo, not evidence of generalisation.
- **"Deterministic" optimization via cache is reproducibility, not determinism.** Anyone
  without your cache gets a different prompt. Pin the optimized program (save it) and
  version it like model weights.
- **The docstring-as-system-prompt design** blurs documentation and behaviour; a harmless
  doc edit changes the program. An audience member raised this and it was acknowledged.
  Treat docstrings in DSPy signatures as code under review.
- **"LangGraph has no optimizers."** The LangChain ecosystem does have prompt-optimization
  utilities (e.g. in the LangMem SDK), though not built into LangGraph itself. Don't take
  "framework X can't optimize" as a reason to pick framework Y without checking.
- **Framework choice is presented by preference.** A stronger decision rule: pick based on
  (a) whether you need *optimization* against a metric, (b) whether you need *durable,
  resumable, human-interruptible* execution, (c) team familiarity. You may need both.
- **The harness overview is descriptive, not comparative.** No numbers compare Mini
  SWE-agent's stateless `subprocess.run` against OpenHands' persistent terminal on the same
  model. That's exactly the kind of ablation HW1 should push you to run.

## 7. Self-check questions

1. Where does control flow live in a workflow vs an agent? Give one example of each.
2. What three things does a DSPy signature communicate to the model?
3. Why does `ChainOfThought` put the reasoning field *before* the outputs?
4. In LangGraph, how is a conditional edge implemented?
5. Compare Mini SWE-agent and OpenHands on (a) history, (b) shell state. What does each
   choice buy you?
6. What's the difference between observability and durable execution?
7. Why should a project's eval be domain-specific rather than SWE-bench?

See [`solved_problems.ipynb`](solved_problems.ipynb) and [`exercises.md`](exercises.md).
