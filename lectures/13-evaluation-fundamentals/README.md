# Lecture 13 — Evaluation Fundamentals & Benchmark Design

| | |
|---|---|
| Date | Wed Nov 4, 2026 |
| Lecturer | John Yang (YouTube title says "Lecture 12") |
| Slides | [lecture13.pdf](https://web.stanford.edu/class/cs329z/slides/lecture13.pdf) |
| Video | [youtu.be/_iVIugwpiUI](https://youtu.be/_iVIugwpiUI) |
| Readings | Zhu et al., *Establishing Best Practices for Building Rigorous Agentic Benchmarks* (ABC, 2507.02825) · additional: Press, *How to Build Good Language Modeling Benchmarks* (blog, 2024) · Polo et al., *tinyBenchmarks* (2402.14992) |

> **Source note.** Slides + full captions (`[mm]`). *(my analysis)* marks my commentary.
> **Coverage gaps:** the last section ("What makes a score trustworthy?": fair,
> reproducible, transparent, honest) is on the slides but was **not presented** (the
> lecture ran over at `[80m]`). None of the three readings is discussed aloud. I cover all
> of them below because the slides' checklists and the ABC paper are the most practical
> material for this topic. I could not fetch Press's blog from this environment; I
> summarise it only by its title's topic and don't attribute claims to it.

---

## 1. Simple introduction

After two lectures on making data, this one asks: **how do we know anything worked?**
A benchmark is a set of prompts/tasks plus a metric. For agents, a benchmark has two parts
(slide 32):

1. **Task formulation**: problem statement (what to do, what to deliver), environment
   (where, with which assets), verification (how it's scored).
2. **Evaluation protocol**: how a system must be run so numbers are comparable: attempts
   per task, termination (turns/time/cost/agent's own decision), model settings, fixed vs
   bring-your-own harness, tools and internet, aggregation and what's reported.

Agent benchmarks differ from exam/chat/safety benchmarks: input is a task + environment,
interaction is many action–observation turns, output is a trajectory and a changed
environment (slide 30).

## 2. What the lecture covers

**History** `[02m–26m]`: next-token loss isn't a task; NLP tasks (SQuAD, NER, WSD) became
benchmarks; T5 unified them as response = LM(prompt); bundles (GLUE/SuperGLUE, MMLU, HELM,
BIG-bench). Then four families: **exam** (MMLU → MMLU-Pro (4 → 10 options) → GPQA → HLE;
also protocol matters: CoT vs direct answer), **chat** (AlpacaEval with an LLM
auto-annotator, Chatbot Arena pairwise votes → Elo), **safety** (HarmBench, AIR-Bench: 5,694
prompts across 314 risk categories; tests *behaviour*, not capability), and **agent**.

**Why benchmarks matter** `[26m–32m]`: measurement, direction, communication. Dark side:
**Goodhart's law** and "benchmaxxing". Example said aloud: a model trained hard on
SWE-bench-like RL wrapping everything in try/except to suppress errors `[32m]`.

**Agent benchmark case studies** `[50m–70m]`: TextWorld → ALFWorld → WebShop (simulated
Amazon, text rendering) → SWE-bench (started as a retrieve-then-edit workflow, became
agentic with SWE-agent/Devin/OpenHands) → WebArena (self-hosted site replicas, outcome
grading) → τ-bench (LLM-simulated user, grades the **final database state**) →
Terminal-Bench (89 hand-authored tasks; inspired the human-expert data-vending industry) →
OSWorld (full OS, tasks that need several apps) → CodeClash (multi-round tournaments, Elo;
the lecturer is an author) → BrowseComp (hard to find, easy to verify) → VendingBench
(net worth over simulated days) → AIRS-bench (20 ML research tasks vs human SOTA).

**Verification taxonomy** `[42m]`: binary vs continuous (SWE-fficiency: speed-up as a
fraction of the expert's), static vs relative (Elo/competition).

**What makes a benchmark good** `[70m–80m]`: challenging, natural, discriminative, easy to
run (one script; SWE-bench was unpopular for months because verification was slow, said
aloud), easy to verify, interpretable (trajectory viewers), durable (resists contamination
and gaming: private splits like SWE-bench Pro, fresh human-written tasks like DeepSWE,
live indices like SWE-rebench/SWE-bench Live/LiveCodeBench). Lifecycle: propose → adapt →
saturate → replace. There is **a tension** between properties (e.g. challenging vs natural:
squashing 200 issues into one task is harder, not more realistic).

**What makes a score trustworthy** (slides only): **fair** (match the protocol or say how
you deviated), **reproducible** (pin model snapshot, harness, dataset, image versions),
**transparent** (runs, error bars, cost, excluded tasks; "70% > 67%" may sit inside error
bars and cost 3× more), **honest** (don't tune on test, don't report the luckiest of many
runs as pass@1, ship the system you report). Example: a 2015 ImageNet team disqualified for
too many test submissions.

### Things only said aloud
- `[20m]` Elo "is harder to saturate" because performance is relative to the strongest
  opponent.
- `[38m]` Cost-budgeted protocols are hard to make fair when providers charge very
  different prices per token.
- `[46m]` Fixed vs bring-your-own harness is "ultimately up to the benchmark designer";
  SWE-bench and Terminal-Bench leaderboards allow multiple harnesses, so the same model gets
  different numbers.
- `[50m]` Wall-clock limits interact with infrastructure: if an SFT job inside a task
  waits on a busy cluster, does the agent lose that hour?
- `[74m]` The lecturer's own critique of CodeClash: "why do I care that my model can code
  up a better battle snake?"

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Task formulation | Statement + environment + verifier | Each can be broken independently |
| Evaluation protocol | Settings that must be held constant | Rarely fully reported |
| Binary vs continuous reward | 0/1 vs graded | Continuous scores need calibration across tasks |
| Static vs relative | Fixed answers vs pairwise/Elo | Relative scores depend on the opponent pool |
| Saturation | Scores near ceiling; no headroom | Saturation can also be label noise ceiling |
| Discriminative | Separates systems | Needs items of matched difficulty (IRT) |
| Durability | Resists contamination/gaming | Live sets trade comparability over time |
| Fair / reproducible / transparent / honest | Score trust checklist | Not presented aloud |

## 4. Research areas and open problems

- **Psychometrics for AI evals**: item response theory, item selection, efficient evals
  (tinyBenchmarks), adaptive testing.
- **Relative evaluation at the frontier**: when humans can't write harder tasks,
  competition/Elo (CodeClash, Arena); non-transitivity and pool effects.
- **Benchmark validity audits**: ABC-style checklists; detecting vacuous passes and
  insufficient tests; mutation testing of verifiers.
- **Contamination resistance**: private splits, live indices, canaries.
- **Protocol standardisation**: harness, budgets, cost reporting; cost–accuracy Pareto
  reporting.
- **Behavioural vs capability evals**: safety benchmarks measure refusal policy, where
  "correct" is contested.

## 5. Paper analysis

**ABC: Zhu et al. (2507.02825)** — the assigned reading. Shows many agentic benchmarks
have task-setup or reward-design flaws: SWE-bench Verified uses insufficient test cases;
**τ-bench counts empty responses as successful** (tasks whose goal state equals the initial
state pass for an agent that does nothing). Such issues can mis-estimate performance by up
to 100% in relative terms. ABC is a checklist; on CVE-Bench it cut overestimation by 33%.
*(my analysis)* This is exactly the "null agent" check from Lecture 10, and it's striking
that the lecture praises τ-bench's database-state grading without mentioning this flaw.
Notebook Problem 7.

**tinyBenchmarks: Polo et al. (2402.14992)** — 100 curated examples estimate MMLU
(14K) accuracy reliably, using IRT-based selection and estimation. *(my analysis)*
Works because models are evaluated in the same "population" as the models used to fit the
IRT model; a new model with an unusual skill profile (e.g. an agent with tools) can break
the anchors. Useful for development loops, risky for headline claims. Notebook Problem 3.

**τ-bench (2406.12045)** — LLM-simulated user, domain policies, database-state grading,
and the **pass^k** reliability metric (all k trials succeed). GPT-4o <50% success, pass^8
<25% in retail. *(my analysis)* The user simulator is itself stochastic and can be
the cause of failure; the paper's own pass^k numbers mix agent and simulator variance.

**WebArena (2307.13854)** / **OSWorld (2404.07972, 369 tasks)** — self-hosted realistic
sites and full OS environments with execution-based evaluation. Strength: functional
correctness. Weakness: replicas freeze a 2023 web; OSWorld's 369 tasks give ±5-point CIs.

**MMLU-Pro (2406.01574)** — 10 options, removes trivial/noisy items; accuracy drops 16–33%
vs MMLU; more stable across 24 prompt styles. Good example of "adapt" in the lifecycle.

**Chatbot Arena (2403.04132)** — 240K+ crowdsourced pairwise votes, statistical ranking,
agreement with expert raters. *(my analysis)* Relative ratings are pool-dependent, and the
prompt distribution is whatever users type; both make "Elo is harder to saturate" true but
not the same as "Elo measures capability". Notebook Problem 1.

**Length-controlled AlpacaEval (2404.04475)** — regression to remove length bias from an
LLM auto-annotator. Preview of next lecture's judge biases.

**BrowseComp (2504.12516)** — 1,266 questions, short verifiable answers; explicitly
sidesteps the true user query distribution. Easy-to-verify by design, natural only in part.

**CodeClash (2511.00839)** — LMs compete in multi-round tournaments to improve codebases
toward open-ended objectives. The lecturer's own critique (arenas are games) is fair; the
deeper issue is that Elo depends on which models are in the tournament.

## 6. Critical review *(my analysis)*

1. **The trustworthiness section is the most important and wasn't presented.** Error bars,
   pinned versions, no test-set tuning: these determine whether any number in this course
   means anything. Read slides 64–69 yourself.
2. **No statistics.** The lecture says benchmarks should be discriminative but never says
   how to tell whether a difference is real. With 89–500 tasks, CIs are ±4–10 points
   (Lecture 10 notebook). tinyBenchmarks, an assigned reading, is about exactly this.
3. **"Elo is harder to saturate"** trades saturation for non-comparability: an Elo number
   from 2025 and one from 2026 don't mean the same thing, and ratings can be gamed by
   choosing whom you play (or which prompts you get).
4. **Durability via "human-written, so uncontaminated" (DeepSWE)** has a short half-life,
   as the lecture concedes. Live indices fix contamination but make longitudinal comparison
   harder. Neither is free.
5. **Version numbers:** slide 61 lists "Terminal-Bench 1.0 ⇒ 2.1 ⇒ 4.0" while Lecture 10
   and the paper describe 2.0 with 89 tasks. Check the leaderboard version before citing
   a score.
6. **Behaviour benchmarks** (safety) bake a policy into the metric. The lecture rightly says
   it won't set the boundary, but the score is then only meaningful relative to that
   benchmark's policy.

## 7. Self-check questions

1. Name the three parts of task formulation and five protocol parameters.
2. Why did T5's formulation matter for later benchmarks?
3. Give two reasons MMLU-Pro is harder than MMLU.
4. What does τ-bench grade, and what flaw did ABC find in it?
5. Why might an Elo rating not be comparable across time?
6. What makes a benchmark discriminative, in terms of item difficulty?
7. List the seven "good benchmark" properties and one tension between two of them.
8. What does "honest" reporting forbid? Give two examples.
9. How do private splits and live indices each address contamination, and what does each
   cost?
10. How can 100 items estimate a 14K-item benchmark, and when does that fail?
