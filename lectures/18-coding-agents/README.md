# Lecture 18 — Coding agents: from program synthesis to SWE-agent and beyond

| | |
|---|---|
| Date | Mon Nov 30, 2026 |
| Lecturer | John Yang (YouTube title says "Lecture 15") |
| Slides | [lecture18.pdf](https://web.stanford.edu/class/cs329z/slides/lecture18.pdf) |
| Video | [youtu.be/kx6314HoVPI](https://youtu.be/kx6314HoVPI) |
| Readings | Yang et al., *SWE-agent* (2405.15793) · Wang et al., *OpenHands* (2407.16741) · Anthropic, *Claude Code best practices* · Anthropic, *Effective harnesses for long-running agents* |

> **Source note.** Slides + full auto-captions (`[mm]`). *(my analysis)* marks my commentary.
> **Coverage gaps:** neither Anthropic reading (Claude Code best practices; effective
> harnesses for long-running agents) is discussed. The only Claude Code content is a
> remark that its leaked source shows a simple ReAct loop [70m]. **Unverifiable /
> inconsistent claims said aloud:** "SWE-bench went from 2% to … 98% as of the Opus 5.5
> model card" [72m] (no slide; I can't check it, and it conflicts with the lecture's own
> statements that labs stopped reporting Verified); "people stopped using SWE-bench
> Verified as of like 2025" [42m] vs "between 2023 and 2026 when it was used" [60m];
> "Terminal-Bench 4 / 2.1 / 4.0" [74m–76m] — lecture 10 materials discuss 2.0, so the
> versions mentioned here are unconfirmed. **Slide vs aloud:** slide 60 says removing
> errant actions from history "seemed to help"; aloud it was "arguments to both" [52m].
> **Author's own work:** InterCode, SWE-bench, SWE-agent, mini-SWE-agent, ProgramBench,
> SWE-sweep are by the lecturer or colleagues.

---

## 1. Simple introduction

A **coding agent** is the ReAct loop (think → act → observe) where the environment is a
terminal: the model writes bash, sees stdout/stderr, and repeats. That simple definition
hides a 60-year story told in this lecture:

1. **Program synthesis** (1960s–2010s): generate programs from formal specs (deductive) or
   input/output examples (inductive).
2. **Neural code models** (2010s–2020): code embeddings, NL→Bash, fill-in-the-middle,
   graded by text similarity (CodeBLEU).
3. **Execution-based evaluation** (2021): HumanEval grades by running tests; pass@k.
4. **Interaction** (2023): InterCode puts the model in a terminal loop.
5. **Realistic tasks** (2023): SWE-bench — real GitHub issues on whole repos.
6. **Harnesses** (2024): SWE-agent's agent–computer interface lifts 1.31% → 12.47%.
7. **Simplicity again** (2025–26): models absorb the harness; ~100-line bash-only
   mini-SWE-agent is enough. New evals target artifacts, ML research, proactivity.

The thesis: **agents, data and evaluation co-evolve** — each new benchmark exposes a
weakness, harnesses patch it, training absorbs the patch, and the benchmark saturates.

## 2. What the lecture covers

**Definition [02m–08m].** Coding agent = ReAct instantiated for the terminal; tasks range
from fixing issues to writing a codebase from scratch (ProgramBench trajectory shown).

**History of "machines that code" [06m–20m].** Compilers as early abstraction; deductive
vs inductive synthesis (programming by example, genetic programming); "naturalness of
software" (2010s); code2vec, NL2Bash (seq2seq, graded by fuzzy text match), code
retrieval with encoders, fill-in-the-middle (Fried et al.), CodeBLEU.

**Evaluation part 1: three observations [20m–42m].**
1. *Similarity ≠ correctness*: a factorial that looks like the reference but misses an
   edge case scores high on CodeBLEU [22m]. Digression: models "coding like a human" vs
   solving the task — RL that punishes surfaced errors can produce excessive try/except
   [24m]. HumanEval (Chen et al. 2021) brings execution and pass@k [24m–28m].
2. *Coding is interactive*: InterCode adds a terminal to MBPP/HumanEval/NL2Bash/BIRD-SQL
   [28m–36m]. Q&A on process vs outcome rewards: outcome rewards dominate; process
   rewards get hacked (reward per doc line → paragraphs) [30m–34m]. InterCode's "try
   again" condition told the model it was wrong — the lecturer flags that as information
   leakage [34m]. Turn-budget curves as an early test-time-compute chart [36m].
3. *Problems should be realistic*: SWE-bench; naturally occurring issue–PR pairs scale
   [38m–42m]. Early agents spent "90%" of turns wandering the repo — localisation
   became a sub-problem [40m].

**Agents/harnesses [42m–74m].**
- 2024 = birth of coding harnesses; 2025 = harnesses improving themselves (Darwin Gödel
  Machine, Meta-Harness); RSI framed as coding agents improving harness → post-training
  → pre-training [42m–46m].
- SWE-bench's RAG baseline (BM25 + patch generation) [46m].
- SWE-agent interventions: say "(no output)" instead of an empty observation (the GPT-3.5
  "user must be upset" anecdote) [46m–48m]; replace `sed` with a line-range edit tool;
  models confused about inclusive/exclusive bounds, so add a linter that **blocks** edits
  that would introduce syntax errors (one trajectory repeated the same bad brace 17
  times) [48m–52m]; history management for failed actions [52m]; file viewer with a
  "Goldilocks" window size [54m]. Ablations run 5× on a 300-task subset [56m–58m].
- Trajectory analysis: first actions are usually search or creating a reproduction
  script [58m–60m].
- Workflow vs agent systems: AutoCodeRover (constrained search), OpenHands (broad
  tooling; coding agents as general agents; SWE-bench Multimodal), Agentless
  (localise → repair → validate, cheap and competitive), SWE-Search and CodeMonkeys
  (sample many, select) [60m–66m]. Slide: by mid-2025 essentially all systems are
  agent-based.
- Return to simplicity: labs post-train on many harnesses so the model "consumes the
  harness"; Claude Code's loop is simple; mini-SWE-agent (~100 lines, bash only);
  live-SWE-agent writes its own tools [66m–72m].

**Evaluation part 2 [74m–82m].** Model-card eval timelines; SWE-bench descendants
(languages, multimodal, live/contamination-free); Terminal-Bench as a versioned,
hand-curated "task potpourri" (v1 ~60% SWE tasks; later versions about building large
artifacts); MLE-bench, PaperBench, PostTrainBench; Commit0 → NL2Repo → ProgramBench
(from-scratch codebases); CyBench/CyberGym (competitive evals saturate slower);
SWE-sweep/SWEeper-bench (proactively find the bug without an issue).

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Coding agent | ReAct with bash actions and terminal observations | "Terminal" hides big differences in tools, sandbox, and network access |
| Execution-based eval | Grade by running tests | Only as good as the tests (lectures 13, 16) |
| pass@k | P(at least one of k samples passes) | Rewards diversity, not reliability; use pass^k for agents |
| ACI / harness | Tools, observation formatting, history management | Scores are (model, harness) pairs, not model scores |
| Linter-guarded edit | Reject edits that break syntax | Catches syntax errors only; off-by-one edits that still parse slip through |
| Workflow vs agent | Fixed pipeline vs model-chosen steps | Workflows are cheaper and more predictable; "agents won" is about frontier models, not small/cheap ones |
| Best-of-n + selector | Sample many, pick one | Gains capped by selector accuracy, and cost scales with n |
| Model consumes harness | Post-train on many harnesses → simple harness suffices | Hard to verify from outside; harness still matters for cost, safety, long tasks |

## 4. Research areas

1. **Benchmarks beyond issue fixing**: from-scratch repos (Commit0, NL2Repo,
   ProgramBench), artifacts, ML research (MLE-bench, PaperBench, PostTrainBench),
   security (CyBench), proactivity (SWE-sweep).
2. **Harness design and self-improving harnesses**: ACI ablations, live-SWE-agent,
   Meta-Harness, Darwin Gödel Machine.
3. **Test-time compute for code**: sampling + selection (CodeMonkeys), tree search
   (SWE-Search), verifier quality.
4. **Training on agent trajectories**: SWE-Gym, SWE-smith, RL on SWE tasks (lectures 11–12).
5. **Trajectory analysis and monitoring at scale** [58m].
6. **Contamination-resistant evaluation**: live benchmarks with fresh monthly tasks.

## 5. Paper analysis *(my analysis)*

**SWE-agent (Yang, Jimenez, Wettig, Lieret, Yao, Narasimhan, Press; NeurIPS 2024;
2405.15793).** Claim: LM agents are a new kind of user and benefit from purpose-built
interfaces (ACI); pass@1 12.5% on SWE-bench and 87.7% on HumanEvalFix. *Strong:* careful
ablations of individual interface choices; the insight that observation formatting and
guardrails matter as much as tools. *Weak:* ablations on a subset and mostly with GPT-4
Turbo, so the "Goldilocks" settings were model-specific — the lecture itself says later
models made most of them unnecessary. The paper's central thesis ("LMs need custom
interfaces") is partly undercut by its own successor (mini-SWE-agent). That's a healthy
correction, but students should note that ACI findings have a short shelf life.

**OpenHands (Wang et al.; ICLR 2025; 2407.16741).** An open platform (sandboxed runtime,
multi-agent delegation, browsing, 15 benchmarks). *Strong:* infrastructure that made
reproducible agent research feasible; community scale (2.1K+ contributions per
abstract). *Weak:* a platform paper — evaluation breadth is wide but shallow per
benchmark; "generalist agent" claims rest on running the same scaffold across many
benchmarks, not on controlled comparisons with specialised systems.

**Anthropic readings (not covered).** *Claude Code best practices* and *Effective
harnesses for long-running agents* are practitioner guides (context files, planning,
verification, progress files across sessions). I could not re-fetch them from this
environment, so I don't summarise their content. Their omission matters: the lecture's
"harnesses are simple now" message is about the *inner loop*; the long-running harness
reading is about the *outer* scaffolding (state across context windows, incremental
progress, testing), which is where harness work moved, not where it disappeared.

## 6. Critical review *(my analysis)*

1. **"Harnesses don't matter anymore" is overstated.** Evidence offered: Claude Code's
   loop is simple; mini-SWE-agent is 100 lines; labs train on many harnesses. But the
   leaderboard and long-horizon tasks still show big harness effects (context
   compaction, sub-agents, verification steps). Simple *inner loop* ≠ simple *system*.
2. **Unverified headline numbers.** "98% on SWE-bench" from a model card is not on a
   slide and can't be checked here; given lecture 16's discussion of flawed tests,
   98% on SWE-bench would itself be suspicious (it would imply passing tasks with broken
   tests). Treat it as a speaking slip until sourced.
3. **History told through the lecturer's lab.** InterCode → SWE-bench → SWE-agent →
   mini-SWE-agent is one lineage among several (e.g. Aider, Copilot Workspace, Devin,
   AlphaCode-style sampling). Fine for a lecture, but not the whole field.
4. **Workflow vs agent framing hides cost.** Agentless was competitive "at a fraction of
   the cost" (slide 68). The lecture's conclusion that agents won is about frontier
   capability; for cost-constrained or small-model settings, workflows remain rational.
5. **Process vs outcome rewards** [30m–34m]: the "reward per doc line" example is a straw
   man of process rewards; well-designed process supervision (e.g. judge-graded steps)
   has its own literature. The broader point — outcome rewards dominate in coding — is fair.

**Suggestions:** run Problems 2–4 of the notebook; they make the harness and selection
arguments quantitative. Then read the Anthropic long-running-harness post to see where
harness complexity went.

## 7. Self-check questions

1. Why is CodeBLEU a poor reward for RL on code? Give an example.
2. What information leak did InterCode's "try again" condition have?
3. Why did SWE-agent add a linter to its edit tool, and what errors can't a linter catch?
4. If an agent solves a task in 1 of 100 samples, what limits best-of-100's real gain?
5. What does "the model consumes the harness" mean, and how would you test it?
