# Lecture 15 — LLM-as-Judge & Evaluation Infrastructure

| | |
|---|---|
| Date | Wed Nov 11, 2026 |
| Lecturer | John Yang (YouTube title says "Lecture 13") |
| Slides | [lecture15.pdf](https://web.stanford.edu/class/cs329z/slides/lecture15.pdf) |
| Video | [youtu.be/J61-q-mk9y0](https://youtu.be/J61-q-mk9y0) |
| Readings | Grace et al., *Demystifying Evals for AI Agents* (Anthropic blog, 2026) · Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2306.05685) · Ryan et al., *AutoMetrics* (2512.17267) · additional: Zhu et al., *AutoLibra* (2505.02820) |

> **Source note.** Slides + full captions (`[mm]`). *(my analysis)* marks my commentary.
> The course site promises "harness design and Anthropic's 8-step roadmap"; neither is
> covered in the lecture or slides I have, and I could not fetch the Anthropic blog from
> here, so I don't summarise it. AutoLibra (additional reading) isn't mentioned. **Slide
> errors:** slides 73–74 (titled "LLMs Are Not Fair Evaluators") repeat the Agent-as-a-Judge
> method/findings text; slide 86 labels pass^k as "pass@k"; slide 85 dates HumanEval to
> 2023 (the paper is 2021).

---

## 1. Simple introduction

A benchmark's verifier decides what "correct" means. This lecture zooms in on verifiers:

- **Code graders** (string match, unit tests, DB-state checks): cheap, fast, reliable,
  but **prescriptive** (must match an interface), **static** (don't evolve) and
  **reductive** (anything untested passes).
- **Human graders** (experts, crowds, pairwise votes, live use): high fidelity, but
  expensive, slow, disagree with each other and can't be re-run.
- **LM judges** (reference-based, rubric scoring, pairwise, assertions): scale like code,
  judge like humans, and **inherit problems of both**: non-determinism, biases (position,
  length, self-preference) and the need for calibration against humans.

In practice you **combine** them: code where possible, LM where necessary, humans
judiciously to spot-check the LM (slide 23). Finally, agents are non-deterministic, so
**how you aggregate multiple runs** (average, pass@k, pass^k) changes what a score means.

## 2. What the lecture covers

**Motivation** `[04m–14m]`: unit tests fit BrowseComp/SWE-bench/τ-bench, but many tasks
have 2+ valid answers, matter in process or quality, or deserve partial credit. Graders
have **false negatives** (Claude Opus 4.5 found a better τ²-bench solution than the
grader accepted) and **false positives** (SWE-bench patches that pass F2P tests but fail
unregistered P2P tests).

**Grader types** `[14m–30m]`: the cost/speed/reliability/flexibility table; ProgramBench
example of moving verification "one level of abstraction up" (test the compiled
executable's behaviour, not the function signatures). Tests are like "fossil fuel": once
saturated they give no signal. GDPval (occupational experts, 44 occupations) and Co-Gym
(real users rating a collaboration) as human-grading designs. Tug of war: making a task
unit-testable makes the problem statement prescriptive.

**LM-as-a-judge, three phases** `[30m–70m]`:
1. *Replace NLP metrics*: G-Eval (criteria → CoT → probability-weighted 1–5 score; 0.514
   Spearman on summarisation; may favour LLM text), GPTScore (19 LMs, 22 aspects, 37
   datasets), Chiang & Lee (LLMs rank like expert English teachers, stable, but more
   lenient on unnatural text).
2. *Human preferences*: Christiano et al. 2017 → *Learning to summarize from human feedback*
   (reward model from comparisons, then RL) → InstructGPT (1.3B preferred over 175B GPT-3) →
   MT-Bench/Chatbot Arena (GPT-4 agrees with humans >80%, same as human–human; position,
   verbosity, self-enhancement biases) → Prometheus (open 13B judge with rubrics; 0.897
   Pearson vs GPT-4's 0.882 on 45 custom rubrics).
3. *Human actions*: WebVoyager (GPT-4V judges screenshots; 85.3% agreement, κ=0.70, per-site
   gaps of 10+ points), Pan et al. (VLM evaluators 74.4–92.9% agreement with oracles; used
   as reward, +29% relative on WebArena), Agent-as-a-Judge (DevAI: 55 tasks, 365 requirements;
   ~90% expert agreement vs ~70% for LLM-as-a-judge at ~97% less cost than three experts).

**Biases and validation** `[70m–75m]`: position bias (Wang et al.), length bias and
Length-Controlled AlpacaEval (regression to the counterfactual "equal length"; Spearman with
Arena 0.94 → 0.98), AutoMetrics (Michael's paper: candidates from 48 MetricBank metrics +
generated LLM criteria, regression on <100 human labels; +33.4% Kendall over LLM-as-a-judge).
Key line (slide 82): these biases **lean the same way every time**, so more samples don't
cancel them.

**Non-determinism** `[75m–80m]`: average vs pass@k (at least one of k succeeds; HumanEval's
unbiased estimator) vs pass^k (all k succeed; τ-bench). Two agents with the same average can
have very different pass@2 and pass^2. Use pass@k when a checker can pick the winner (coding
with tests, search), pass^k when every attempt reaches a user or changes the world. **Always
report k and the number of trials n.**

### Things only said aloud
- `[08m]` The SWE-bench false-positive example was attributed aloud to "The SWE-bench
  Illusion"; the slide cites Wang 2025. The Illusion paper (Lecture 11) is about
  memorisation, so trust the slide.
- `[18m]` "Unit tests are like fossil fuel": once a model passes them they stop giving
  signal for both RL and benchmarking.
- `[26m]` You might not even get consistency from the **same** human grader on different days.
- `[46m]` The RLHF lineage was described as "very similar to the TRPO stuff"; InstructGPT
  and Stiennon et al. used PPO.
- `[58m]` No paper the lecturer knows clearly shows pointwise or pairwise judging is better.
- `[68m]` Models are "actually not particularly good out of the box" at judging whether a
  trajectory succeeded.

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Prescriptive / static / reductive | Weaknesses of code graders | Reductive = silent false positives |
| Pointwise vs pairwise | Score one vs compare two | Pairwise has position bias; pointwise drifts in scale |
| Reference-based judging | Judge compares to a gold answer | Penalises valid alternatives |
| Position bias | Prefers first (or second) answer | Fix: swap and require consistency |
| Verbosity bias | Prefers longer answers | Fix: length control or explicit rubric |
| Self-preference | Prefers own model family's outputs | Use a different family as judge |
| Agreement / κ | Judge vs human match | Raw agreement inflated by class imbalance |
| pass@k | ≥1 of k succeed | Grows with k; hides cost of retries |
| pass^k | All k succeed | Shrinks with k; hides near-misses and infra flakes |

## 4. Research areas and open problems

- **Judge calibration** with few labels (AutoMetrics), and tracking drift when the judge
  model is updated.
- **Agentic judges** for artefacts and workspaces; what evidence to give the judge
  (screenshots, logs, trajectory).
- **Bias removal**: position, length, self-preference; counterfactual/regression debiasing.
- **Reward models for RL** from judges; reward hacking of judges (Lecture 14 Problem 3).
- **Metric induction** from open-ended feedback (AutoLibra).
- **Reliability metrics**: pass^k, variance decomposition, infra-failure accounting.

## 5. Paper analysis

*(my analysis throughout)*

**MT-Bench / Chatbot Arena (2306.05685)** — the anchor paper. ">80% agreement, same as
humans" is about agreement on pairwise preferences *excluding or including ties* depending
on setup; agreement percentages depend heavily on the share of easy pairs. The paper
names the three biases and proposes mitigations (swap positions, few-shot, CoT, reference
answers). Notebook Problems 2 and 4.

**G-Eval (2303.16634) / GPTScore (2302.04166) / Chiang & Lee (2305.01937)** — show LLM
judges beat n-gram metrics on correlation with humans. 0.514 Spearman is better than ROUGE
but far from a replacement for humans on a per-example basis. G-Eval's own warning that it
may prefer LLM-written text is the seed of self-preference bias.

**Stiennon et al. (2009.01325) / InstructGPT** — the reward-model recipe. Their reward
models were evaluated as judges *and* used for RL, which is the slide-37 point: the same
preference judge can score (eval) or reward (training). That dual use is also why judge
biases become model behaviours (verbosity).

**Prometheus (2310.08491)** — open-source judge trained on GPT-4 feedback; matches GPT-4
on custom rubrics *when given a reference answer and rubric*. It's distilled from GPT-4, so
it can inherit GPT-4's biases; matching GPT-4 is not the same as matching humans.

**WebVoyager (2401.13919) / Pan et al. (2404.06474)** — VLM judges of web trajectories.
Overall agreement is high, but per-site gaps of 10+ points mean the judge is not uniformly
reliable; any benchmark using it should report per-slice judge agreement.

**Agent-as-a-Judge (2410.10934)** — letting the judge explore the workspace raises
agreement from ~70% to ~90% on DevAI. DevAI is the authors' own 55-task benchmark with
hierarchical requirements designed to be checkable, which favours a requirement-checking
agent judge.

**Length-Controlled AlpacaEval (2404.04475)** — a GLM predicts the judge's preference from
model identity, instruction difficulty and length difference, then sets length difference
to zero. Elegant, but it only removes the bias you model; other stylistic exploits remain.
Notebook Problem 3.

**AutoMetrics (2512.17267)** — retrieve candidate metrics from a 48-metric bank plus
generated LLM-judge criteria, then fit a regression on <100 human labels. With many
candidates and few labels, **selection overfitting** is the main risk; the paper's
cross-validation matters more than the headline +33.4%. The lecturer's co-instructor is
the first author. Notebook Problem 5.

**AutoLibra (2505.02820)** (additional, not discussed) — turns open-ended human feedback
("don't click a disabled button again") into fine-grained behaviour metrics by grounding
feedback in trajectories and clustering. Complements AutoMetrics: one induces *what* to
measure, the other *how to weight* it.

## 6. Critical review *(my analysis)*

1. **"Validated against humans" is doing a lot of work.** Agreement numbers depend on
   which humans, which items, tie handling and class balance. Ask for Cohen's κ and per-slice
   agreement, not a single percentage (Problem 4).
2. **Biases that "lean the same way"** (slide 82) are the key insight, and imply that a judge
   used as an RL reward will be **actively exploited**, not just noisy. The lecture covers
   judges for evaluation more than the consequences of training against them.
3. **Combining graders** is presented as a recipe but without error analysis: "all must pass"
   multiplies false negatives; "weighted" can let a lenient judge override failing tests.
   Problem 6 makes the trade-off explicit.
4. **pass^k and infrastructure.** pass^k punishes infra flakes as hard as agent errors (the
   slide notes "potential infra failings"). Report infra failure rates separately or re-run
   infra errors before computing pass^k.
5. **Missing: judge versioning.** A judge model update silently changes every score that
   depends on it. Pin the judge model and prompt, as you would a test suite.

## 7. Self-check questions

1. Name the three weaknesses of code-based graders with an example of each.
2. Give one reason human grading is hard to reproduce, even with the same grader.
3. What is the difference between reference-based, rubric, pairwise and assertion judging?
4. How does G-Eval turn a 1–5 rating into a continuous score?
5. Describe the reward-model recipe from *Learning to summarize from human feedback*.
6. How do you detect and mitigate position bias?
7. What does length-controlled AlpacaEval estimate, counterfactually?
8. Define pass@k and pass^k and give their unbiased estimators from n trials with c passes.
9. Two agents average 50%. Construct per-task outcomes where one has much higher pass@2 and
   the other much higher pass^2.
10. When would you use "all must pass" vs "weighted" combination of graders?
