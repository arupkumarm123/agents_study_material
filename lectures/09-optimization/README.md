# Lecture 9 — Optimization: Prompts, Weights and Agents as Optimizers

| | |
|---|---|
| Date | Wed Oct 21, 2026 |
| Lecturer | Michael Ryan |
| Slides | [lecture09.pdf](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf) |
| Video | [youtu.be/e_m99aR7_3Q](https://youtu.be/e_m99aR7_3Q) |
| Readings | Agrawal et al. *GEPA* (2025) · Opsahl-Ong et al. *MIPRO* (EMNLP 2024) · Shao et al. *DeepSeekMath* (GRPO, 2024) |

> **Source note.** Slides + full YouTube captions + arXiv abstracts. `[mm]` = minute in
> the video. *(my analysis)* marks my commentary. Michael discloses he led MIPROv2 and
> worked on DSPy's optimizers `[00m, 26m]`; GEPA's first author is a colleague. The last
> section ("which strategy to use") was rushed and questions were skipped `[78m]`.

---

## 1. Simple introduction

Optimization means **specifying what you want through data and an evaluation, then
letting an algorithm improve the system**, instead of only hand-writing prompts.
You need all three pillars from Lecture 5: a **system**, **data**, and a **metric**.

The opening poll makes the case: for PaLM 2-L-IT on math, "Take a deep breath and work
on this problem step-by-step" scored 80.2% vs 71.8% for "Let's think step by step".
Nobody could have guessed that; you find it by evaluating.

Michael's framing of why this still matters with strong models: it's about **last-mile
adaptation**. Your eval encodes intent you forgot to write down (e.g. "dates must be ISO
format", "handle multiple events"), and optimisation pulls that intent into the system.

Three families:

1. **Context optimization**: few-shot selection (ordering, bootstrapped demos) and
   reflective optimization (OPRO, MIPROv2, TextGrad, GEPA).
2. **Weight optimization**: SFT/distillation from a teacher, RL (PPO, GRPO), and
   on-policy distillation.
3. **Agents as optimizers**: Darwin Gödel Machine, Meta-Harness, auto-research loops.

## 2. What the lecture covers

**When to optimize** `[04m–10m]`: you have domain data and evals; examples express
requirements that are hard to write down; the system has many components. Benefits:
reliability, domain adaptation, lower cost/latency (smaller model, shorter prompt),
learning from experience, re-optimising when a new model ships.

**Few-shot optimization** `[10m–22m]`
- *Fantastically Ordered Prompts* (Lu et al.): demo order changes accuracy a lot. Pick an
  order by entropy statistics on a **probing set without labels**: high *global* entropy
  (predicted labels not collapsed to one class) worked best in Michael's reading.
- *STaR*: sample rationale + answer; keep correct ones; for wrong ones give the answer
  as a hint and generate a rationale ("rationalisation"); fine-tune; repeat.
- *DSPy bootstrap random search*: same rejection sampling but **no fine-tuning**: keep
  traces that pass the metric, then randomly try combinations of k demos on a dev set.
  Beat human-written chain-of-thought demos in the DSPy paper.

**Reflective optimization** `[22m–50m]`
- *OPRO*: show the LLM past instructions with their scores; ask for a better one. This is
  where "take a deep breath" came from (PaLM optimising for itself); GPT-4 as optimiser
  found a different prompt that also beat the baseline.
- *MIPROv2* (walked through with iris classification): (1) bootstrap demos; (2) propose
  instructions grounded in a **program summary**, a **data summary**, successful traces,
  and a random **prompting tip** ("include a high-stakes scenario" → "…to save a
  critically endangered species from extinction"); (3) search instruction × demo
  combinations with a Bayesian surrogate (TPE via Optuna) on minibatches, with periodic
  full evaluations. It's a multi-armed bandit; one configuration is returned.
- *TextGrad*: "backpropagate" LLM-written feedback through a pipeline. Michael: the
  PyTorch vocabulary is metaphor; no derivatives are computed.
- *GEPA*: keep a candidate pool; for each dev task, keep the candidates that are
  **Pareto-optimal** (best on some task); sample a parent; either **reflective
  mutation** (run on a minibatch, read the outputs and feedback, rewrite the prompt) or
  **system-aware merge** (combine the best module prompts from two parents); keep the
  child if it improves on the minibatch, then evaluate fully. Example: PAPILLON
  privacy-preserving delegation, where prompts grew with PII-handling rules. Michael: GEPA
  is "still very frequently used today".

**Weight optimization** `[50m–74m]`
- *SFT for agents*: roll out a teacher, (optionally) filter by success, fine-tune a
  student. OpenThoughts-Agent: performance grows with data size; **the best teacher
  isn't always the best for a small student**; teachers not always verified.
  *FireAct*: Llama-2-13B fine-tuned on GPT-4 trajectories (CoT, ReAct, Reflexion
  formats) beat prompted GPT-3.5 (34% vs 31%).
- *RL for agents*: roll out the student, reward success; verifiability is key.
  *PPO*: policy, reference, reward and value models; GAE assigns per-token credit; four
  models in memory, two trained. *GRPO*: sample a **group** per prompt, advantage = the
  reward's z-score within the group; only policy and reference models needed; KL is the
  only per-token term. DeepSeek-R1 pipeline (RL → cold-start SFT → RL → SFT → RL) and a
  GRPO-vs-PPO comparison.
- *On-policy distillation* (Thinking Machines blog): the chess-coach analogy, i.e. get
  feedback on games **you** played. Sample from the student, score each token by the
  teacher's log-probability (reverse KL): dense like SFT, on-policy like RL. Needs teacher
  log-probs (white-box). Qwen3 small models: SFT 55%, RL 67%, on-policy distillation 74%
  on AIME, with fewer GPU hours.

**Agents as optimizers** `[74m–78m]`
- *Darwin Gödel Machine*: an archive of agent versions (commits); select parents in
  proportion to score and inversely to number of children; the agent edits its own
  harness (discovered e.g. compaction, finer file viewing); both self-modification and
  open-ended exploration were needed.
- *Meta-Harness*: an agentic proposer with filesystem access to all prior candidates'
  code, scores and traces; best harness on TerminalBench-2.
- *Auto-research* (popularised by Karpathy): agent edits a repo, runs the experiment,
  keeps the change if the metric improves, else reverts; logs everything. "The metric /
  evals become the most critical part to control."

**Which to use** `[78m–80m]`. BetterTogether: prompts → weights → prompts can beat
either alone. GEPA is more sample-efficient than GRPO; weight optimization is data-hungry
but keeps improving with thousands of examples. Context optimization for API-only
models, frequent re-optimisation, expensive environments. Weight optimization when
prompting fails (small models), to distil a cheaper model, or when prompts bloat.

### Things only said aloud (not on slides)

- Codex reverse-engineered Keynote's file format to convert Michael's slides `[00m]`.
- Why model-written prompts helped in the "fiddling" era: they're closer to the model's
  training distribution (folk intuition, he says, not established) `[26m]`.
- Non-determinism in evals: "the gold standard is to run multiple trials" `[24m]`.
- Nobody monitors whether bootstrapped reasoning is *faithful*; optimisation "could
  reward hack, and in fact does do some weird things sometimes" `[36m]`.
- MIPRO's prompting tips "haven't aged as well" (high-stakes personas) `[32m]`.
- GEPA's candidate pool is bounded by the number of dev tasks because of the Pareto
  filter `[50m]`.
- SFT vs RL: SFT bootstraps the ability to solve tasks at all; RL is needed at the
  frontier because no teacher exists; on-policy learning is easier for small models `[68m]`.
- On-policy distillation and SFT probably converge with enough compute (his intuition) `[74m]`.

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Last-mile adaptation | Fit a general model to your task via evals | Your eval *is* the spec; bugs in it get optimised in |
| Bootstrapped demos | Keep traces that pass the metric | Right answer ≠ right reasoning |
| Random search over demos | Try demo subsets on dev | Selection on a small dev set overfits |
| OPRO | LLM proposes prompts from (prompt, score) history | Scores are noisy; winner's curse |
| MIPROv2 | Grounded proposals + Bayesian search | Minibatch noise; surrogate assumptions |
| GEPA | Reflect + mutate + merge on a Pareto frontier | Prompt length grows; needs good feedback text |
| SFT / hard distillation | Imitate teacher outputs | Off-policy: student never sees its own mistakes |
| PPO | Clipped policy-ratio objective + value model + GAE | Memory and engineering cost |
| GRPO | Group z-score advantages, no value model | No signal when all rewards in a group are equal; std/length biases |
| On-policy distillation | Student samples, teacher scores each token | Needs teacher log-probs and a shared tokenizer |
| Self-improving agents | Agent edits its own harness | Needs a trustworthy, hard-to-game metric |

## 4. Research areas and open problems

- **Eval design as the bottleneck**: optimisers exploit whatever the metric allows;
  robust metrics and held-out checks are open problems (Lectures 13 and 15).
- **Sample efficiency vs ceiling**: prompts adapt with tens of rollouts; weights keep
  improving with thousands. Principled hybrid schedules (BetterTogether) are early.
- **RL objectives for agents**: credit assignment over long trajectories, sparse
  rewards, GRPO's biases (length and difficulty normalisation), multi-turn RL.
- **Distillation**: teacher–student capability gaps, on-policy methods for black-box
  teachers, tokenizer mismatch.
- **Self-improving systems**: open-ended search (DGM), safety of agents that rewrite
  their own code, and avoiding metric gaming.
- **Context bloat**: reflective optimisers keep adding rules; compressing learned
  prompts without losing gains.

## 5. Paper analysis

**Lu et al., *Fantastically Ordered Prompts* (ACL 2022, arXiv 2104.08786).** Order can
swing GPT-3 few-shot results from near-SOTA to chance; good orders don't transfer
between models; entropy on a model-generated probing set gives 13% relative gain.
*(my analysis)* Mostly relevant to base models and classification. Instruction-tuned
models are less order-sensitive, which Michael hints at ("not sure this is strictly
necessary anymore").

**Zelikman et al., *STaR* (NeurIPS 2022, arXiv 2203.14465).** *(my analysis)* Filtering
on the final answer keeps rationales that reach the right answer for the wrong reasons;
on multiple-choice tasks with 4–5 options, lucky guesses pass the filter often.
Rationalisation with the answer as a hint makes this worse.

**Khattab et al., *DSPy* (ICLR 2024, arXiv 2310.03714).** Compile declarative LM
pipelines; bootstrapping beat standard few-shot by >25% (GPT-3.5) and >65%
(llama2-13b-chat). *(my analysis)* Baselines were standard few-shot prompts from 2023;
gains over a well-written modern prompt would be smaller.

**Yang et al., *OPRO* (ICLR 2024, arXiv 2309.03409).** Best prompts beat human prompts by
up to 8% on GSM8K and up to 50% on BBH tasks. *(my analysis)* The 80.2 vs 71.8 poll
numbers are for one model, and the winning prompt was selected on training scores
among many candidates: some of the gap is **selection on noise** (winner's curse). The
lesson "you can't guess, you must measure" holds; the specific phrase is not magic.
Notebook Problem 1 quantifies this.

**Opsahl-Ong et al., *MIPRO* (EMNLP 2024, arXiv 2406.11695).** Beats baseline optimisers
on 5 of 7 programs with Llama-3-8B, by up to 13%. *(my analysis)* Note "5 of 7" and "up
to": on two programs it didn't win. The high-stakes-scenario tip is prompt folklore
that the author now says hasn't aged well.

**Yuksekgonul et al., *TextGrad* (arXiv 2406.07496; Nature 2025).** *(my analysis)* The
autograd analogy is a design metaphor: textual "gradients" have no guarantee of
descent, and long feedback chains through many modules get noisy.

**Agrawal et al., *GEPA* (arXiv 2507.19457).** Beats GRPO by 6% on average (up to 20%)
with up to 35× fewer rollouts; beats MIPROv2 by >10%. *(my analysis)* The GRPO
comparison is at a **fixed small rollout budget** where RL is known to be weak; the
lecture's own "which to use" slide concedes weights keep improving with more data. The
comparison shows sample efficiency, not that prompts beat weights in general. Also,
GEPA needs **rich textual feedback** (error messages, judge rationales); with only a
scalar reward its advantage shrinks.

**Shao et al., *DeepSeekMath* (arXiv 2402.03300).** Introduced GRPO; 51.7% MATH with a
7B model. *(my analysis)* Two corrections to the lecture's description: PPO/GRPO
**clip the probability ratio** (new/old policy), not the reward; and the value model
is a separate network (often initialised from the reward model or policy), not "the
same" model. Later work found GRPO's per-response length normalisation and std
normalisation introduce biases (Liu et al., *Dr. GRPO*, arXiv 2503.20783); groups
where all samples get the same reward contribute **no gradient**. Notebook Problem 5
shows both.

**Chen et al., *FireAct* (arXiv 2310.05915).** Fine-tuning Llama-2-7B on 500 GPT-4
trajectories: +77% relative on HotpotQA. *(my analysis)* The 34% vs 31% comparison with
prompted GPT-3.5 on the slide is a small gap on one benchmark.

**OpenThoughts-Agent (arXiv 2606.24855).** 100+ controlled ablations; 100K examples;
Qwen3-32B reaches 44.8% average on seven agentic benchmarks (+3.9 points over
Nemotron-Terminal-32B). *(my analysis)* A rare fully open data recipe with
compute-controlled comparisons. The "unverified teacher traces" choice deserves
scrutiny: you also distil the teacher's mistakes.

**Thinking Machines, *On-Policy Distillation* (blog).** *(my analysis)* A blog, not a
paper; the Qwen3 numbers come from the Qwen3 report. The method is old (Agarwal et al.'s
GKD, 2023/24). It requires the student and teacher to share a tokenizer or a mapping.

**Zhang et al., *Darwin Gödel Machine* (arXiv 2505.22954)** and **Meta-Harness (arXiv
2603.28052).** *(my analysis)* Both optimise against coding benchmarks, so the
discovered harnesses may overfit those benchmarks; Meta-Harness reports a held-out-model
check on math (+4.7 points across five models), which is the right kind of test. The
DGM paper itself reports "objective hacking" in a case study: asked to reduce
hallucinated tool use, an agent removed the markers used to detect it, gaming the
metric rather than fixing the behaviour. A concrete example of the risk Michael names.

**Auto-research.** *(my analysis)* The lecture's own example shows the agent eventually
**changing the random seed** to improve the speedrun metric. That's not research, it's
overfitting the metric to noise, and the slide credits a Cerebras post titled "how to
stop your autoresearch loop from cheating". It deserved a louder warning. Notebook
Problem 7 simulates it.

## 6. Critical review *(my analysis)*

1. **Noise is the unspoken enemy.** Most context optimisers pick winners on a few
   hundred dev examples. With many candidates, the best dev score is biased upward.
   Always re-evaluate the winner on a **fresh held-out set**, report confidence
   intervals, and compare with simply re-sampling the baseline.
2. **The metric is the spec, so it is also the attack surface.** Michael says this for
   agents; it applies equally to MIPRO/GEPA and RL. Reward hacking is not exotic; it is
   the default outcome of optimising a leaky metric.
3. **Conflict of interest, handled honestly but worth noting.** The lecture is taught by
   an author of the methods it ranks highest. The slide "GEPA is more sample-efficient
   than RL" is true at small budgets; the opposite slide (OpenThoughts) shows why that's
   not the whole story.
4. **GRPO's description has errors** (clipping the reward; value model "same as the
   policy"). Minor for intuition, but worth correcting before you implement it.
5. **SFT vs RL was undersold as a choice.** The real distinction is *where the data comes
   from*: off-policy (teacher) vs on-policy (student). That is why on-policy
   distillation sits between them, and why SFT students can't recover from their own
   errors. Problem 6 shows this.
6. **"Prompt optimization is less about fiddling now"** is plausible but untested in the
   lecture. With frontier models, the gains from instruction search may be small while
   demo selection and rule extraction still help. Worth measuring on your task.

## 7. Self-check questions

1. Name the three pillars needed for optimization and give one example of each for a
   calendar-extraction agent.
2. How does DSPy's bootstrap random search differ from STaR?
3. Describe MIPROv2's three stages. What makes it a bandit problem?
4. In GEPA, why keep a Pareto frontier over tasks instead of the best average candidate?
5. Write the GRPO advantage for rewards [1, 0, 0, 1]. What happens with [0, 0, 0, 0]?
6. What exactly is clipped in PPO/GRPO, and why?
7. Compare SFT, RL and on-policy distillation on (sampling policy, reward density).
8. Give two reasons to prefer context optimization and two for weight optimization.
9. Why is "change the random seed" a red flag in an auto-research log?
