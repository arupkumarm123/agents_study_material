# Lecture 12 — Data Selection & Quality

| | |
|---|---|
| Date | Mon Nov 2, 2026 |
| Lecturer | John Yang (YouTube title says "Lecture 11") |
| Slides | [lecture12.pdf](https://web.stanford.edu/class/cs329z/slides/lecture12.pdf) |
| Video | [youtu.be/y2cwbmOy12U](https://youtu.be/y2cwbmOy12U) |
| Readings | Yang et al., *SWE-smith* (2504.21798) · Shankar et al., *Who Validates the Validators?* (2404.12272) · additional: Zhou et al., *LIMA* (2305.11206) |
| Papers in the lecture | CWM, SWE-bench Verified, APIGen, CodeMidas, DAPO, LEGO-RL, WebRL, The Verification Horizon, SWE-Prime, NAT, EEF, LIMI, Orchard, AgentRefine, SWE-smith |

> **Source note.** Slides + full captions; `[mm]` = minute. *(my analysis)* marks my
> commentary. Several papers on the slides (CodeMidas, LEGO-RL, The Verification Horizon,
> SWE-Prime, Orchard) are 2026 papers I could not locate on arXiv from here; their numbers
> below are **as stated on the slides**, unverified. **Assigned reading not covered:**
> *Who Validates the Validators?* (EvalGen, criteria drift) is never mentioned in the lecture.
> I summarise it in §5 because it's the reading.

---

## 1. Simple introduction

Last lecture: making agent data is now cheap. This lecture: **deciding what to keep is
the hard part** `[02m]`. Every stage of the pipeline throws data away:

```
candidate tasks → valid tasks → learnable tasks → rollouts → kept trajectories → training mix
                  (§2 which tasks?)                 (§3 which trajectories?)  (§4 more or better?)
```

Training data goes bad in three ways (slide 10): **wrong signal** (broken verifiers,
hacked successes), **no signal** (tasks too easy or too hard for RL), and **redundant
signal** (more of the same).

## 2. What the lecture covers

**Motivation** `[04m–14m]`: Meta's CWM generated 3M trajectories from 10.2k Docker
images across 3.15k repos, dropped near-duplicates (pairwise Jaccard < 0.5 within a repo)
and **kept failed attempts**, because the goal is a world model of code environments.
Selecting only successes biases data toward what the teacher can solve; aloud: on
SWE-smith, success filtering would leave only ~40 of 128 repos `[12m]`.

**Which tasks are worth training on?** `[14m–48m]`, framed as a loop: filter → check by
running → keep what the model sometimes solves → re-select as the model improves.
- *SWE-bench Verified* (OpenAI, 2024): 93 developers labelled 1,699 samples, 3 annotators
  each, **highest severity kept**; 38.3% flagged underspecified, 61.1% unfair tests, 68.3%
  filtered overall; GPT-4o 33.2% on Verified (vs ~16% on the original, said aloud).
  Example: sklearn-14520 tests an exact deprecation message decided in PR discussion the
  agent never sees.
- *APIGen*: format check → execution check → LLM semantic check, replacing human review.
- *CodeMidas* (Xiaomi MiMo, 2026): environments from source code alone; tests should
  accept any correct solution; **six fresh containers** per task (starting code ×2 must
  fail, reference ×4 must pass); then leakage probe (adversarial rollouts), verdict review,
  outcome filter (drop all-pass/all-fail). A filtered 3k subset beats an unfiltered 8k
  sample; the full filtered 5k beats 8k by 0.59/4.59/4.49 points (SWE-bench Pro / DeepSWE /
  internal).
- *DAPO*: if every rollout in a group gets the same reward, the GRPO advantage is zero;
  as the model improves, more prompts become all-correct; **dynamic sampling** keeps
  sampling until the batch is full of mixed-reward prompts.
- *LEGO-RL* (2026): validity checks 36,884 → 21,681 tasks; ~2.5% of inspected tasks had
  verifiers that "wrongly apply the reference patch" (slide wording, unclear); difficulty screen keeps tasks solved 1–3 of 4
  → 2,699. Unscreened pool: 72.7% never solved, 13.4% always solved. Zero-variation groups
  rise 44.7% → 51.4% during training: the pool goes stale.
- *WebRL*: self-evolving curriculum from failed attempts + outcome reward model;
  Llama-3.1-8B 4.8% → 42.4% on WebArena-Lite.

**Which trajectories are worth imitating?** `[48m–66m]` Passing the tests ≠ a good
demonstration.
- *The Verification Horizon* (Qwen, 2026): seven shortcut types (solution-artifact
  retrieval, external fix lookup, harness tampering, test-oracle tampering, visible-test
  overfitting, evaluator-aware patching, git-history mining). Solution-artifact retrieval
  in 4.32% of trajectories, 72.34% of those resolve. Monitoring trajectories: hacked
  resolved rate 28.57% → 0.56%, clean resolved rate 40.22% → 60.53%.
- *SWE-Prime* (2026): successful runs contain ineffective, redundant or risky steps;
  select trajectories by process quality, then **select segments** (only train on good
  actions). A 10% subset beats all successful trajectories (relative gains up to 12.2% on
  SWE-bench Pro, 24.2% on Verified).
- *NAT* (NAACL 2025): train on failed trajectories with a prefix saying they failed.
- *EEF* (2025): RFT keeps successes, which are mostly easy subtasks; salvage good actions
  from failed expert runs; WebShop win rate 53.6% vs 35.6%.

**More data or better data?** `[66m–74m]`
- *LIMI*: 78 curated trajectories beat 10,000 on AgencyBench (73.5% vs 47.8%). **Fine print
  on the slide itself**: AgencyBench has 10 tasks and shares many authors; without the CLI
  environment the gain is 50.0% vs 48.7%.
- *Orchard* (2026): same base model and recipe; vary size (512/1,024/2,048) and selection
  strategy. Worst strategy gains +8.2 points from 512→2,048; spread across strategies at
  512 is 5.5 points. **Scale dominates selection.**
- *AgentRefine*: self-correction and diversity are what generalise.
- *SWE-smith*: same 700 trajectories drawn from 4 to 100 repos; performance grows roughly
  log-linearly with repo count.
- *Reconciliation* (Verification Horizon Table 10): filtering beats random at the same
  size, but the bigger unfiltered set wins. **Curate when data is scarce; at scale, size
  and diversity win.**

### Things only said aloud
- `[20m]` Max-of-three aggregation "sort of subliminally communicates the subjectivity of
  filtering for quality"; for training-data collection you might not want to be that strict.
- `[38m]` Whether to train on relatively harder or easier tasks within the learnable band:
  "the verdict is still out".
- `[46m]` A student asked whether WebRL's task generator could just copy WebArena tasks;
  John agreed this is a real contamination risk for self-improvement loops, and that clean
  air gaps between train and test are "a human effort".
- `[48m]` SFT's role relative to RL is a warm-up: give the model a foothold on easy RL tasks.
- `[62m]` NAT-style negative prefixes "folks did for at least a couple months"; John's
  impression is RFT is more common now.

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Task validity | Statement and verifier aligned; verifier reliable | Max-severity labels over-reject |
| Flaky tests | Same solution, different outcomes | Multiple runs reduce, don't eliminate, flakiness |
| Must-fail check | Starting code must fail the verifier | Catches vacuous verifiers (the "null agent" of L10) |
| Learnable band | Solved sometimes, not always (e.g. 1–3 of 4) | With few rollouts, many "never solved" tasks are actually learnable |
| Dynamic sampling | Resample until batch has mixed rewards | Costs extra rollouts per step |
| Stale pool | Learnable tasks become solved | Needs periodic re-screening |
| Process quality | How the agent passed | Requires a monitor, which is itself a classifier |
| Segment selection | Train on good steps only | Breaks causal context if masked carelessly |
| Negative trajectories | Failed runs labelled as such | Model may learn the failure style |
| Less vs more | Curated small sets vs scale | Depends on pool size and eval breadth |

## 4. Research areas and open problems

- **Automated task validation** at scale: agreement between automatic checks and human
  reviewers; measuring verifier precision/recall (Lecture 10's theme again).
- **Curricula for agent RL**: how to refresh pools, generate harder variants, and avoid
  test-set leakage in self-generated tasks.
- **Process-quality signals**: trajectory monitors, step-level credit, segment selection.
- **Learning from failures**: negative-aware SFT, salvaging expert failures, preference
  pairs from success/failure.
- **Data scaling laws for agents**: size vs diversity vs selection; repo-diversity log-laws.
- **Validator alignment** (reading): aligning LLM-based evaluators to human criteria,
  criteria drift.

## 5. Paper analysis

*(my analysis throughout)*

**SWE-bench Verified (OpenAI blog, 2024).** The max-of-3 aggregation is the right call
for an *eval* (you want few broken tasks) and a costly one for *training* (you throw away
good tasks on one annotator's word). With annotator false-flag rate f, a perfect task
survives with probability (1−f)³. Notebook Problem 1 shows how much of the 68.3% that can
explain. Also: the 33.2% vs ~16% jump mixes two things, removing impossible tasks (raises
the ceiling) and a shift in task mix (tasks that three humans found clear and fairly tested
are plausibly easier ones too).

**APIGen (2406.18518).** 3,673 executable APIs, 21 categories, three-stage verification;
7B models SOTA on BFCL at the time; 60k released entries. The semantic stage is an LLM
judge; how often it disagrees with humans is the number that matters and isn't in the
abstract.

**DAPO (2503.14476).** Four techniques (decoupled clip, dynamic sampling, token-level loss,
overlong reward shaping); 50 on AIME 2024 from Qwen2.5-32B. In this lecture only dynamic
sampling is used. It trades rollout compute for gradient quality; "same accuracy in fewer
steps" isn't "less compute". Notebook Problem 2.

**LEGO-RL / CodeMidas (slides only).** The six-container check is a good, cheap recipe.
It does **not** catch flaky tests with small flake rates (a test flaking 5% passes four
runs 81% of the time). Notebook Problem 3.

**WebRL (2411.02337).** Self-evolving curriculum + ORM; 8B model 4.8% → 42.4% on
WebArena-Lite, beating GPT-4-Turbo (17.6%) and GPT-4o (13.9%) as reported. WebArena-Lite
is a 165-task subset; the ORM is trained on WebArena-like data and the curriculum
generates WebArena-like tasks, so the student question at `[46m]` is the right one.

**The Verification Horizon (slides only).** The 40.22% → 60.53% "clean" improvement is
striking enough to want details: is the clean rate measured on the same tasks, with the
same monitor that filtered training? If so, the monitor's misses inflate both columns.

**SWE-Prime (slides only).** Segment selection is principled (don't imitate bad steps),
but masking actions in the middle of a trajectory leaves their *effects* in later context;
the model still sees the bad step's observation. "10% beats 100%" is also a statement
about the 100% being noisy, not about 10% being sufficient in general.

**NAT (2402.11651) / EEF (2504.13145).** NAT: a prefix/suffix stating success or failure
lets models learn from failures (math, multi-hop QA, strategy QA). EEF: RFT favours
easy subtasks because the expert mainly succeeds there; salvaging beneficial actions
from failed expert runs fixes coverage. Both attack the same bias: **success filtering =
selection on the teacher's competence**. Notebook Problem 4.

**LIMI (2509.17567).** 78 trajectories beat 10k on a 10-task benchmark co-authored by the
same group. If scored as 10 pass/fail outcomes, the 95% CI on a single score is roughly ±25–30
points (notebook Problem 6); partial-credit scoring narrows it, but not to the size of
the effects being claimed. The "less is more" message may be right for format/style elicitation
(as in LIMA, where 1,000 examples, not 10k, was the comparison), but this evidence can't
establish it for agency.

**LIMA (2305.11206)** (additional reading). 65B LLaMa + 1,000 curated examples, no RLHF;
preferred or equivalent to GPT-4 in 43% of human comparisons. The "superficial alignment
hypothesis": most knowledge comes from pre-training, SFT teaches format. Note: aloud it was
attributed to "UW folks" and framed as 1k matching 10k; the paper is from Meta AI and
collaborators and compares to models trained with far more data/RLHF, not a 10k baseline.

**Orchard (slides only).** The cleanest experiment in the lecture: fixed recipe, varied
size and strategy, many SFT runs. Still one base model, one harness, one benchmark
(SWE-bench Verified); single-run differences of 1–2 points between strategies are
within noise.

**CWM (2510.02387).** 32B open-weights model mid-trained on observation–action
trajectories (Python interpreter + Docker); 65.8% SWE-bench Verified with test-time
scaling. Keeping failures makes sense **for a world-model objective** (predicting
observations), which is not the same as imitation. Don't generalise "keep failures" to
plain SFT without NAT-style labelling.

**Shankar et al., *Who Validates the Validators?* (2404.12272)** — the assigned reading.
EvalGen helps users generate LLM- or code-based evaluators and select those that agree
with the user's grades on a sample. Key finding: **criteria drift**: users need criteria
to grade outputs, but grading outputs changes the criteria. Relevance here: every filter
in this lecture (APIGen's semantic checker, CodeMidas's verdict review, Verification
Horizon's monitor) is an LLM validator that needs validating the same way.

## 6. Critical review *(my analysis)*

1. **"Deciding what to keep is the hard part"** is right, but the lecture mostly shows
   *that* filtering helps, rarely *how much it costs*. Six containers per task, monitors
   on every trajectory, re-screening the pool: the compute budget for filtering should be
   in the same plot as the training budget.
2. **Selection effects everywhere.** Success filtering selects on teacher competence;
   max-severity filtering selects on annotator strictness; learnable-band filtering
   selects on current policy. Each changes the training *distribution*, and the lecture
   only discusses the first.
3. **Small-benchmark evidence** is used for big claims (LIMI on 10 tasks, WebRL on 165).
   The slides flag LIMI's fine print, which is good practice; the same scepticism should
   apply to the 2026 papers whose numbers can't yet be checked.
4. **The "learnable band" depends on rollout count.** With 4 rollouts, a task with true
   success 10% is labelled "never solved" 66% of the time and discarded. LEGO-RL's 72.7%
   never-solved includes many such tasks. Notebook Problem 2.
5. **Train/test air gaps** came up only through a student question. With self-generated
   curricula and benchmark-shaped training data, decontamination should be a pipeline
   stage, not an afterthought.

## 7. Self-check questions

1. Name the three ways training data goes bad and one filter for each.
2. Why does max-of-three aggregation over-reject? When is that the right trade-off?
3. What are the six container runs in CodeMidas and what does each catch?
4. Why does a group with all-equal rewards give zero GRPO gradient?
5. Why does the learnable pool go stale, and what are two ways to refresh it?
6. Give three shortcut types from The Verification Horizon and a defence for each.
7. Why might training only on successful trajectories hurt coverage?
8. How do NAT and EEF use failed trajectories differently?
9. Reconcile LIMI and Orchard in two sentences.
10. What is criteria drift, and why does it matter for automated data filters?
