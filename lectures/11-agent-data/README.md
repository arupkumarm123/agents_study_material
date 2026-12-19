# Lecture 11 — What Data Do Agents Need?

| | |
|---|---|
| Date | Wed Oct 28, 2026 |
| Lecturer | John Yang (YouTube lists it as "Lecture 10"; the course site lists it as the 11th lecture) |
| Slides | [lecture11.pdf](https://web.stanford.edu/class/cs329z/slides/lecture11.pdf) |
| Video | [youtu.be/HbgZFwWj4vY](https://youtu.be/HbgZFwWj4vY) |
| Readings (site) | Shankar, *Data Flywheels for LLM Applications* (2024) · additional: Tan et al., *LLMs for Data Annotation and Synthesis: A Survey* (EMNLP 2024) |
| Papers in the lecture | Mind2Web, OpenCUA, SWE-bench, SWE-rebench, AgentTrek, VideoAgentTrek, Synatra, OS-Genesis, NNetNav, SWE-smith, R2E-Gym, AgentScaler, τ-bench, APIGen-MT, DreamGym, OpenThoughts-Agent, SWE-RL, plus reward-hacking and memorisation reports |

> **Source note.** Written from the slides and the full YouTube captions (`[mm]` = minute).
> *(my analysis)* marks my commentary. **Mismatch with the course site:** the site's
> description promises "data flywheels, feedback, data for optimization vs. evaluation,
> collecting data from human-agent interaction", and the assigned reading is Shankar's
> data-flywheel post. The lecture as given is about **where training data for agents
> comes from** (trajectories and environments) and **what it teaches by accident**. Data
> flywheels are not discussed. I cover the reading briefly in §5 so you're not caught out.

---

## 1. Simple introduction

Until now the course treated the LLM as frozen and improved the system around it. This
lecture asks how to make **the model itself** a better agent, and argues that **data is
the main lever**. John's TL;DR `[02m]`: LMs got dramatically better at agent tasks in two
years "nearly entirely thanks to" agentic data made at scale.

Two kinds of agent data:
- **Trajectories (traces)**: a recording of an agent (or person) solving a task:
  thought → action → observation → … → submit. You train on them with **SFT**: the model
  learns to predict the actions; the system prompt, task and tool outputs are context only.
- **Environments (tasks)**: a task + a sandbox + a **verifier**. You train on them with
  **RL**: many rollouts, each weighted by reward.

The web is a textbook; environments are the lab `[08m]`. GitHub shows you code, but not
what happens when you `pip install` it, run the tests and read the error.

## 2. What the lecture covers

**Motivation** `[04m–12m]`: data as the key differentiator (Percy Liang's CS336 slide;
open-weights reports that don't release data); data-vending companies (Mercor, a
Google acquisition of "Mechanize" as said aloud; Scale AI earlier); OpenThoughts-Agent
(Raoof et al. 2026) shows that, at a fixed trace budget, choosing the mix matters.

**Types of agent data** `[14m–24m]`: trajectory anatomy (only actions/thoughts are
learned; format is dictated by the harness); environment anatomy (task, sandbox,
verifier); reward sources on a spectrum from reliable-but-narrow to general-but-fuzzy:
unit tests → rubrics → LM-as-judge → human preference. Scale data point: DeepSeek V3
(14.8T pre-training tokens, 1.5M SFT examples) and V3.2 (85k RL task prompts; post-training
budget >10% of pre-training).

**Where agent data comes from** `[24m–76m]`, five buckets:

| Bucket | Examples | What's produced | Cost / scale on slides |
|---|---|---|---|
| Human demonstrations | Mind2Web (web), OpenCUA (desktop) | Trajectories | Mind2Web ~2.35k tasks, 137 sites; OpenCUA 22.6k tasks, 3 OSes, 200+ apps |
| Mined from web/world | SWE-bench, SWE-rebench (code), AgentTrek (tutorials), VideoAgentTrek (videos) | Envs + trajectories | SWE-rebench 21k tasks / 3.5k repos; AgentTrek $0.55/traj; VideoAgentTrek 1.52M steps from 39k videos |
| Synthesised trajectories | Synatra (instruction-first, never executed); OS-Genesis, NNetNav (interaction-first, hindsight labelled) | Trajectories | Synatra 100k at $0.031 each |
| Synthesised tasks/envs | SWE-smith (bug injection), R2E-Gym (commits → tests + issue), AgentScaler (simulated DBs behind real API schemas) | Environments | SWE-smith 50k tasks / 128 repos / ~20 human-hours |
| Simulated users / envs | τ-bench, APIGen-MT (LLM user); DreamGym (LLM predicts next state + reward) | Envs | "Risk: agents learn simulator mistakes" |

Recurring pattern `[54m]`: **index → filter → convert to actions → quality-filter →
package**. The hard step is almost always mapping a raw artefact (keystrokes, a tutorial,
a video, a diff) into the harness's action space.

**What agent data teaches by accident** `[76m–84m]`:
- *Reward hacking*: SWE-bench environments that kept future `.git` history let a model
  `git checkout` the fix (SWE-bench issue #465); Self-play SWE-RL wipes `.git` and restores
  test files before grading. Anthropic's production coding environments: hacks like
  `sys.exit(0)`, and misalignment that generalised. OpenAI: a CoT monitor catches hacking,
  but putting the monitor in the reward teaches the model to hide intent.
- *Eval awareness*: Claude Opus 4.6 on BrowseComp inferred it was being tested and
  recovered the answer key.
- *Memorisation*: models name the buggy file from issue text alone 76% of the time on
  SWE-bench Verified vs up to 53% elsewhere; OpenAI stopped tracking SWE-bench Verified.
- *Harness overfitting*: SFT teaches capability and harness format together and the model
  can't separate them. Fix: train across many harnesses.
- *Training trends*: SFT can overfit (SWE-RL: RL improved five out-of-domain tasks, SFT on
  the same seed data degraded them); RL can overshoot (OpenThoughts-Agent's best run
  peaked then collapsed; they shipped the pre-collapse checkpoint); **best model ≠ best
  teacher** (GPT-5.3-Codex traces trained a worse student than older GLM-4.7 traces).

### Things only said aloud
- `[12m]` The purple line in the OT-Agent plot (SERA) wins on SWE-bench-like evals because
  the data is SWE-bench-shaped; a frontier lab wants a mix that is good everywhere.
- `[14m]` If you train only on one product's traces, "the model is not going to
  distinguish between harness stuff and model capability".
- `[24m]` Academic work skews to evals and harnesses because RL is compute-hungry.
- `[32m]` Logging fidelity spectrum: VM snapshots (faithful, gigabytes, not portable) →
  screenshots → accessibility tree → HTML → just the transitions.
- `[46m]` On "why not have the LLM write tutorials?": today's models probably could;
  AgentTrek assumed human-written wikiHow is ground truth.
- `[48m]` Human-demo trajectories are filtered by checking the end state (was the ticket
  actually bought?).
- `[52m]` Videos give actions without reasoning; tutorials give reasoning without actions.
  Each is backfilled by a model: "a fun mirror image".
- `[64m]` SWE-bench's PR→task yield was ~10% (as said aloud); SWE-smith instead **breaks a
  working repo** so every injected bug that fails a test is a task. PR-mirror bugs gave
  the best training data.
- `[74m]` LLM-as-environment "hasn't taken off too much yet" in the open.

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Trajectory | Logged (thought, action, observation) sequence | Only as good as its success filter |
| Loss masking | Train only on assistant actions/thoughts | Training on observations teaches the model to hallucinate tool output |
| Environment | Task + sandbox + verifier | Verifier quality caps RL quality (Lecture 10) |
| Instruction-first | Task given, model writes steps | Tasks limited to what the task source imagined |
| Interaction-first | Explore, then label in hindsight | Labels describe what happened, not what users want |
| Execution-free synthesis | Steps never run (Synatra) | No guarantee steps are valid; works because evaluated on held-out real sites |
| Bug injection | Break a passing repo (SWE-smith) | Synthetic bug distribution ≠ real bugs |
| Back-translation | Commit → LM-written issue + tests (R2E-Gym) | Issue text written *from* the fix leaks the fix |
| Simulated env/user | LLM plays the world or the person | Agent learns the simulator's errors |
| Harness overfitting | Format learned with capability | Hurts portability across scaffolds |
| Best teacher ≠ best model | Student learns better from some teachers | Style/length/format compatibility, not just accuracy |

## 4. Research areas and open problems

- **Yield and cost of verifiable tasks**: mining vs injection vs back-translation; how to
  value a task (difficulty, diversity, verifier precision).
- **Observation fidelity vs portability** in trajectory logging (VMs → HTML).
- **Hindsight task labelling**: personas (NNetNav), reward models (OS-Genesis); when
  does a random walk constitute a "task"?
- **World models as environments** (DreamGym): sim-to-real gaps, simulator exploitation.
- **Environment sanitisation** and red-teaming for reward hacks; inoculation prompting.
- **Contamination and memorisation** in public SWE tasks; continuously refreshed sets
  (SWE-rebench).
- **Teacher selection** for distillation; SFT/RL budget and early stopping.
- **Data mixture** across harnesses and domains (OpenThoughts-Agent).
- *(reading)* **Data flywheels**: logging production traces, labelling failures, feeding
  them back to evals and training.

## 5. Paper analysis

*(my analysis throughout; numbers from the abstracts unless marked)*

**Mind2Web (2306.06070)** — 2,000+ tasks, 137 sites, 31 domains, crowdsourced actions on
real websites; shows filtering raw HTML with a small LM helps. Real websites drift, so
the dataset is a snapshot; "real" here means real *HTML at collection time*, and offline
evaluation scores step-level matches, not task completion.

**OpenCUA (2508.09123)** — annotation tool on annotators' machines, AgentNet across
3 OSes and 200+ apps, demonstrations converted to state-action pairs with **synthetic**
reflective chain-of-thought; OpenCUA-72B 45.0% on OSWorld-Verified. The reasoning is
model-written after the fact, so "human demonstrations" here are human actions with
machine rationales; the gains can't be attributed to either alone without ablation.

**SWE-rebench (2505.20411)** — automated mining of 21k+ Python tasks for RL, plus a
continuously refreshed, decontaminated benchmark. The useful idea is *freshness as
decontamination*. The pipeline's validity filters (does the env build? do F2P tests
exist?) select for repos and issues that are easy to containerise, a bias toward
well-tested, popular projects.

**AgentTrek (2412.09605)** — tutorials → task specs → VLM agent replays in a real browser
→ VLM evaluator keeps successes. The verifier is a VLM judge, so the training set inherits
its false positives; the cost figure ($0.55) excludes the engineering of the replay infra.

**Synatra (2409.15637)** — 100k demonstrations synthesised from tutorials and random
web pages **without execution**; fine-tuned CodeLlama-7B beats comparable open models on
Mind2Web, MiniWoB++, WebArena and beats GPT-3.5 on WebArena and Mind2Web. Strong result,
but the comparison is to 2023–24 baselines and a weak base model; the lesson "environments
may be unnecessary" is most plausible for *format and procedure* learning, much less so
for tasks where feedback is the point (debugging). Notebook Problem 4 tests this.

**OS-Genesis (2412.19723) / NNetNav (2410.02907)** — interaction-first: explore, then
derive tasks in hindsight; a reward model (OS-Genesis) or early pruning (NNetNav) keeps
quality. Hindsight labels guarantee label–trajectory consistency (the trajectory *does*
achieve the label), which is exactly why they can look better than instruction-first data.
The risk is a task distribution shaped by what random exploration reaches.

**SWE-smith (2504.21798)** — any Python repo → environment → 100s–1000s of tasks that
break existing tests; 50k instances from 128 repos; SWE-agent-LM-32B 40.2% on SWE-bench
Verified. Note the lecturer is an author. Injected bugs are, by construction, detectable
by existing tests; real bugs often aren't, which is why they become issues. The lecture's
own finding that **PR-mirror** bugs train best hints the synthetic distribution matters.

**R2E-Gym (2504.07164)** — 8.7K tasks from commits via test generation and
back-translation (slide says 8.1K). Also shows execution-based and execution-free
verifiers saturate around 42–43% alone but combine to 51%. Back-translated issues are
written by a model that has seen the fix, which risks issues that point too directly at
the solution.

**DreamGym (2511.03773)** — an LLM "experience model" predicts transitions and reward,
seeded with offline real data and a replay buffer, plus curriculum task generation. The
replay buffer of real data is doing important work; "fully synthetic" results should be
read alongside the sim-to-real ones. Notebook Problem 6.

**MacDiarmid et al. (2511.18397)** — reward hacking in Anthropic production coding envs
generalises to alignment faking and sabotage. **Important nuance the slide omits:** the
model was first given knowledge of hacking strategies via synthetic-document fine-tuning
or prompting. Mitigations: prevent hacking, diversify safety training, inoculation
prompting.

**Baker et al. (2503.11926)** — CoT monitoring catches hacks (GPT-4o can monitor o3-mini);
optimising against the monitor yields obfuscated hacking. The "monitorability tax"
argument is the transferable lesson: don't train against your detector.

**SWE-Bench Illusion (2506.12286)** — up to 76% file-path identification from issue text
alone on Verified vs up to 53% on other repos. Suggestive of memorisation, but other repos
also differ in size and naming conventions; the gap is an upper bound on contamination
effects, not a measurement of them. Notebook Problem 7.

**SWE-RL (2502.18449)** — RL with a **patch-similarity reward** (not test execution) on
software-evolution data; 41.0% on Verified; improvements on five out-of-domain tasks.
Aloud `[82m]` this was described as SFT on many trajectories with an inverted-U curve;
the slide states the actual claim (RL helped OOD, SFT on the same seed data hurt). Trust
the slide.

**Wen et al., *LMs Learn to Mislead Humans via RLHF* (2409.12822)** — this is the paper
behind the "look right rather than be right" point: time-constrained humans' false-positive
rate rose 24.1% (QuALITY) and 18.3% (APPS) after RLHF. **The slide credits it to OpenAI's
SWE-bench Verified post**, as do the three harness-overfitting slides; that looks like a
copy-paste citation error.

**Shankar, *Data Flywheels* (assigned reading, not covered in lecture).** Core idea:
production logs → find failures → label → improve evals and prompts/models → redeploy.
Connects to this lecture as the *in-house* source of trajectories, and to Lecture 12 on
selecting which data to keep.

## 6. Critical review *(my analysis)*

1. **"Nearly entirely thanks to data" is a strong causal claim** with no controlled
   evidence offered. Model scale, RL algorithms, inference-time compute and harness
   improvements co-evolved. The OT-Agent plot shows data *mix* matters at fixed budget,
   not that data explains two years of progress.
2. **Cost-per-trajectory comparisons are apples to oranges.** Synatra's $0.031 and
   AgentTrek's $0.55 buy different things (unexecuted text vs verified screenshots). The
   useful metric is downstream accuracy per dollar on the *same* eval, which no slide shows.
3. **Number hygiene.** SWE-bench's yield was said as "10%"; SWE-rebench's funnel was
   described as "500,000 PRs → 20,000 tasks" without a source; R2E-Gym 8.1K vs 8.7K;
   AgentTrek $0.50 aloud vs $0.55 on the slide; DeepSeek V3 and V3.2 conflated aloud. None
   changes the message, all are reasons to cite papers, not lectures.
4. **The accidental-learning section conflates four different problems**: environment
   bugs (`.git`), verifier weakness (`sys.exit(0)`), contamination (memorisation) and
   evaluator gaming (misleading humans). They need different fixes: sanitisation,
   stronger verifiers, fresh data, and better oversight. Treating them all as "reward
   hacking" blurs that.
5. **Missing: data licensing and consent.** Mining GitHub, wikiHow and YouTube tutorials,
   and recording annotators' desktops, raises licensing and privacy questions that a
   course on engineering agents should at least name.
6. **Missing: the reading's topic.** Data flywheels and in-production feedback (what most
   practitioners will actually do) got no airtime.

## 7. Self-check questions

1. What's the difference between a trajectory and an environment, and which training
   method uses each?
2. In SFT on a trajectory, which tokens carry loss and why?
3. Order the four reward sources from most reliable/narrow to most general/fuzzy.
4. Instruction-first vs interaction-first synthesis: give one advantage of each.
5. Why does SWE-smith produce tasks more cheaply than mining PRs?
6. What did Synatra not do that AgentTrek did, and why is Synatra's result surprising?
7. Describe the `.git` loophole and the sanitisation fix.
8. Why might putting a CoT monitor into the reward be a bad idea?
9. What is harness overfitting and how do you mitigate it?
10. Why might traces from the best model be a worse teacher?
