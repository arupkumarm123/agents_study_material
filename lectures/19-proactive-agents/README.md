# Lecture 19 — Proactive agents: perceive, model, predict, act

| | |
|---|---|
| Date | Wed Dec 2, 2026 (last lecture before demo day) |
| Lecturer | Diyi Yang (YouTube title says "Lecture 16") |
| Slides | [lecture19.pdf](https://web.stanford.edu/class/cs329z/slides/lecture19.pdf) |
| Video | [youtu.be/qGPH0rxoBwE](https://youtu.be/qGPH0rxoBwE) |
| Readings | Shaikh et al., *Creating General User Models from Computer Use* (GUM, 2505.10831) · Shaikh et al., *Learning Next Action Predictors from Human-Computer Interaction* (LongNAP, 2603.05923) · OpenClaw |

> **Source note.** Slides + full auto-captions (`[mm]`). *(my analysis)* marks my commentary.
> **Lecture vs paper:** (1) Aloud, LongNAP's data are described as people screen-recording
> their *computers*, drawn from Stanford's Screenomics study ("over 1,000 people",
> "randomly sample like 20 users") [34m, 38m]; the LongNAP abstract says the 1,800 hours
> are **one month of continuous phone usage from 20 users**. (2) Aloud, LongNAP "predicts
> exactly in the next five minutes what this user is going to do" [30m]; the abstract
> says only **17.1%** of predicted trajectories are well aligned with what the user did
> (LLM-judge score ≥ 0.5), 26% for high-confidence predictions — and the metric is an
> LLM judge. Neither number appears in the lecture; the slide headline is "+39.4% over
> baselines". (3) The GUM evaluation numbers I heard in captions ("3,600 … from 18 users"
> [24m]) I could not match to the abstract; treat them as unverified. **Unverifiable:**
> slide 4's 2026 product list (Gemini Spark, Siri AI, Muse, dots, Claude Duet, …) and the
> "Muse" incident on X [54m]. **Coverage:** OpenClaw is covered only as an architecture
> diagram [12m–16m]; nearly all systems discussed are from the lecturer's group.

---

## 1. Simple introduction

A **reactive** agent waits for you to type a request with all the context. A **proactive**
agent watches what you're doing, builds a model of you, and offers help before you ask —
e.g. noticing a meeting request in your email and offering to schedule it.

The lecture breaks a proactive agent into four steps:

1. **Perceive** — an always-on loop woken by events/timers or continuous screen observation.
2. **Model** — turn observations into beliefs about the user (GUM: "propositions" with
   confidence, e.g. "enjoys ice-cream recipes, 0.8").
3. **Predict** — forecast the user's next actions (LongNAP).
4. **Act** — decide *whether* and *when* to interrupt (mixed-initiative expected
   utility), and *what* to offer.

Three new components on top of the usual agent diagram: a **trigger**, an **interrupt
gate**, and a **feedback** loop. The hard part is timing; the big risk is privacy.

## 2. What the lecture covers

**Why now [00m–05m].** Better intent understanding, long-horizon ability, cheap
background inference, MCP access to email/calendar/files, cross-session memory.
Reactive vs proactive; studies where proactive assistants complete more tasks than a
baseline; asynchronous products (ChatGPT Pulse).

**History [05m–10m].** Good Regulator theorem (Conant & Ashby 1970): to regulate a
system you need a model of it; user models (GUMS 1979); GOMS/KLM (Card, Moran & Newell
1983); interface agents that learn by watching (Maes & Kozierok 1993); **mixed-initiative
systems** (Horvitz 1999): act on P(goal | evidence) weighing the utilities of acting or not
in each case; design principles mostly about uncertainty, attention and the cost of bad guesses.
Recommenders as an earlier, single-app form of user modelling [40m–42m].

**Perceive [10m–18m].** Added components: trigger, interrupt gate, feedback. OpenClaw:
phone chat app → gateway on a Mac mini (local files and apps, hence risk) → cloud model;
instructions, skills, plugins/MCP, scheduled automations; a "wake proxy" keeps the GPU
asleep until a real event arrives. Anthropic's always-on agent loop: event inbox,
timers, memory, permissions, outbox; mostly asleep, short sessions per event.

**Model [18m–30m].** **GUM** observes screenshots, transcribes them, runs a contextual-
integrity privacy check, proposes confidence-weighted propositions, retrieves related
ones and revises them. **GUMBO** example: the lecturer stuck on slides gets a drafted
message to the student who usually makes them [20m]. Interrupt rule (slide 27):
interrupt if EU(interrupt) > EU(not), with EU(interrupt) = P·B + (1−P)·(−C_FP); the new
idea is to ask the user model itself for P, B and costs instead of hand-built feature
models [22m–24m]. Results: people rated inferences accurate and calibration
"conservative"; a 5-user, 1-week deployment with qualitative anecdotes (e.g. a moving
plan built from context, half not in English) [24m–28m]. Q&A: stale/conflicting
propositions handled by a 2–3 week window and contextual descriptors [28m].

**Predict [30m–40m].** Next action prediction over event sequences; past window k,
horizon h. Labels come for free by "watching and waiting". NAPsack labels 1,800 h /
1.9M screenshots / 360K actions. **LongNAP**: generate reasoning about what to retrieve,
retrieve past reasoning traces, reason, predict; trained with policy-gradient reward
from what the user actually did. Outperforms SFT and few-shot; some users far more
predictable than others; retrieval reaches days back [34m–38m].

**Act and evaluate [44m–54m].** Dimensions: timing, boundaries (contextual integrity),
relevance, outcome. Lu et al. 2024 (ProactiveAgent): simulated users in an environment
gym, ~6,000 training events, reward model mimicking human accept/reject at 91.8% F1;
fine-tuning raises F1 ~60 → 67, but the false-alarm rate stays around 50% [46m–48m].
Tang et al. 2026: score timing (classification) and content separately; content is much
harder (best ~38%); ground truth = when the user opened an AI tool, which the lecturer
admits is a fuzzy boundary [48m–50m]. **Coco**: dual-agent — local always-on observer
+ on-demand execution agent; learns from reactions (thumbs, dismissals, edits) and
workflow analysis; 10 users, 1 week, timing-F1 proxy 0.199 → 0.515 [50m–52m].

**Privacy [54m–60m].** "If I didn't know and trust you, I would never install this
thing." Issues: contextual privacy, always-on observation, bystander data, sensitive
inference, unprompted disclosure, injection. Mitigations: contextual-integrity checks,
minimal/on-device capture (Coco's observer on a DGX Spark: TTFT 2.8 s), third-party
redaction, opt-in sensitive topics, confirm before sharing, untrusted-content isolation.
Open questions: timing, usefulness, what to forget, safe action, affordability, **whose
agent is it** (platform incentives), bystanders [60m].

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Mixed-initiative EU | Interrupt iff P·B − (1−P)·C_FP > P·(−C_miss) style comparison | Only as good as P's calibration; costs depend on the user's state |
| General user model | Confidence-weighted propositions inferred from observation | Confidence from an LLM is not a calibrated probability by default |
| Interrupt gate | Separate decision to speak up | Optimising acceptance can teach the agent to suggest trivial things |
| Next action prediction | Forecast events from history | Free labels, but the label space is unbounded; LLM-judge metric |
| Timing evaluation | When to assist as classification | Ground truth is a proxy (e.g. "opened an AI tool") |
| Contextual integrity | Flows must fit the context's norms | Norms differ by person and change; bystanders never consented |
| Dual-agent (observer/executor) | Local observer, remote executor | Executor still receives sensitive context unless minimised |

## 4. Research areas

1. **User modelling from unstructured observation** (GUM), memory revision, calibration.
2. **Behaviour prediction** (NAP/LongNAP), per-user vs shared models, personal RL.
3. **Interruption management and timing**, mixed-initiative decision theory revived with LLMs.
4. **Evaluation of proactivity**: simulated users (ProactiveAgent), timing/content metrics,
   longitudinal field studies.
5. **Privacy engineering**: contextual integrity checks, on-device inference, redaction,
   bystander consent.
6. **Incentives and governance**: whose agent, platform objectives (engagement,
   purchases), auditability.

## 5. Paper analysis *(my analysis)*

**GUM (Shaikh, Sapkota, Rizvi, Horvitz, Park, Yang, Bernstein; 2505.10831).** Architecture
that infers, retrieves and revises propositions from any screen observation; GUMBO
proactive assistants. *Strong:* app-agnostic; explicit confidence and revision; privacy
audit step built into the pipeline; clear demos. *Weak:* evaluations are small (handful
of users, short deployments) and partly qualitative; "calibrated" is assessed by users
rating their own propositions, which conflates accuracy with acceptability; the
privacy audit is itself an LLM call and would need adversarial testing (lecture 17). The
system sends screenshots to a model; the paper's privacy story depends on where that
model runs.

**LongNAP (Shaikh et al.; 2603.05923).** Formalises NAP; NAPsack labels 360K actions from
one month of phone use by 20 users; LongNAP = policy-gradient-trained reasoning +
retrieval of past traces; beats SFT by 79% and prompting by 39% (relative) on an
LLM-judge similarity metric. *Strong:* free supervision from the future; reasoning-trace
retrieval is a neat mix of parametric and in-context learning; honest reporting of low
absolute alignment (17.1%). *Weak:* 20 users; phone data (the lecture said computer use);
relative gains over weak baselines on a judge metric; no evidence yet that better NAP
improves the *act* step (user-facing benefit). The lecture's "predicts exactly … the next
five minutes" overstates it.

**OpenClaw (reading).** An open-source personal agent gateway. The lecture uses it to
show the architecture and the risk of running an agent with local file and app access.
I could not review the project itself from here.

**Related, not readings:** Lu et al. 2024 (ProactiveAgent) — the 91.8% reward-model F1 is
agreement with human accept/reject labels *on simulated events*, and the 50% false-alarm
rate after fine-tuning is the more important number. Tang et al. 2026 and Shao et al.
(Coco) — small studies with proxy metrics.

## 6. Critical review *(my analysis)*

1. **Evidence base is thin for the claims' size.** Most results are from 5–20 users over
   a week or a month, with LLM-judge or proxy metrics. The lecture presents the vision
   (and anecdotes like the Seattle move) more strongly than the data support.
2. **Acceptance-rate rewards are a Goodhart trap.** Maximising "user accepts the
   suggestion" rewards safe, obvious, low-value suggestions and timing that catches
   people when they're agreeable. The lecture didn't discuss this, though lecture 17 did
   for reward hacking in general. (See notebook Problem 6.)
3. **"Whose agent is it?" deserved more than one bullet.** The products listed on slide 4
   are from platform companies with advertising and commerce incentives. A proactive
   agent that decides *when to interrupt you* is an ideal engagement-optimisation surface.
4. **Privacy mitigations are listed, not evaluated.** Each mitigation (CI check, opt-in,
   redaction) is itself an LLM decision that can fail or be injected. Lecture 17 showed
   models know privacy norms but violate them in action; nothing here shows GUM's audit
   step is robust.
5. **Calibration is the crux and is under-measured.** The mixed-initiative rule needs a
   calibrated P; LLM-generated confidences are not calibrated by default. If the user
   model is overconfident, the agent over-interrupts (notebook Problem 1).
6. **Good:** the historical grounding (Horvitz's principles), the explicit EU formulation,
   and the honest admission that timing ground truth is fuzzy.

## 7. Self-check questions

1. Write the mixed-initiative interrupt rule and derive the probability threshold.
2. What are the three components a proactive agent adds to the standard agent diagram?
3. Why does next action prediction have "free" labels, and what makes them hard to score?
4. Why is a 50% false-alarm rate a big problem even with 67 F1?
5. Name three privacy risks specific to always-on observation and one mitigation for each.
