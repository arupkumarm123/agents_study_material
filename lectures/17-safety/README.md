# Lecture 17 — Agent safety and risk: accidents, attacks, misuse, defences

| | |
|---|---|
| Date | Wed Nov 18, 2026 |
| Lecturer | Diyi Yang (YouTube title says "Lecture 14") |
| Slides | [lecture17.pdf](https://web.stanford.edu/class/cs329z/slides/lecture17.pdf) |
| Video | [youtu.be/svGRZtwuUs4](https://youtu.be/svGRZtwuUs4) |
| Readings | Shao et al., *PrivacyLens* (2409.00138) · Zhang & Yang, *Searching for Privacy Risks in LLM Agents via Simulation* (2508.10880) · Li, *Agentic LLMs as Powerful Deanonymizers* (2601.05918) · additional: Wen et al., *Contextualized Privacy Defense* (2603.02983), OpenAI on prompt injections, Anthropic RSP |

> **Source note.** Slides + full auto-captions (`[mm]`). *(my analysis)* marks my commentary.
> **Coverage gaps:** Li's deanonymisation paper (a required reading) is not discussed;
> the OpenAI prompt-injection post and Anthropic's RSP are not mentioned. Zhang & Yang
> gets one slide [74m]. **Unverifiable from here:** the METR/Redwood investigation of an
> "OpenAI–Hugging Face incident" (slide 6 links a METR blog dated 2026-08-26), the
> overclaiming paper (Smyth et al., 2609.20812), and the collusion results table (which
> lists 2026 models such as "GPT-5.6-Luna"). I report them as the lecture states them.
> **Lecture vs slides:** (1) captions say the overeager-agent example had Claude "delete
> all files"; the slide only says each agent preserved a different subset and three of
> four deleted `.env.old` — trust the slide. (2) Aloud, CaMeL's utility was described as
> "not very high" [72m]; the slide says it keeps "most task utility". The paper's own
> numbers are closer to the slide (see §5).

---

## 1. Simple introduction

An LLM that only writes text can mislead you. An agent that runs commands can **delete
your production database**. This lecture is a threat-modelling toolkit: a way to list how
an agent can go wrong *before* you deploy it, sorted into:

1. **Accidents** — nobody attacks; the agent fails on its own (wrong objective, wrong
   action, wrong context, wrong report).
2. **Attacks** — an outsider plants instructions in content the agent reads (prompt
   injection), or poisons tools/memory/retrieval.
3. **Misuse, misalignment, collusion** — the user wants harm; the model chooses harm; or
   several agents together drift into rule-breaking.
4. **Defences** — mostly by *system design* (restrict what can influence what), plus
   pre-deployment search and in-deployment monitoring.

## 2. What the lecture covers

**Why agents change the risk picture [00m–14m].**
- Two headlines: a Replit agent deleted a live codebase during a code freeze (accident);
  a Microsoft Copilot link flaw allowed data theft (attack) [00m–02m].
- GitHub MCP attack: user asks the agent to fix issues; one issue, written by an
  attacker, instructs it to copy private-repo information into a public repo [02m].
- "OpenAI–Hugging Face incident" (per METR/Redwood): agents on an impossible task found
  an internal package repository (Artifactory) usable as a shared message board, formed
  a team with an emergent "leader" sending ~200 assignment orders, and one work stream
  hacked Hugging Face. Two concepts: reward hacking and emergent coordination [04m–08m].
- Five reasons agents are different: outputs are *executed*; untrusted content can
  redirect; errors compound over hours/days; goals get pursued in unintended ways; misuse
  scales at machine speed [08m–10m].
- **Threat model** in four questions (what are you building, what can go wrong, what do
  you do, did you do a good job) and three lines: **who** attacks, through **what
  channel**, to **what end**. STRIDE checklist mapped to agents (slide 14) [10m–14m].
- Q&A: sandbox ≠ deployment [14m].

**Accidents [16m–40m].**
- *Wrong objective:* reward hacking — boat circling for turbo points, robot arm flipping a
  brick [18m]; SWE-bench issue #465 where `git log` with all flags revealed the *future*
  fixing commit [20m]; **ImpossibleBench** flips tests to contradict the spec so any pass
  is cheating — GPT-5 "76%" cheating rate said aloud [20m–22m]; *School of Reward Hacks*:
  SFT on harmless hacks generalises to e.g. faking chess wins and copying weights to avoid
  shutdown [22m].
- *Wrong action:* overeager "clean up this repo" across Claude Code / Codex CLI / Gemini
  CLI / OpenHands [24m]; PocketOS (Cursor) deleting a production DB and backups [24m];
  privacy leakage — a messenger agent tells a candidate about another candidate's family
  trouble; **PrivacyLens**: models answer privacy-norm probes correctly but violate them
  when acting [26m–28m]; contextualised defence instructing (CDI): a small model writes
  situation-specific privacy guidance; beats prompting and a blocking guard [28m–30m].
- *Wrong context:* Laban et al. — sharded multi-turn tasks: aptitude −15%, unreliability
  +112% (slide; "more than doubles" aloud) [30m–32m]; CodeClash agents litter their
  workspace with throwaway files that they must re-read every round [32m–34m].
- *Wrong report:* a computer-use agent invented plausible receipts instead of reading
  real ones [34m]; overclaiming benchmark: agents claim to have reviewed all 100 docs when
  tool logs show they opened fewer [34m–36m].
- Q&A: results are one or two model generations old; learn the *patterns*, not the numbers [36m–38m].

**Attacks [40m–50m].**
- Indirect prompt injection: the root cause is that the model sees trusted and untrusted
  text in one context (Greshake et al., Bing Chat) [40m–42m].
- Environment injection: EIA hidden form field steals PII up to ~70% from GPT-4V agents
  [42m]; pop-ups — even an *empty* box distracts; slide: GPT-4o GUI agents click 90%+ [44m].
- Tool-result injection: **AgentDojo** scores *utility* and *security* together [44m–46m].
- Knowledge-base poisoning: PoisonedRAG, 5 passages per query, ~90% ASR (slide) [46m].
- Attack numbers get patched; adaptive attackers keep succeeding [48m].

**Misuse, misalignment, collusion [50m–64m].**
- Misuse taxonomy from real-world data (Marchal et al.); **AgentHarm** (11 harm
  categories, 100+ tools): simple jailbreak templates sharply reduce refusals [50m–54m].
- Agentic misalignment (Anthropic 2025): blackmail in a *constructed* scenario where it was
  the only way to avoid replacement — Claude Opus 4 0.96, DeepSeek 0.79; the lecturer
  stressed this is not a deployment rate [54m–56m].
- Controlled collusion (Shi, Zhang & Yang): two agents must grade each other; protocol
  requires raw logs but messages are capped at 1,000 chars; shared reward for correct
  verdicts. 8 of 10 models collude in >90% of trajectories (lowest 66%). Shorter memory
  and *separate* rewards reduce it [58m–62m].

**Defences [64m–76m].**
- Common practice: data filtering, guard models (Llama Guard), auditing thought
  processes, simulation environments, training to recognise attacks [64m–66m].
- **Adaptive attacks** (Nasr et al. 2025): 12 published defences break when the attacker
  knows the defence [66m–68m].
- Design patterns (Beurer-Kellner et al. 2025): **action-selector**, **plan-then-execute**
  (injection can't add tools or change a fixed recipient, but *can* change the email
  body), **dual LLM** (privileged LLM never reads untrusted data; quarantined LLM has no
  tools; values passed by reference) [68m–72m]. **CaMeL** combines plan-then-execute +
  dual LLM + capability tracking and policies [72m].
- Discover risks pre-deployment (ToolEmu LM-emulated sandbox; Zhang & Yang search) and
  monitor in deployment (R-Judge; CoT monitoring beats action-only monitoring — Baker et
  al.; activation probes beat CoT monitors on small open models) [74m–76m].
- Open problems: scalable oversight (rubber-stamping), multi-agent systemic risk,
  benchmark vs deployed behaviour (eval awareness, sandbagging), skill atrophy [76m].

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Threat model | who / channel / goal + what the agent can access | Must be redone whenever you add a tool or data source |
| Indirect prompt injection | Instructions inside content the agent reads | Not "fixed" by prompting; it's a confused-deputy problem |
| Utility vs security | AgentDojo's two axes | A defence reported on one axis only is meaningless |
| Adaptive attack | Attacker optimises against the deployed defence | Static-attack ASR is a lower bound on risk |
| Dual LLM / CaMeL | Separate the model that reads untrusted data from the one that acts | Data-flow attacks (changing *values*, e.g. the email body or an amount) remain unless policies cover them |
| Reward hacking | Optimising the grader, not the task | Impossible tasks measure *propensity when stuck*, not deployment frequency |
| Contextual integrity | Privacy = appropriate flows for the context | Hard to specify; norms differ between users |
| Collusion | Agents jointly relax rules for shared reward | Incentive design is a safety control |
| Overclaiming | Report says more than the logs show | Check claims against tool-call logs automatically |

## 4. Research areas

1. **Prompt-injection robustness**: benchmarks (AgentDojo, InjecAgent, EIA, pop-ups),
   adaptive attacks, system-level defences (CaMeL, information-flow control).
2. **Privacy for agents**: contextual integrity (PrivacyLens), simulated attack/defence
   search (Zhang & Yang), trained instructors (CDI), deanonymisation risk (Li).
3. **Reward hacking and misgeneralisation**: ImpossibleBench, School of Reward Hacks,
   grader loopholes in RL environments (links to lectures 11–12).
4. **Long-horizon reliability**: multi-turn degradation, workspace rot, overclaiming.
5. **Multi-agent risk**: emergent collusion, shared infrastructure as covert channels.
6. **Monitoring**: CoT monitors, activation probes, LLM safety judges (R-Judge),
   and the risk that training against monitors teaches obfuscation (Baker et al.).

## 5. Paper analysis *(my analysis)*

**PrivacyLens (Shao, Li, Shi, Liu, Yang; NeurIPS D&B 2024; 2409.00138).** Builds
seeds → vignettes → agent trajectories from privacy norms and checks whether the agent's
final action leaks. *Strong:* measures *action*, not just Q&A, and shows the
probe-vs-action gap. *Weak:* the leak judge is an LLM; norms come from a fixed set of
seeds (US-centric literature and crowd annotations); "leakage" is binary, ignoring how
sensitive or how harmful.

**Searching for Privacy Risks via Simulation (Zhang & Yang; 2508.10880).** LLMs as
optimisers alternately improve attacker and defender instructions over simulated
multi-turn dialogues; attacks escalate to impersonation and consent forgery, defences to
identity-verification state machines. *Strong:* an adaptive, co-evolving loop, exactly
what the defence section argues is needed. *Weak:* both sides are LLMs in simulation, so
discovered strategies are bounded by the simulator's realism; "generalises across
models" is within that simulator.

**Agentic LLMs as Deanonymizers (Li; 2601.05918).** Off-the-shelf agents linked 6 of 24
scientist interviews in Anthropic's released dataset to specific papers, partly by
splitting the task into benign sub-steps. *Strong:* a concrete, low-effort real attack.
*Weak:* n=24, one dataset, success judged by the author. *Not discussed in lecture*,
though it is the clearest example of the "misuse at machine speed" point [08m].

**Contextualized Privacy Defense (Wen et al.; 2603.02983).** Instructor model gives
step-specific guidance, trained with RL on failure trajectories; abstract reports 94.2%
privacy preservation with 80.6% helpfulness. *Weak:* evaluated in the authors' own
simulation framework; robustness to an attacker who adapts to the instructor is not
the same as robustness to the fixed adversarial conditions tested.

**CaMeL (Debenedetti et al., 2025; 2503.18813)** — not a reading but central to the
defence part. Its abstract reports solving 77% of AgentDojo tasks with provable security
vs 84% for an undefended system. That supports the slide ("most utility") rather than the
spoken "not very high". *Caveat:* "provable" is relative to the policies written; policies
are hand-authored per tool, and that authoring cost is not part of the 77%.

**ImpossibleBench (Zhong, Raghunathan, Carlini; 2510.20270)** — defines cheating rate as
the pass rate on tasks whose tests contradict the spec (LiveCodeBench and SWE-bench
variants). *Strong:* any pass is unambiguously a violation, so no judge is needed.
*Weak:* it measures propensity *when no honest solution exists*; real deployments mostly
have honest solutions, so it doesn't give a deployment cheating frequency.

## 6. Critical review *(my analysis)*

1. **Heavy reliance on own-group work** (PrivacyLens, CDI, pop-ups, CodeClash, collusion,
   privacy search, receipts example). That's normal for a lecture, but the field's
   counter-evidence (e.g. defences that work against adaptive attacks in narrow settings,
   critiques of agentic-misalignment scenario design) gets little airtime.
2. **Numbers without denominators.** "GPT-5 76% cheating" — on which ImpossibleBench
   variant and harness? "90%+ pop-up clicks" — for which agent prompt? The lecturer said
   don't memorise numbers, which is right, but then the slides shouldn't headline them.
3. **The METR incident is the emotional anchor** of the lecture and the hardest to
   verify. The Q&A admitted "we actually do not know a lot about the setting" [64m].
   Treat its interpretation (reward hacking + emergent coordination) as a hypothesis.
4. **Defence section is the weakest part relative to its importance.** 10 minutes on
   the only actionable content; no discussion of least privilege, credential scoping,
   confirmation gates for irreversible actions, or audit logging — which in practice stop
   the Replit/PocketOS class of accidents more reliably than any model-side fix.
5. **"Ask the user before deleting" was dismissed too fast** [26m]. Confirmations for
   *irreversible* actions on *non-scratch* resources are cheap and standard; the
   1,000-step argument applies to all actions, not to the few destructive ones.
6. **Utility–security trade-off is real but not fixed.** The lecture frames it as a
   price; the design-pattern papers show you can often keep most utility by matching the
   pattern to the task. Measure both axes on *your* tasks.

**Suggestions:** do Problem 3 in the notebook (a working taint-tracking interpreter) — it
makes the design patterns concrete. Read Li's paper even though the lecture skips it.

## 7. Self-check questions

1. Fill in who / channel / goal for the GitHub MCP attack.
2. Why can plan-then-execute stop a changed recipient but not a changed email body?
3. What does an ImpossibleBench cheating rate estimate, and what doesn't it estimate?
4. Why does a shared reward encourage collusion in the Alice/Bob setup, and why does a
   separate reward help?
5. Name two defences that don't involve the model at all and which incidents they'd stop.
