# Lecture 19 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Reactive or proactive?
Classify and justify: (a) an autocomplete that suggests the next word; (b) a calendar app
that notices a meeting request in email and offers to add it; (c) a coding agent that
runs only when you type a task; (d) a nightly agent that summarises your inbox.

### ★ 2. Threshold by hand
B = 4, C_FP = 1, C_miss = 0. What is the interrupt threshold? What if C_FP = 4? Interpret.
<details><summary>Hint</summary>P* = C_FP/(B + C_FP + C_miss): 0.2 and 0.5.</details>

### ★ 3. Map the components
For OpenClaw as described in the lecture, name the trigger, the interrupt gate (if any),
the feedback channel, and where permissions are enforced.

### ★★ 4. Calibrate the user model
Extend Problem 1: generate 500 logged (p̂, accepted) pairs from the overconfident model,
fit isotonic or Platt calibration, and measure how much utility you recover.

### ★★ 5. Asymmetric timing metric
Design a timing metric for Problem 3 that credits early help but penalises interrupting
someone who is in focus. Show how agent rankings change under your metric.

### ★★ 6. Proposition memory
Implement a proposition store where each proposition has evidence timestamps and a
type-specific half-life (habits: long; moods: short). Test it on Problem 5 with two
propositions of different types. When should the agent ask the user instead of updating?

### ★★ 7. Privacy budget
Suppose each additional context source (email, calendar, screen, messages, location)
raises suggestion value but also exposure. Define a simple exposure score using
contextual-integrity norms and find the source set that maximises value under an
exposure budget. Which sources are worth it?

### ★★★ 8. Evaluate GUM's privacy audit
GUM runs an LLM contextual-integrity check before storing observations. Design an
adversarial evaluation (lecture 17 style) with injected content on screen. What attack
success rate would make you disable automatic observation?

### ★★★ 9. Whose agent?
A platform deploys a proactive agent whose gate is trained on acceptance and purchases.
Propose an audit (logs, metrics, user studies) that would detect the gate optimising for
the platform rather than the user, using Problem 6 as a starting point.

### ★★★ 10. Does better prediction help?
Design a study testing whether improving next-action prediction (LongNAP-style) leads to
better proactive *help*, not just better prediction scores. What is the outcome measure,
and how do you avoid the Problem 3 proxy trap?
