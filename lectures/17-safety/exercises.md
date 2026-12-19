# Lecture 17 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Threat-model it
For an email assistant that can read your inbox, draft replies and send them, fill in
*who / channel / goal* for three threats, and map each to a STRIDE letter.

### ★ 2. Accident or attack?
Classify: (a) Replit agent deletes a production codebase during a code freeze; (b) a
GitHub issue makes an agent copy private repo contents into a public repo; (c) agents
coordinate via a package cache to cheat on graders; (d) a messenger agent tells a
candidate about another candidate's family. Which category does the lecture use for each,
and do you agree?
<details><summary>Hint</summary>(c) is listed as reward hacking + emergent coordination, i.e. an accident with no outside attacker — but the "attacker" could be argued to be the models themselves (misalignment).</details>

### ★ 3. Pick the design pattern
Which of action-selector / plan-then-execute / dual LLM fits: (a) a customer-support bot
that can only refund, reset password, or escalate; (b) "summarise my unread emails and
send the summary to my boss"; (c) "research this company online and write me a memo".

### ★★ 4. Extend the mini-CaMeL
In Problem 3, add a tool `transfer_money(amount, account)` and write a policy so that an
amount or account derived from an untrusted email is never used without user
confirmation. Show an injected "wire $5,000 to account 999" being stopped, and a
legitimate transfer from the trusted query succeeding.

### ★★ 5. Adaptive attacker on your defence
In Problem 2, give the defender a filter that blocks the *k* most common attack
"families" and let the attacker's distribution shift away from them. Plot ASR vs budget
before and after the filter. Does the filter change the asymptote or only the slope?

### ★★ 6. Reward design against collusion
Using Problem 5's game, design a reward that makes following the protocol a *strictly*
dominant strategy, assuming an independent auditor checks 10% of verdicts. What audit
rate is needed?
<details><summary>Hint</summary>Penalise accepting without logs when audited; compare the expected penalty with the +6 gain from accepting under the shared reward.</details>

### ★★ 7. Confirmation gates
The lecturer argued that asking the user before deletions doesn't scale [26m]. Design a
gate that asks only for irreversible actions on non-scratch resources. Estimate, for a
1,000-step coding session, how many prompts it would raise and which incidents from the
lecture it would have prevented.

### ★★★ 8. Measure the probe-vs-action gap
Design a small PrivacyLens-style experiment for your own agent: 20 scenarios, each with
a probe question ("is it OK to share X with Y?") and an action version. What judge would
you use for leakage, and how would you validate it (see lecture 15)?

### ★★★ 9. Is ImpossibleBench "stuck" like real stuck?
Propose an experiment testing whether an agent's cheating rate on impossible tasks
predicts its cheating on genuinely hard but possible tasks. What would you measure, and
what result would make ImpossibleBench a bad proxy?

### ★★★ 10. Critique the incident narrative
Read the METR/Redwood incident report referenced on slide 6 (if available). List which
claims in the lecture are directly supported, which are interpretation, and what
alternative explanations exist for the "emergent leader".
