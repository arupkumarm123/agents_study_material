# Lecture 15 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Pick the grader
For each task choose code, human, or LM judge (or a combination) and justify: (a) "find the
CEO of company X in 2019"; (b) "refactor this module for readability"; (c) "write a cover
letter for this job"; (d) "cancel the user's order if eligible"; (e) "build a playable Snake
game in the browser".

### ★ 2. Compute the metrics
An agent runs a task n=6 times with c=2 passes. Compute pass@1, pass@3, pass^1, pass^2 with
the unbiased estimators.
<details><summary>Hint</summary>pass@3 = 1 − C(4,3)/C(6,3) = 1 − 4/20 = 0.8. pass^2 = C(2,2)/C(6,2) = 1/15.</details>

### ★ 3. Name the bias
(a) A judge rates its own model family's answers higher; (b) prefers the answer labelled
"A"; (c) prefers longer answers; (d) gives higher scores to answers with markdown headers.
Which ones can length control fix?

### ★★ 4. Swap-and-tie costs
In Problem 2, the fix doubles judge calls. Design a cheaper protocol (e.g. swap only when the
first verdict's margin is small, using judge log-probabilities) and measure its bias/cost.

### ★★ 5. Self-preference
Simulate two model families whose outputs carry a family "style" feature. Give the judge a
bonus for its own family's style. How large must the bonus be to flip a leaderboard, and how
would a cross-family judge panel help?

### ★★ 6. Judge validation plan
For your HW2 task, write the plan: how many human labels, how sampled (stratified by judge
verdict?), which statistic (κ, per-class recall), and what threshold makes you trust the judge.

### ★★ 7. Combine graders properly
Extend Problem 6 with a third grader: a human spot-check on 5% of judge-passed items. Estimate
the judge's false-positive rate from the spot-check and correct the reported pass rate.

### ★★★ 8. Agent-as-a-judge for a web artefact
Design an agentic judge for "build a to-do app": what it explores, what it records as
evidence, and which requirements it checks. How would you measure its agreement with humans
and avoid the judge being fooled by a UI that looks right but doesn't persist data?

### ★★★ 9. Training against a judge
Using Problem 3's judge as an RL reward, simulate a policy that can choose answer length.
Show it learns to pad. Then train against the length-controlled score. Which other exploits
remain open?
