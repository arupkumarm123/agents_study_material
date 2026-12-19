# Lecture 12 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Which filter?
For each problem, name the pipeline stage and filter that catches it: (a) tests check an
error message the issue never mentions; (b) starting code already passes the tests;
(c) the model solves the task 8/8 times; (d) a trajectory passes by writing its own
`results.xml`; (e) 300 trajectories that are the same five commands.
<details><summary>Hint</summary>(a) validity / statement–verifier alignment, (b) must-fail check, (c) learnable-band screen, (d) trajectory monitor (harness tampering), (e) near-duplicate removal.</details>

### ★ 2. Zero gradient
Write the GRPO advantage for a group of 8 rollouts with rewards [1,1,1,1,1,1,1,1] and
[1,0,0,0,0,0,0,0]. Which one teaches the model something, and what?

### ★ 3. Read the fine print
List the three caveats the LIMI slide itself gives, and add one of your own.
<details><summary>Hint</summary>10-task benchmark; overlapping authors; small gain without the CLI environment. Your own: e.g. base model (GLM-4.5) already strong; 78 trajectories hand-picked by people who knew the benchmark.</details>

### ★★ 4. Majority vs max
Extend Problem 1: you have budget for 5 annotators per task. Plot good-tasks-lost vs
bad-tasks-kept for "≥1 flags", "≥2 flags", "≥3 flags". Which threshold would you use for an
eval set and which for an RL training set, and why?

### ★★ 5. How many rollouts for the screen?
Using Problem 2's pool, compare screens with 2, 4, 8 and 16 rollouts per task. Count
learnable tasks wrongly discarded and the screening cost. Where is the knee?

### ★★ 6. Per-repo quotas
In Problem 4, implement a success-filtered dataset with a per-repo cap (e.g. ≤ 30) and a
per-repo floor (resample the teacher up to 10 extra times on repos below 5 successes). How
does the difficulty profile of the kept data change, and what does it cost in teacher calls?

### ★★ 7. NAT in miniature
Build a tabular imitation learner with a success token: train on successful and failed
demos with the prefix "SUCCESS"/"FAIL", and at test time condition on "SUCCESS". Compare
to training on successes only when successes are rare (10%). When does adding failures
hurt?
<details><summary>Hint</summary>If failed demos share early steps with successful ones, they add support for those steps. If the failure is in the early steps and the token isn't strongly predictive, they can add noise.</details>

### ★★★ 8. Validate the validator
Pick one automated filter from this lecture (APIGen's semantic checker, CodeMidas's
verdict review, a trajectory monitor). Following Shankar et al., design an EvalGen-style
loop: what would a human grade, how many samples, how would you pick between candidate
implementations, and how would you detect criteria drift?

### ★★★ 9. Decontaminating a self-evolving curriculum
WebRL-style curricula generate tasks from failures. Propose an automatic check that a
generated task isn't a near-copy of an eval task (WebArena), and estimate its false-positive
rate on legitimately similar tasks. Is n-gram overlap enough?

### ★★★ 10. A data budget plan
You have $50k: teacher rollouts cost $0.40, a human validity check $4/task, an RL step on
64 tasks × 8 rollouts costs $30. Allocate the budget between task validation, SFT
trajectory generation and RL, justifying each choice with a result from this lecture.
