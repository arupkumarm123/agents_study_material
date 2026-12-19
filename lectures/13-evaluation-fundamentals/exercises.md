# Lecture 13 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Decompose a benchmark
For WebArena, τ-bench and BrowseComp, write down problem statement, environment,
verification (binary/continuous, static/relative) and three protocol parameters a paper
must report.

### ★ 2. Which property fails?
For each, name the "good benchmark" property it violates: (a) set-up takes 11 manual
steps; (b) every frontier model scores 96–98%; (c) tasks are puzzle games nobody does at
work; (d) leaderboard shows only a final score, no trajectories; (e) all tasks come from a
2019 public GitHub crawl.
<details><summary>Hint</summary>Easy to run; challenging/discriminative; natural; interpretable; durable.</details>

### ★ 3. Trustworthy or not?
A paper reports "pass@1 = 71.2%" from the best of 5 runs, with a custom harness, no
budget stated and a model snapshot "latest". List every item on the trustworthy-score
checklist it fails.

### ★★ 4. Elo anchoring
Extend Problem 1: add the same target model to a pool that changes over 6 "months" (two
models replaced each month by stronger ones). Plot the target's Elo over time. Propose an
anchoring scheme that keeps ratings comparable.
<details><summary>Hint</summary>Keep a few frozen reference models in every month's pool and fix their ratings.</details>

### ★★ 5. Build a discriminative subset
Using Problem 2's IRT model, choose 50 items out of 2,000 to minimise SE(θ) over the
range θ ∈ [1, 3] (the frontier). Compare to 50 random items. What happens to SE at θ = −1?

### ★★ 6. Budget curves
For Problem 4, plot success vs turn cap and success vs dollars for both agents. Which
single-number summary (area under the curve, success at a fixed budget, cost to reach X%)
would you put on a leaderboard, and why?

### ★★ 7. ABC audit of your project
Apply the ABC checklist to your course project's eval. Run a null agent and a "lazy"
agent (does the minimum that might look right). Report what they score and what you
changed.

### ★★★ 8. Living benchmark design
Design a SWE-style benchmark that refreshes monthly (SWE-rebench style) **and** supports
longitudinal comparison. How many tasks carry over? How do you detect that a carried-over
task has leaked?

### ★★★ 9. Behaviour benchmark policy
Pick five ambiguous safety prompts (dual-use, medical, security). Write two different
refusal policies and show how the same model scores differently under each. What should a
safety benchmark report so a reader can interpret the number?

### ★★★ 10. When humans can't write harder tasks
The lecture suggests competition might replace static tasks at the frontier. Argue for
and against, using Problem 1's results (pool dependence, non-transitivity) and the
lecturer's own critique of CodeClash.
