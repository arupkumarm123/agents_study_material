# Lecture 18 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Place it on the timeline
Order and name the key idea each introduced: SWE-agent, HumanEval, NL2Bash, InterCode,
mini-SWE-agent, SWE-bench, CodeBLEU, ProgramBench.

### ★ 2. Which observation?
For each limitation, name the lecture's "observation" that addresses it: (a) a program
that differs by one character from the reference gets a high score; (b) the model gets
one shot without running its code; (c) tasks are LeetCode-style functions.

### ★ 3. pass@k by hand
A task is solved in 3 of 10 samples. Compute pass@1, pass@5 and pass^2 with the unbiased
estimators.
<details><summary>Hint</summary>pass@5 = 1 − C(7,5)/C(10,5) = 1 − 21/252 ≈ 0.917. pass^2 = C(3,2)/C(10,2) = 3/45.</details>

### ★★ 4. Better edit guard
Extend Problem 3: after an edit, show the model a ±3 line window of the result and run a
small test subset. How many of the "silently broke contract" edits does each addition
catch? What does it cost in tokens per edit?

### ★★ 5. Selector budget
In Problem 2, a selector that runs generated tests costs 0.3 of a rollout per candidate.
For a fixed compute budget of 30 rollout-equivalents, find the best split between
sampling (n) and selection quality.

### ★★ 6. Measure the imitation effect
Design an experiment to estimate α from Problem 5 for a real model: inject synthetic
failed actions into otherwise successful trajectories and measure the error rate of the
next action. What confounds should you control?

### ★★ 7. Process reward without the hack
The lecture's example: reward per documentation line → the model writes paragraphs [32m].
Design a process reward for "document your code" that is harder to game, and say how
you'd test it against an RL policy that tries to exploit it.

### ★★★ 8. The model consumes the harness
Propose an experiment that tests the claim that post-training on many harnesses makes
the harness unimportant: which models, which harnesses, which tasks, and what result
would refute it? Include long-horizon tasks.

### ★★★ 9. Design an artifact eval
Following the "code as the action space for any artifact" thesis [76m], design a benchmark
where the output is not code (e.g. a chart, a 3D scene, a short animation). How do you
grade it without an LLM judge, or how do you validate the judge (lecture 15)?

### ★★★ 10. Verify the headline
The lecture states SWE-bench reached "98%" per a model card [72m]. Find the primary
source, determine which subset and harness it refers to, and reconcile it with OpenAI's
2026 decision to stop reporting SWE-bench Verified because of flawed tests. What would a
98% score on a benchmark with known broken tests imply?
