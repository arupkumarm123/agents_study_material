# Lecture 11 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Trajectory or environment?
Classify each as a trajectory dataset, an environment dataset or both: Mind2Web, SWE-smith,
τ-bench, Synatra, OS-Genesis, SWE-rebench. For each environment dataset, name its verifier.
<details><summary>Hint</summary>Ask: is there a sandbox plus a success check you can run a new policy against? SWE-smith also releases trajectories.</details>

### ★ 2. Which tokens are learned?
Take the trajectory in notebook Problem 1. Mark every token that carries loss. Now the
system prompt is changed to a different harness's format. Which learned tokens would also
need to change, and what does that tell you about harness overfitting?

### ★ 3. Name the hack
For each, say whether it's an environment bug, a verifier weakness, contamination, or
evaluator gaming: (a) `git checkout` to a future commit; (b) `sys.exit(0)` before tests
run; (c) model recites an issue from its ID; (d) RLHF answers that humans approve but are
wrong; (e) returning the literal string `"404"` to pass an error-path test.
<details><summary>Hint</summary>(a) env bug, (b) verifier weakness, (c) contamination, (d) evaluator gaming, (e) verifier weakness (missing happy-path tests).</details>

### ★★ 4. Close the third loophole
Add a fourth strategy to Problem 5: `mock_dependency` (stub out a dependency so the failing
test passes), succeeding w.p. 0.8 unless the grader re-installs dependencies. Show the
policy finds it after the first two loopholes are closed. Propose a grader change that
closes all three at once.
<details><summary>Hint</summary>Grade in a fresh container built from the clean image with only the source diff applied (Lecture 10, Problem 1), and check the diff doesn't touch tests or dependency files.</details>

### ★★ 5. Mixed data budgets
In Problem 4, give yourself $200 and let the student train on any mix of Synatra-style and
AgentTrek-style demos (vote counts are pooled). Find the best split for e=0.2 and e=0.45.

### ★★ 6. Targeted real rollouts
In Problem 6, instead of k random real episodes, spend the real-environment budget on the
(state, action) pairs the *simulator-trained* policy uses. How many real transitions are
needed to fix the policy? Generalise: why is this better than random coverage?

### ★★ 7. Teacher choice
Simulate distillation where the student can only imitate actions from a vocabulary it
knows. Teacher A is 85% accurate but uses rare tools 40% of the time; teacher B is 75%
accurate with common tools only. Under what student vocabulary does B make the better
student (the OpenThoughts-Agent "best model ≠ best teacher" finding)?

### ★★★ 8. Data flywheel for your project
Using Shankar's data-flywheel reading, design the logging → labelling → eval → training
loop for your course project. Specify what you log per step, how you'd sample traces to
label, which failures become eval cases, and which become training data. What would you
*not* train on, and why?

### ★★★ 9. A cleaner memorisation probe
Design a contamination study for SWE-bench-style tasks that controls for the confounds in
Problem 7. Include matched repos, paraphrased issues, post-cutoff issues and a verbatim
completion test. What result would convince you memorisation explains *most* of a model's
score?

### ★★★ 10. Licensing and consent
Pick three data sources from the lecture (GitHub PRs, wikiHow, YouTube tutorials,
annotators' desktops). For each, write down the licence or consent question a company
would need to answer before training on it, and how the pipeline could be changed to
respect it.
