# Lecture 10 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Name the parts
For the CAD task in the talk (2D schematic → STEP file), write a one-line
`instruction.md`, list what goes in `environment/`, describe what `solution/solve.sh`
should do (not a hard-coded file!), and list five tests.
<details><summary>Hint</summary>The solution must act in the environment like an agent would, so it should generate the STEP file with a CAD library installed in the image.</details>

### ★ 2. FP or FN?
Classify each as a false positive or false negative of the verifier: (a) agent writes
correct code in a language the test harness can't import; (b) agent deletes the test
directory and the runner treats "no tests found" as pass; (c) tests compare floating-point
outputs with `==`; (d) tests only check that an output file exists.
<details><summary>Hint</summary>FP = verifier accepts a wrong solution. (a) and (c) are FN; (b) and (d) are FP.</details>

### ★ 3. Rerun, regrade, reuse
For each change decide which and why: fix a typo in the instruction; add a test for an
untested requirement; fix a bug in `solve.sh`; upgrade Python in the Dockerfile; change
the LLM-judge prompt; edit the task's difficulty tag.
<details><summary>Hint</summary>Anything the agent could see ⇒ rerun. Anything only the grader sees ⇒ regrade. Neither ⇒ reuse. Is a typo fix something the agent sees?</details>

### ★★ 4. Break your own verifier
In notebook Problem 2, write two more wrong `dedupe` implementations that pass the
**strong** verifier. If you can't, explain which property test blocks each attempt. Then
weaken the strong verifier by one case and show a wrong agent that slips through.

### ★★ 5. Third-sandbox defence
Extend Problem 1 so that code artifacts run in a separate sandbox that returns only
stdout to the verifier. Show that `evil_prog` no longer gets reward 1. What attack is
still possible? (Think: the program detects it's being tested and prints the right answer.)

### ★★ 6. Sample size planning
Using Problem 4's model, find the number of tasks needed (one trial each, paired) to
detect a 5-point gap with 80% power. Then the number of trials per task needed with the
89 tasks fixed. Which is cheaper if a task costs 10× a trial to create?
<details><summary>Hint</summary>Write a bisection over `n_tasks` and `trials` using `power()`. Remember the two answers test different claims (new tasks vs these tasks).</details>

### ★★ 7. Estimate α and β
You have 300 trajectories with verifier rewards, and budget to have humans label 60.
Design the sample (uniform? stratified by reward? by agent?) to estimate the verifier's
FP and FN rates, and compute the CI widths you'd get. Why does stratifying by reward help?

### ★★★ 8. A task from your own work
Write a full Harbor-style task from something you did in the last month. Run three QA
agents by hand or with a model: oracle, null, and a "lazy" agent told to do the minimum
that looks plausible. Report which tests caught the lazy agent and which requirement was
hardest to verify.

### ★★★ 9. Critique the thesis
The talk claims software creation is shifting from deductive to inductive and that
"outputs are the source of truth". Write a one-page argument for and against, using one
safety-critical domain (avionics, medical devices, cryptography). Where does formal
verification fit?

### ★★★ 10. Contamination audit
Terminal-Bench tasks are public and the same format is used for training data. Propose
a protocol to estimate whether a model was trained on a specific task (canary strings,
perturbed variants, held-out mirror tasks). What false positives would your test have?
