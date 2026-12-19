# Lecture 16 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. F2P or P2P?
For each failure, say which test set catches it: (a) the patch fixes the bug but breaks an
unrelated serializer; (b) the patch does nothing; (c) the patch fixes a different bug.
Which of these can slip through *both* sets?
<details><summary>Hint</summary>(a) P2P, (b) F2P. (c) can pass both if the F2P tests are weak — that is a test-adequacy problem, not a grading bug.</details>

### ★ 2. Funnel arithmetic
Using Problem 1's stage rates, how many merged PRs are needed for 500 human-verified tasks
if human screening then keeps 32% of candidates (roughly the Verified keep rate)?
<details><summary>Hint</summary>500 / 0.32 ≈ 1,560 candidates; divide by the ~3.8% pipeline yield.</details>

### ★ 3. Oracle retrieval
Explain in two sentences why an oracle-retrieval score is an upper bound for a retrieval
system but *not* an upper bound for an interactive agent.

### ★★ 4. Rerun policy that can't be gamed
Problem 2's "pass if any rerun passes" rewards patches that add nondeterminism. Design a
policy that keeps the benefit for pre-existing flaky tests but not for new flakiness
(hint: run the *gold* patch the same number of times and compare). Implement it in the
notebook and measure both effects.

### ★★ 5. Alternative-fix audit
For Problem 3, write a procedure that estimates `spec` per task without humans, e.g. by
generating several semantically equivalent rewrites of the gold patch and measuring how
many pass. What can go wrong if the rewriting model is the same model you evaluate?

### ★★ 6. Contamination proxies
Problem 5 stratified by patch size. Propose two more observable difficulty proxies and
show in simulation what happens if the true difficulty driver is *unobserved* (e.g.
"needs domain knowledge").

### ★★ 7. Fixed reference harness
Extend Problem 6 with a third leaderboard entry and compute a "model-only" ranking on
each harness. When do the rankings disagree? Which harness would you choose as reference
and why?

### ★★★ 8. A SWE-bench for your domain
Pick a non-Python ecosystem (e.g. a TypeScript monorepo, a data-pipeline repo with SQL).
Sketch the mining funnel, the hardest environment problem, and how you'd grade tasks that
have no unit tests. Estimate the yield honestly.

### ★★★ 9. Validity test
The speakers' criterion: a metric is valid if it correlates with human judgement of the
outputs [68m]. Design a study with a fixed budget of 40 engineer-hours that tests this for
SWE-bench-style grading. What sample would you draw (passing and failing patches?), what
would humans rate, and what correlation would make you stop trusting the benchmark?

### ★★★ 10. Critique the story
List three questions you would have asked the speakers about SWE-bench's weaknesses, and
say what answer would change how you use the benchmark.
