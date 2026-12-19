# Lecture 14 — Exercises

★ = check understanding · ★★ = apply · ★★★ = open-ended / research-flavoured

### ★ 1. Verifiable or judgment?
Classify and justify: choosing a database for a startup; fixing a failing unit test;
writing a cover letter; translating a legal clause; picking which feature to build next;
proving a lemma. Which have **partial** verifiers?

### ★ 2. Sandbox scope
Andrew restricted his coding agent's tools to one working directory. List three harmful
outcomes that sandbox prevents and three it doesn't.
<details><summary>Hint</summary>Prevents: deleting files elsewhere, reading secrets in ~, modifying system config. Doesn't: introducing a security bug in the project, leaking data via network if allowed, breaking the build.</details>

### ★ 3. Read the study
Find Bastani et al. (PNAS 2025, "Generative AI without guardrails can harm learning").
Summarise both experimental arms and explain why "AI chatbots are terrible for learning"
is broader than what the study shows.

### ★★ 4. When to switch processes
In Problem 1, add a cost per change (8 vs 800 evaluated examples, $0.01 each) and a
budget. Find the policy "vibe-check until X, then eval-gate" that maximises final accuracy
under a $300 budget.

### ★★ 5. Error-analysis taxonomy
Take 20 failed traces from your project. Label root causes with your own taxonomy. Then
have a classmate label the same traces independently. Compute agreement. What changed
when you reconciled the taxonomies?

### ★★ 6. Goodhart curve
In Problem 3, vary the share of polished-but-wrong candidates (5%–40%) and the judge
correlation ρ. For which settings does best-of-n beat n=1 at all? Propose one change to
the judge that restores monotonic improvement.

### ★★★ 7. Reviewable code as an objective
Design a reward or decoding constraint that makes a coding agent produce shorter, more
reviewable diffs without reducing correctness. How would you measure "reviewability"? How
could it be gamed?

### ★★★ 8. A position paper
Write 500 words for or against: "Students should not review AI-generated code they could
not have written themselves." Use at least one argument from each speaker.
