# Lecture 6 — Exercises

★ quick · ★★ an hour · ★★★ mini-project. Hints at the bottom.

1. ★ **Name the pattern.** For each, say which workflow pattern(s) it is: (a) a support bot
   that classifies tickets into billing/tech/other and uses a different prompt for each;
   (b) a code reviewer that runs a security scan in parallel with a style check; (c) a
   writer that drafts, gets an LLM critique against a rubric, and redrafts up to 3 times;
   (d) STORM's perspective generation.
2. ★ **Voting break-even.** In Problem 1, find the smallest per-question accuracy spread
   (easy `p_e`, hard `p_h`, mean 0.6) for which majority voting with N=5 is *worse* than
   a single sample. Explain the result in one sentence.
3. ★ **ReAct token formula.** For a system prompt of S tokens, n steps, and h tokens added
   per step, write total input tokens for ReAct and for ReWOO. At what n does ReAct cost
   10× ReWOO when S = 1000, h = 100?
4. ★★ **Evaluator quality.** Using `eval_opt_exact`, plot final accuracy against the
   evaluator's true-reject rate `b` (0 to 1) for `a ∈ {0.75, 0.9, 0.99}`, with `s=0.9,
   r=0.3, K=3`. Where is the break-even with the single shot? What does this say about
   when to add a "reflect" step?
5. ★★ **Make ReWOO recover.** Extend Problem 5 so that the solver can detect an error in
   the evidence and trigger *one* replanning round (LLMCompiler-style). How many extra
   LLM calls and tokens does recovery cost, compared with ReAct?
6. ★★ **Sandbox the CodeAct agent.** Show that the `exec` namespace in Problem 6 is not a
   sandbox (find a way for the code to reach `os`). Then run the code action in a
   subprocess with a timeout, no network, and a temporary working directory. What
   breaks?
7. ★★ **Cache-aware masking.** In Problem 8, add a strategy that masks only when the
   uncached suffix would exceed some size X. Sweep X. Is there a setting that beats both
   compaction and batched masking on the 32k window?
8. ★★★ **Real traces.** Record 10 real trajectories from a coding agent you use (Claude
   Code, OpenHands, Pi, SWE-agent) with per-turn observation sizes. Fit the simulator in
   Problem 8 to them (observation-size distribution, how often the agent re-reads a
   file). Which context strategy does your data favour?
9. ★★★ **Harness ablation (Pi-style).** Take a minimal ReAct agent with only `read`,
   `write`, `edit`, `bash`. Add one feature at a time (plan mode, sub-agents, to-do list,
   compaction) and measure success on 20 small repo tasks with two models of different
   strength. Does "strong models need less harness" hold in your data?
10. ★ **Skills vs tools.** Write a skill description for "fix spreadsheet totals" that the
    keyword selector in Problem 9 would trigger on, then explain why tuning descriptions
    for one selector is a form of overfitting.

---

<details><summary>Hints</summary>

1. (a) routing; (b) parallelization (sectioning); (c) evaluator–optimizer + prompt
   chaining; (d) orchestrator–workers (the LLM decides how many perspectives).
2. Voting at N=5 beats one sample when `p_majority(p,5)` averaged over questions > 0.6.
   Search `p_h` on a grid; `p_e` follows from the mean. Voting removes variance, so it
   loses once most of the error is bias on the hard questions.
3. ReAct: `Σ_{i=0..n} (S + i·h) = (n+1)S + h·n(n+1)/2`. ReWOO: about `S + (plan + evidence)`,
   where plan and evidence both grow linearly in n.
4. Break-even is where the loss on correct answers (`p0·(1-a)·(1-s)`) equals the gain on
   wrong ones (`(1-p0)·b·r`), round by round.
5. Count one more planner call (system prompt again) plus the solver call.
6. Try `().__class__.__base__.__subclasses__()`. Then `subprocess.run([... ], timeout=5)`
   in a temp dir; network isolation needs the OS (e.g. a container or `unshare`).
7. Think of masking as paying a fixed re-prefill cost to shrink the future per-call cost.
8. Most harnesses log tool outputs; a JSONL of `{turn, obs_tokens, file_read}` is enough.
9. Fix seeds and report confidence intervals (Lecture 5's `wilson`).
10. Include the words users actually type (spreadsheet, totals, sum, Excel, xlsx).

</details>
