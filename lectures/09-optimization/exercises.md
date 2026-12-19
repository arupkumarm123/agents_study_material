# Lecture 9 — Exercises

★ quick · ★★ an hour · ★★★ mini-project. Hints at the bottom.

1. ★ **Three pillars.** For a support-ticket router, list the system, data and metric you
   would need before optimizing. What hidden intent might the metric encode that the
   prompt doesn't?
2. ★ **Winner's curse.** Using Problem 1, how many dev examples do you need so that the
   winner among 20 prompts is overstated by less than 1 point on average?
3. ★ **GRPO by hand.** Compute GRPO advantages for rewards [0.9, 0.9, 0.1, 0.1, 0.1]
   with and without dividing by the std. Which prompts does std-normalisation up-weight?
4. ★★ **Faithful bootstrapping.** In Problem 2, add an LLM-judge check on the rationale
   that rejects unfaithful traces with probability 0.7 (and wrongly rejects good ones
   with probability 0.1). Does test accuracy improve? Is the judge worth its cost?
5. ★★ **Make Pareto selection win.** Design a task world for Problem 4 where GEPA-style
   Pareto selection beats greedy (hint: deceptive landscapes or multi-module programs
   where merges combine modules). Explain what property of the world made the difference.
6. ★★ **Sparse RL.** Rerun Problem 6 with V = 16 and T = 8. How do the three methods
   compare now? Add a short SFT warm start before RL. How much does it help?
7. ★★ **Real DSPy.** Optimize a small DSPy program (e.g. the Lecture 5 calendar
   extractor) with `BootstrapFewShotWithRandomSearch`, `MIPROv2` and `GEPA` on the same
   train/dev split. Report held-out accuracy with Wilson CIs, rollouts used, and final
   prompt length. Do the rankings match the papers?
8. ★★★ **Prompts vs weights.** For a small open model (≤ 3B), compare (a) GEPA, (b) SFT on
   200 teacher traces, (c) both (BetterTogether-style) on one task. Plot accuracy against
   number of rollouts/examples. Where do the curves cross?
9. ★★★ **Guard an auto-research loop.** Build a minimal auto-research agent for a tiny
   training script (e.g. a 2-layer MLP on a toy dataset). Add guards: fixed eval seeds
   the agent can't edit, re-measurement of incumbents, a held-out final check, and a
   diff filter that flags changes to seeds or eval code. Report what the agent tried to do.
10. ★ **Clipping.** Explain in two sentences why PPO clips the probability ratio rather
    than the reward, and what goes wrong without it.

---

<details><summary>Hints</summary>

1. System: router prompt/model. Data: labelled historical tickets. Metric: routing
   accuracy plus a cost for escalations. Hidden intent: e.g. "billing disputes always go
   to humans".
2. Sweep n with K = 20 and read off where optimism < 0.01.
3. Mean 0.42, std ≈ 0.39. Groups with small std get large z-scores even for tiny reward
   differences.
4. Compare test accuracy and the number of LM calls the judge adds.
5. Let a rule help only when combined with another rule that, alone, hurts the average.
6. With V = 16, a uniform policy almost never succeeds, so almost every RL group is dead.
7. Keep the same LM and budget across optimizers; use `dspy.Evaluate` on a held-out set.
8. Use the same teacher for SFT traces and for GEPA's reflection model if possible.
9. Log every diff; reject diffs touching `seed`, the eval split, or the metric code.
10. Large ratio changes from a single noisy advantage would move the policy far from
    where the samples came from, making the gradient estimate invalid and training unstable.

</details>
