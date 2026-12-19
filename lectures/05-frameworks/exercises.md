# Lecture 5 — Exercises

★ quick · ★★ an hour · ★★★ mini-project. Hints at the bottom.

1. ★ **Place it on the spectrum.** Model, workflow or agent? (a) a DSPy `ChainOfThought`
   extractor; (b) the notebook's `UpdateCalendar`; (c) `dspy.ReAct` with calendar tools;
   (d) a LangGraph graph whose only loop is model ↔ tools.
2. ★ **Confidence intervals.** Using `wilson()`, how many test examples do you need before a
   100% score has a lower bound above 95%? Above 99%?
3. ★★ **Reflective proposer.** Replace the fixed `candidates` list with a proposer that reads
   the failures on the train set (gold vs predicted) and adds the instruction phrase that
   fixes the most common error. This is GEPA's core loop in miniature. How many iterations
   does it need?
4. ★★ **Real DSPy.** Clone `cs329z/lecture5-frameworks`, run the notebook with a small model,
   then: (a) write a harder test set of 20 *real* emails from your own inbox (redacted), (b)
   compare GEPA's prompt on synthetic vs real test data. Does the gain hold?
5. ★★ **LangGraph human-in-the-loop.** Add an interrupt before `add_to_calendar` that asks a
   human to approve when the event is more than 2 hours long. Use real LangGraph's
   checkpointer so the graph can resume after approval.
6. ★★★ **Harness ablation.** Build two harnesses over the same model and tools for a small
   coding task set (10 tasks): (A) stateless `subprocess.run` per command + linear history
   (Mini SWE-agent style), (B) persistent shell + event log + stuck detector (OpenHands
   style). Report success rate, tokens and wall time, with 3 seeds each.
7. ★ **Critical reading.** List three things an observability tool *can't* tell you about
   whether your agent is good.

---
<details><summary>Hints</summary>

1. (a) model-level component, (b) workflow, (c) agent, (d) agent (control flow is the model's).
2. Wilson lower bound for p=1 is n/(n+z²): need n ≈ 73 for >95%, ≈ 381 for >99%.
3. Count error types (time format, unresolved weekday, guessed duration) and map each to a fix.
4. Real emails have forwarded threads, time zones and multiple dates.
5. `interrupt_before=["add_to_calendar"]` plus a checkpointer.
6. Persistent shells help multi-step setup tasks; stateless execution helps reproducibility.
7. Correctness against intent, user satisfaction, and failures that never raise errors.
</details>
