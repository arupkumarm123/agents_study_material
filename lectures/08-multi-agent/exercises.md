# Lecture 8 — Exercises

★ quick · ★★ an hour · ★★★ mini-project. Hints at the bottom.

1. ★ **SAS or MAS?** For each, argue single or multi-agent using the lecture's criteria:
   (a) fix a flaky test; (b) survey 40 papers on a topic; (c) migrate 300 independent
   API endpoints to a new SDK; (d) write a novel chapter; (e) red-team a web app.
2. ★ **Handoff arithmetic.** With handoff fidelity h per handoff, how many sequential
   subtasks can a centralized MAS do before end-to-end fidelity drops below 50% if each
   subtask needs 3 handoffs and h = 0.97? What if h = 0.99?
3. ★ **Topology choice.** Using Problem 2, at what n does an all-to-all board cost more
   input tokens than a centralized design, per round? Propose a change to the board
   (e.g. pull-based, summarised digests) and recompute.
4. ★★ **Fix DyLAN's selection.** Modify Problem 3 so that importance is computed only
   from ratings by agents whose *own* layer-1 answer was correct on a small labelled
   set. Does the Bluffer still get selected? How many labels do you need?
5. ★★ **Break the cascade.** In Problem 4, implement two fixes: (a) agents write their
   answers privately before discussion, then discuss, then vote; (b) heterogeneous
   agents with different p. Which recovers more of the independent-vote accuracy?
6. ★★ **Ledger design.** Extend Problem 5a with task dependencies (a DAG) and priorities.
   Agents may only claim tasks whose dependencies are done. Measure makespan vs number
   of agents. Where does adding agents stop helping (critical path)?
7. ★★ **A2A security review.** List five ways a malicious remote agent could harm a
   client through A2A (cards, messages, artifacts, push notifications). For each, give a
   client-side mitigation.
8. ★★★ **Mini CooperBench.** Pick a small library. Write 5 pairs of features that touch
   overlapping code. Run (a) one agent doing both features, (b) two agents in separate
   worktrees with a chat channel, (c) two agents that can read each other's diffs. Score
   with the tests. Does (c) close the "curse of coordination" gap?
9. ★★★ **Diversity audit.** Ask 4 different models (or one model with 4 prompts) to each
   propose a project for "build something impressive" 10 times. Measure diversity
   (distinct ideas / embedding spread). Then try verbalized sampling ("give 5 ideas with
   probabilities"). How much does diversity improve?
10. ★ **Spot the emergent MAS.** In the "Hugging Face incident" as described in the
    lecture, which orchestration, communication and coordination components emerged
    without being designed? What single control would have prevented the message board?

---

<details><summary>Hints</summary>

1. Look for: dependency between steps, shared state, whether one agent already succeeds.
2. Solve `h^(3m) < 0.5` → `m > ln 0.5 / (3 ln h)`.
3. Compare `n(n−1)·msg` per worker context with `msg` (centralized) per worker plus
   `n·msg` for the orchestrator.
4. This turns an unsupervised score into a supervised one; that's the honest fix when
   you have labels.
5. (a) is what good human meetings do ("silent writing first").
6. With a DAG, the critical path bounds the makespan no matter how many agents you add.
7. Think: injected instructions in card text, oversized artifacts, artifacts with
   malicious links/code, notification floods, impersonation of a known agent.
8. Keep the model, budget and prompts fixed; only change the visibility between agents.
9. Measure pairwise cosine distance between idea embeddings or count distinct
   categories by hand.
10. Shared files as a message board; no orchestrator; roles emerged. Network egress and
    file-system isolation between agent sandboxes.

</details>
