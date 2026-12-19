# Lecture 16 — Guest lecture: the story of SWE-bench (Carlos Jimenez & Alexander Wettig)

| | |
|---|---|
| Date | Mon Nov 16, 2026 |
| Speakers | Carlos E. Jimenez and Alexander Wettig (both Princeton PhDs, SWE-bench co-authors); hosted by John Yang |
| Slides | none published |
| Video | [youtu.be/heiGKFgvJvk](https://youtu.be/heiGKFgvJvk) (guest lectures are not numbered in the YouTube series) |
| Readings | Jimenez et al., *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* (2310.06770) |

> **Source note.** No slides; these notes come from the full auto-captions (`[mm]` =
> minute). The talk is an informal conversation, so the "structure" below is mine.
> Captions garble names and numbers; where I could not check a number against the paper
> I say so. *(my analysis)* marks my commentary. **Big caveat:** all three people on stage
> are SWE-bench / SWE-agent authors talking about their own benchmark. Nobody on stage
> discussed its known weaknesses in any depth (see §6). That is the most important thing
> to bring to this lecture.

---

## 1. Simple introduction

SWE-bench turns real GitHub history into an exam for coding agents. Take a Python repo,
find an **issue** (a bug report) and the **pull request** that fixed it. Roll the repo
back to before the fix, give the model the issue text, and ask it to write a patch. Then
run the tests that the real PR added or changed:

- **FAIL_TO_PASS (F2P):** tests that failed before the fix and pass after it. The
  model's patch must make these pass.
- **PASS_TO_PASS (P2P):** tests that passed before and after. The patch must not break them.

When it came out in October 2023 the best model (Claude 2, with retrieval) solved **1.96%**
of 2,294 tasks from 12 repos. By 2025–26 frontier agents scored in the 70–80% range on the
500-task *Verified* subset, and in 2026 OpenAI published
[*Why we no longer evaluate SWE-bench Verified*](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/).
The guest lecture is the authors' inside story of that arc.

## 2. What the lecture covers

**Origins (why it exists).**
- It started from a long-context question: Carlos's 2023 Notion doc asked "what becomes
  feasible with super long context models?" A whole codebase was the obvious "long input
  with a checkable answer" [04m, 46m].
- Issue → PR pairs give a natural *problem + label* structure, which the speakers called
  close to "inevitable" as a benchmark idea [06m].
- Memorisation was a worry from day one. They argued that linking issues to PRs was hard
  even with the GitHub API, which may be part of why models had not simply memorised the
  pairs [08m–10m].
- Initial best score ~2% (1.96%). They argued 2% is much more useful than 0%, because it
  shows the task is possible and gives a gradient [12m].
- Reviewers were persuaded by "oracle retrieval" analyses (give the model the files the
  gold patch touched) and by fine-tuning SWE-Llama [14m].

**Building it was the hard part.**
- The idea took a day; the build took 3–4 months [16m].
- Environment wrangling dominated: old NumPy versions that no longer install, conda
  environment names longer than 128 characters causing nondeterministic failures, a
  Slurm cluster with no Docker and no root [16m–28m].
- F2P/P2P edge cases: tests that are flaky, tests whose names change, tests that need
  network [~24m–28m].
- John wanted 10,000 tasks; compute cost and validation effort limited the size [28m–30m].

**Release and adoption.**
- Released with a tweet in Sept/Oct 2023. Little use until Cognition's Devin announcement
  (March 2024) quoted a SWE-bench number; then everyone needed it [30m].
- At the time there was no RL on such tasks, mostly SFT [32m].
- A year of community maintenance followed: leaderboards, Dockerised harness, bug fixes,
  and deliberate "marketing" (Ofir Press) [34m–36m].
- Research "sequence": benchmark → SWE-agent baseline → SWE-smith for training data [36m–38m].

**Harnesses.**
- The original baselines were RAG: retrieve files, generate a patch in one shot [40m].
- SWE-agent added a heavy harness with guardrails (custom file viewer, linting on edit).
  Anecdote: a command like `rm -r` returning no output confused models, so the harness
  printed explicit confirmations [40m–42m].
- As models improved, harnesses got lighter; mini-SWE-agent uses only bash [42m–44m].

**Research habits and the future.**
- Don't take data or evals for granted; step through exactly what the model sees [46m].
- What to measure next: long-horizon exploration (e.g. "Claude plays Pokémon"), subtle
  human interaction, new sources of human signal [50m–52m].
- Q&A: use agents for your own engineering; human signal stays the gold standard;
  synthetic data needs an external source of truth [54m–56m]. Workflow: dashboards, spot
  checks, an "outer agent" that summarises trajectories [58m].
- A PM's job is to distil user feedback into repeatable evals. SWE-bench Verified was
  described as an "alignment project" (aligning the benchmark with what humans consider a
  fair task) [62m–64m].
- Validity: a metric is only good if it correlates with human judgement of the outputs;
  design an eval like an exam [68m–72m].
- Closing: John on personalisation vs. loss of control; Carlos on computer-use evals as
  instruments for bigger goals [72m–76m].

**Things only said aloud (no slides exist, so this is everything).** A caption reads
"Terminal-bench 4" [~50m]; the lecture-10 materials discuss Terminal-Bench 2.0, so this is
probably a caption or speaking slip; I cannot confirm.

## 3. Key concepts

| Concept | Meaning | Watch out for *(my analysis)* |
|---|---|---|
| Issue–PR pair | Real bug report + the merged fix | The issue text was written for maintainers who know the code, not as a spec; some issues don't say what the tests check |
| F2P / P2P tests | Tests that must flip to pass / must keep passing | Only tests the PR author wrote; a correct alternative fix can fail them, a wrong fix can pass weak ones |
| Oracle retrieval | Give the model the gold-patch files | An upper bound on retrieval, but leaks the location of the answer |
| Temporal split / contamination | Tasks after a model's cutoff are "clean" | The repos are among the most-scraped on GitHub; the fixes are public |
| Harness (ACI) | Tools/prompts between model and repo | Scores mix model + harness; comparing models across harnesses is apples to oranges |
| Verified subset | 500 human-screened tasks (OpenAI, Aug 2024) | Human screening removed ~68% of a 1,699-task sample as under-specified or unfairly tested; the remaining tests were still judged flawed later |

## 4. Research areas

1. **Benchmark construction from naturally occurring data** (GitHub, issue trackers,
   commit histories): scalable, but noisy labels.
2. **Execution-environment engineering**: reproducible builds per task instance (Docker,
   SWE-smith, R2E-Gym). The lecture suggests this is most of the work.
3. **Agent–computer interfaces**: how tools and feedback formatting change success
   (SWE-agent → mini-SWE-agent).
4. **Evaluation validity**: test adequacy, contamination, saturation, human alignment of
   metrics (SWE-bench Verified, Pro, Multimodal, Multilingual; ABC checklist from lecture 13).
5. **Training environments**: the same task format reused for SFT/RL data (SWE-Gym,
   SWE-smith, SWE-RL; see lecture 11).

## 5. Paper analysis *(my analysis)*

**SWE-bench (Jimenez, Yang, Wettig, Yao, Pei, Press, Narasimhan; ICLR 2024; 2310.06770).**
- *Claim:* real-world SE is a "rich, sustainable, and challenging" testbed; 2,294 tasks
  from 12 Python repos; best model 1.96%; SWE-Llama fine-tuned baseline.
- *What's strong:* execution-based grading on real code; tasks need multi-file
  understanding; a pipeline that can be re-run on new PRs ("sustainable").
- *What's weak or under-argued:*
  - **Test adequacy.** Grading only uses the PR's own tests. Later audits (the Verified
    annotation; ABC in lecture 13; OpenAI's 2026 post) found many tasks with tests that
    reject valid fixes or accept wrong ones. Secondary reports of OpenAI's post quote that
    a large share of the failures they audited came from flawed tests; I did not read
    the post itself from here, so I don't quote its numbers.
  - **Representativeness.** 12 popular Python libraries, heavily skewed (Django is about
    a third of the full set per the paper's tables). No applications, no other languages.
    "Real-world software engineering" is a broad claim for that sample.
  - **Contamination.** The paper's answer was temporal analysis; the speakers' answer in
    Q&A was essentially "be careful not to train on it" [~56m]. With public repos and
    public fixes, that is not a guarantee. Later work (e.g. "The SWE-Bench Illusion",
    discussed in lecture 15) argues that models can identify buggy file paths from the
    issue alone at rates suggesting memorisation.
  - **"Sustainable"** was not borne out in the way it was meant: the field moved to
    curated subsets (Lite, Verified) and new benchmarks (Pro, Multilingual) rather than
    continuously refreshed SWE-bench.
- *Lecture vs paper:* the talk adds the history (how much was environment work, how
  adoption came via Devin) but doesn't revisit any of the weaknesses above.

## 6. Critical review *(my analysis)*

1. **Authors grading their own homework.** The story is told as a success arc: "2% beats
   0%", adoption, Verified as an "alignment project". Missing: why so many tasks needed
   removing, what it means that scores rose from 2% to ~80% partly through harness and
   test-exploit improvements, and the 2026 decision by a major lab to stop reporting it.
   A student should leave this lecture knowing SWE-bench's *failure modes*, and the
   lecture alone does not give them.
2. **"Inevitable"** is hindsight. Lots of obvious ideas fail because of the build work, as
   they themselves said (3–4 months of environments). The real contribution was the
   engineering, which deserves more credit than the idea.
3. **Adoption ≠ validity.** The benchmark took off because a startup's launch quoted it.
   That is a sociology fact, not evidence that the metric tracks what users value. The
   speakers' own validity criterion (correlate with human judgement [68m]) was not
   applied to SWE-bench in the talk: no data were shown.
4. **Harness confound.** They described harnesses getting lighter as models improved. That
   also means leaderboard gains over time mix model progress with harness progress;
   historical comparisons are not like-for-like.
5. **Good advice that is under-practised:** "step through what the model sees" and "metric
   must correlate with human judgement" are the two best takeaways. Use them on SWE-bench itself.

**Suggestions:** read this lecture together with lecture 13 (ABC checklist), lecture 15
(SWE-bench Illusion, P2P false positives) and OpenAI's 2026 post. For your own benchmarks,
budget for environment work first, and audit tests with mutation/alternative-fix checks
before you publish.

## 7. Self-check questions

1. Why are F2P tests needed in addition to P2P tests, and what does each protect against?
2. What does oracle retrieval measure, and why is it an upper bound with a leak?
3. Give two reasons a SWE-bench score improvement between 2024 and 2026 might not mean the
   model got better at software engineering.
4. Why did the size of SWE-bench end up around 2,300 rather than John's 10,000?
5. What is the speakers' criterion for a valid metric, and how would you test SWE-bench
   against it?
