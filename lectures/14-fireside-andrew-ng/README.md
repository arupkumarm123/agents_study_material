# Lecture 14 — Fireside Chat with Andrew Ng (hosted by Diyi Yang)

| | |
|---|---|
| Date | Mon Nov 9, 2026 |
| Speakers | Andrew Ng (DeepLearning.AI, Coursera, Stanford adjunct), host Diyi Yang |
| Slides | none |
| Video | [youtu.be/aDHf1r6ZZRA](https://youtu.be/aDHf1r6ZZRA) |
| Readings | none assigned |

> **Source note.** A conversation, not a lecture: no slides, no readings. Everything here
> comes from the YouTube captions (`[mm]`), which have several `[INAUDIBLE]` gaps (e.g. the
> name of a learning app and a model version at `[50m]`). Opinions are the speakers'; I
> mark where they are contested by evidence. *(my analysis)* marks my commentary. This
> is the one lecture where the "papers" section is mostly my own fact-checking.

---

## 1. Simple introduction

Andrew Ng's core message is practical: **what separates teams that build good agentic
workflows is a disciplined error-analysis and evals process**, and knowing when to switch
from quick-and-dirty prototyping to rigorous, eval-gated development. The second theme is
**verifiable vs judgment tasks**: AI improves fastest where answers can be checked
automatically (code, maths), and much more slowly on judgment tasks (architecture,
product, marketing decisions), so humans keep a large advantage there. Diyi Yang pushes
back on two points: whether humans should still review AI-written code, and whether
learning with AI is as bad as Andrew says.

## 2. What was discussed

**Process beats cleverness** `[00m–08m]`
- Experienced AI people give remarkably correlated advice on what to try next, evidence
  that agent engineering "is not random".
- Two failure modes: teams that only prototype (0 → 80% quickly, then bounce between
  improvements and regressions and never reach production) and teams that only know
  heavyweight processes (too slow to explore). The skill is evolving from one to the other.
- Agents are less predictable than traditional software, so build a quick harness
  (bash + sandbox + guardrails) and **see where it fails** before investing (e.g. don't
  spend three months on tools if memory compaction is the real bottleneck). Anecdote: an
  API rate-limited far below its documented limit, only discoverable empirically.

**Is ML elegant?** `[08m–14m]` Diyi: classical ML is principled, agents feel like a black
box. Andrew: practical ML was always messy engineering; deep learning was once criticised
as "an empirical mess". Agents are easiest to debug when automating **something humans
already do**, because you can compare each step to what a person would have done.
Automation is most interesting for doing things 1000× faster or more, not just cost cutting.

**Verifiable vs judgment tasks** `[14m–20m]`: intelligence is jagged. RL gyms and
automatic grading make verifiable tasks far easier to train and benchmark; judgment tasks
need experts, imperfect reward functions and reward-hacking fixes. Because benchmarks focus
on verifiable tasks, society overgeneralises (Watson, Deep Blue, AlphaGo all generalised
less than expected).

**Learning and skill atrophy** `[20m–28m]`: Andrew: "AI chatbots are terrible for learning";
cites a UPenn study with 17% lower closed-book exam scores for students who used a
chatbot; argues the loss compounds for adults. STEM education must shift toward judgment.
Announces work on LearnVector (personalised AI learning). Diyi: AI should also help humans
learn, understand and oversee what it produces.

**Should we still write and review code?** `[28m–44m]` Andrew has stopped writing code by
hand and mostly stopped reviewing it by eye; he relies on testing, statistical guarantees,
guardrails and **deterministic sandboxing** (tools restricted to one working directory).
He reports real incidents: permanently deleted data, and a test back door left in a
production site. Diyi disagrees: agents' failures are hard to anticipate (an example of a
generated site telling a user their password matched another user's), and code bases
reviewed only by agents may degrade. They converge partly: review when stakes are high and
code is small; agents write far longer code than humans (Diyi), and shorter code would help
both human and AI reviewers; Andrew notes providers may have an incentive toward token burn.
"Vibe coding" on his team is "almost always followed by 'without understanding'":
fundamentals let you see which trade-offs exist and prompt for them.

**Academia and resources** `[44m–46m]`: under-resourced, but productive; worried about
research funding cuts.

**Q&A** `[46m–70m]`: open-weight models will survive unless "stifling regulation" passes
(he calls some safety arguments regulatory capture); knowledge gaps from frontier hype
close fast (prompt engineer as a job "was a dumb idea"), implementation know-how gaps last
a decade; AI-native teams are more than AI-native individuals; biggest risk for young people
is giving up; discipline-specific AI practice matters; AI-generated writing is detectable by
experts and lacks clear thinking ("on subjects I'm an expert in... this is terrible").

## 3. Key ideas

| Idea | Andrew's claim | Watch out for *(my analysis)* |
|---|---|---|
| Error analysis | The main differentiator of strong teams | Needs traces and labels: cost is real |
| Quick vs rigorous | Evolve continuously from one to the other | No rule given for *when* to switch |
| Human-reference tasks | Easier to debug | Bias toward automating what's already done |
| Verifiable vs judgment | Big and underrated gap | Many judgment tasks have partial verifiers |
| Sandboxing over review | Deterministic guarantees beat reading code | Sandboxes bound damage, not correctness |
| Chatbots and learning | "Terrible for learning" | Evidence shows *unguarded* use harms; guided use can not |
| Fundamentals | Needed to steer agents | Agrees with Diyi; also the course's premise |

## 4. Research areas raised

- **Eval-driven development** for agents: when to move from vibe checks to CI regression
  evals; cost-effective error analysis.
- **Training on judgment tasks**: reward models for unverifiable domains, expert labelling,
  reward hacking.
- **Oversight-friendly code generation**: shorter, reviewable patches; review agents and
  their reliability.
- **AI for learning**: designing tutors that avoid cognitive offloading.
- **Sandboxing and permission design** as the primary safety mechanism for coding agents.

## 5. Evidence check *(my analysis)*

**"A UPenn study showed 17% lower final exam scores" `[22m]`.** This is Bastani et al.,
*Generative AI without guardrails can harm learning: Evidence from high school
mathematics* (Wharton/UPenn; PNAS 2025; SSRN 4895486). Important context the talk omits:
- It was a **high school** field experiment (in Turkey), not a university study.
- There were two arms. Students with plain GPT-4 access ("GPT Base") did much better on
  practice and ~17% worse on the unassisted exam. Students with a **tutor-style GPT with
  guardrails** ("GPT Tutor") did even better on practice and, as I recall the paper, showed
  no significant exam harm. The title's "without guardrails" is the point.
- So the evidence supports "**unguarded** chatbot use harms learning", which is narrower
  than "chatbots are terrible for learning", and is in fact the case for his own LearnVector
  idea. I'd treat the claim that the loss compounds over years for adults as a hypothesis.

**"Mythos... the world has not ended" `[50m]`.** The model names around this are partly
inaudible; I can't verify the comparison. It's the same "Mythos" Lecture 8 mentioned.
Treat as opinion about hype, not evidence.

**Prompt engineering "was a dumb idea" `[52m]`.** Defensible for prompt tricks, but the
course itself (Lectures 2, 6, 9) shows context engineering and prompt optimisation still
matter; the skill moved, it didn't vanish.

**Open-weight regulation `[48m]`.** A political position, stated strongly. The other side
(misuse risks of releasing frontier weights) wasn't represented in the conversation.

**Sandboxing argument `[30m]`.** Sound for the stated case (a tool layer that can only touch
one directory gives a deterministic bound). It doesn't address correctness, security bugs
*inside* that directory (his own back-door incident), or supply-chain effects of code that
does ship. Notebook Problem 4 quantifies the trade-off.

## 6. Critical review *(my analysis)*

1. **The strongest advice is the least glamorous**: error analysis, evals, and evolving the
   process. It's consistent with Lectures 9, 12, 13 and with every notebook in this repo
   where a "result" collapsed after re-measurement.
2. **Survivorship in anecdotes.** "Experienced people give correlated advice" could also
   mean shared priors, not correctness. Correlated advice is evidence of a craft, not that
   the craft is right.
3. **Verifiable vs judgment is a spectrum.** Many "judgment" tasks have partial verifiers
   (A/B tests, user retention, expert rubrics). The gap he describes is real, but it's a
   gradient of verification cost, not a binary.
4. **Not reviewing code** is presented as a personal comfort level built from experience.
   For students without that experience, Diyi's position (review until you have guarantees)
   is the safer default. Andrew himself concedes high-stakes, small code should be reviewed.
5. **Learning claims cut both ways.** He cites one study for "terrible for learning" while
   the same study suggests the design fix he's building. Read the paper, not the quote.

## 7. Self-check questions

1. Describe the two failure modes of teams building agentic workflows.
2. Why are agents easier to debug when automating something humans already do?
3. Define verifiable vs judgment tasks; give two examples of each from your own work.
4. Why does benchmark focus on verifiable tasks lead to overgeneralisation?
5. What does deterministic sandboxing guarantee, and what doesn't it?
6. What did the Bastani et al. study actually find, including the second arm?
7. Why might agent-written code be harder to review than human-written code?
