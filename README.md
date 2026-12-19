# CS329Z (Stanford, Fall 2026) "Engineering AI Agents" — study materials

Unofficial study notes for Stanford CS329Z (Diyi Yang, Michael Ryan, John Yang), built
from the public slides and lecture videos on [cs329z.stanford.edu](https://cs329z.stanford.edu).

Each lecture folder has:

- **README.md**: a simple introduction, what the lecture covers (with `[mm]` video
  timestamps), key concepts, research areas, analysis of the assigned papers, a critical
  review, and self-check questions.
- **solved_problems.ipynb**: worked problems that run offline (numpy + stdlib),
  executed with outputs. Source is `solved_problems.py` (jupytext percent format).
- **exercises.md**: exercises from ★ (check understanding) to ★★★ (research-flavoured),
  some with hints.

| # | Lecture | Materials |
|---|---|---|
| 01 | Foundations & landscape: what are agentic systems? | [notes](lectures/01-foundations-agentic-systems/README.md) · [notebook](lectures/01-foundations-agentic-systems/solved_problems.ipynb) · [exercises](lectures/01-foundations-agentic-systems/exercises.md) |
| 02 | LLMs for builders (and context engineering) | [notes](lectures/02-llms-for-builders/README.md) · [notebook](lectures/02-llms-for-builders/solved_problems.ipynb) · [exercises](lectures/02-llms-for-builders/exercises.md) |
| 03 | Retrieval-augmented generation (RAG) | [notes](lectures/03-rag/README.md) · [notebook](lectures/03-rag/solved_problems.ipynb) · [exercises](lectures/03-rag/exercises.md) |
| 04 | Tool use & function calling | [notes](lectures/04-tool-use/README.md) · [notebook](lectures/04-tool-use/solved_problems.ipynb) · [exercises](lectures/04-tool-use/exercises.md) |
| 05 | Frameworks & agent design (DSPy, LangGraph, harnesses) | [notes](lectures/05-frameworks/README.md) · [notebook](lectures/05-frameworks/solved_problems.ipynb) · [exercises](lectures/05-frameworks/exercises.md) |
| 06 | Agent design patterns & scaffolds | [notes](lectures/06-design-patterns/README.md) · [notebook](lectures/06-design-patterns/solved_problems.ipynb) · [exercises](lectures/06-design-patterns/exercises.md) |
| 07 | Agent memory architectures | [notes](lectures/07-memory/README.md) · [notebook](lectures/07-memory/solved_problems.ipynb) · [exercises](lectures/07-memory/exercises.md) |
| 08 | Multi-agent systems | [notes](lectures/08-multi-agent/README.md) · [notebook](lectures/08-multi-agent/solved_problems.ipynb) · [exercises](lectures/08-multi-agent/exercises.md) |
| 09 | Optimization: prompts, weights, agents as optimizers | [notes](lectures/09-optimization/README.md) · [notebook](lectures/09-optimization/solved_problems.ipynb) · [exercises](lectures/09-optimization/exercises.md) |
| 10 | Guest: Terminal-Bench and Harbor | [notes](lectures/10-terminal-bench/README.md) · [notebook](lectures/10-terminal-bench/solved_problems.ipynb) · [exercises](lectures/10-terminal-bench/exercises.md) |
| 11 | What data do agents need? | [notes](lectures/11-agent-data/README.md) · [notebook](lectures/11-agent-data/solved_problems.ipynb) · [exercises](lectures/11-agent-data/exercises.md) |
| 12 | Data selection & quality | [notes](lectures/12-data-selection/README.md) · [notebook](lectures/12-data-selection/solved_problems.ipynb) · [exercises](lectures/12-data-selection/exercises.md) |
| 13 | Evaluation fundamentals & benchmark design | [notes](lectures/13-evaluation-fundamentals/README.md) · [notebook](lectures/13-evaluation-fundamentals/solved_problems.ipynb) · [exercises](lectures/13-evaluation-fundamentals/exercises.md) |
| 14 | Fireside chat with Andrew Ng | [notes](lectures/14-fireside-andrew-ng/README.md) · [notebook](lectures/14-fireside-andrew-ng/solved_problems.ipynb) · [exercises](lectures/14-fireside-andrew-ng/exercises.md) |
| 15 | LLM-as-judge & evaluation infrastructure | [notes](lectures/15-llm-as-judge/README.md) · [notebook](lectures/15-llm-as-judge/solved_problems.ipynb) · [exercises](lectures/15-llm-as-judge/exercises.md) |
| 16 | Guest: the story of SWE-bench | [notes](lectures/16-swe-bench-guest/README.md) · [notebook](lectures/16-swe-bench-guest/solved_problems.ipynb) · [exercises](lectures/16-swe-bench-guest/exercises.md) |
| 17 | Agent safety and risk | [notes](lectures/17-safety/README.md) · [notebook](lectures/17-safety/solved_problems.ipynb) · [exercises](lectures/17-safety/exercises.md) |
| 18 | Coding agents | [notes](lectures/18-coding-agents/README.md) · [notebook](lectures/18-coding-agents/solved_problems.ipynb) · [exercises](lectures/18-coding-agents/exercises.md) |
| 19 | Proactive agents | [notes](lectures/19-proactive-agents/README.md) · [notebook](lectures/19-proactive-agents/solved_problems.ipynb) · [exercises](lectures/19-proactive-agents/exercises.md) |

Lecture 20 (demo day) has no materials.

**Podcast:** a ~10-minute two-host audio episode per lecture (concepts, challenges,
research, with a sceptic's critique) is in [`podcasts/`](podcasts/README.md).

## How these were made, and what to trust

- **Sources:** course slides (PDF text) and the YouTube auto-captions of each lecture.
  Raw transcripts are **not** included (copyright); notes paraphrase and cite `[mm]`.
  Auto-captions garble names and numbers; where that matters, the notes say so.
- **Numbering:** YouTube titles don't match the course site. The YouTube series skips
  guest and fireside sessions, so the gap grows from one (course 11 = YouTube "Lecture
  10") to three (course 19 = YouTube "Lecture 16"). Folders follow the course site; each
  README notes the YouTube number.
- **Labels:** text marked *(my analysis)* is commentary, not what the lecturer said.
  Each README has a **Source note** listing readings the lecture didn't cover, mismatches
  between slides and what was said aloud, and claims I could not verify (several 2026
  papers and incidents cited in slides could not be checked from the build environment).
- **Notebooks use simulations.** LLMs, users and agents are simulated with explicit
  parameters marked *assumption*. They illustrate mechanisms (e.g. why a selector caps
  best-of-n, why a fixed threshold beats a bad state detector); they do **not** reproduce
  any paper's numbers. When a simulation contradicted my first expectation, the text
  reports the actual output rather than the expectation.
- **Paper analysis** is based on the papers' abstracts and the lecture, not a full
  re-read of every paper. Treat it as a starting point for your own reading.

## Build the notebooks

```bash
pip install numpy jupytext nbclient nbformat ipykernel
python tools/build_notebooks.py          # all lectures
python tools/build_notebooks.py 17 18    # only folders whose path contains "17" or "18"
```
