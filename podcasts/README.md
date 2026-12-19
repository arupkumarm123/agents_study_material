# Agents, Unpacked — a podcast companion to CS329Z

One episode per lecture, about 10 minutes each, as a two-host conversation:
**Maya** explains the lecture's concepts, challenges and research, and **Sam** plays
the sceptic, flagging weak evidence, slide errors and over-claims. Each script is built
from that lecture's study notes in [`lectures/`](../lectures), so it inherits their
sources and their caveats.

| # | Episode | Files |
|---|---|---|
| 01 | What is an agent, really? | [script](scripts/01-foundations-agentic-systems.md) · [audio](audio/01-foundations-agentic-systems.mp3) |
| 02 | What builders need to know about LLMs, and context engineering | [script](scripts/02-llms-for-builders.md) · [audio](audio/02-llms-for-builders.mp3) |
| 03 | Retrieval-augmented generation | [script](scripts/03-rag.md) · [audio](audio/03-rag.mp3) |
| 04 | Tool use: from Toolformer to MCP | [script](scripts/04-tool-use.md) · [audio](audio/04-tool-use.mp3) |
| 05 | Agent frameworks and harnesses | [script](scripts/05-frameworks.md) · [audio](audio/05-frameworks.mp3) |
| 06 | Agent design patterns | [script](scripts/06-design-patterns.md) · [audio](audio/06-design-patterns.mp3) |
| 07 | Agent memory | [script](scripts/07-memory.md) · [audio](audio/07-memory.mp3) |
| 08 | Multi-agent systems | [script](scripts/08-multi-agent.md) · [audio](audio/08-multi-agent.mp3) |
| 09 | Optimising agents: prompts, weights, and agents that improve themselves | [script](scripts/09-optimization.md) · [audio](audio/09-optimization.mp3) |
| 10 | Evaluating agents with Terminal-Bench and Harbor | [script](scripts/10-terminal-bench.md) · [audio](audio/10-terminal-bench.mp3) |
| 11 | What data do agents need? | [script](scripts/11-agent-data.md) · [audio](audio/11-agent-data.mp3) |
| 12 | Data selection and quality | [script](scripts/12-data-selection.md) · [audio](audio/12-data-selection.mp3) |
| 13 | Evaluation fundamentals and benchmark design | [script](scripts/13-evaluation-fundamentals.md) · [audio](audio/13-evaluation-fundamentals.mp3) |
| 14 | Fireside chat with Andrew Ng: process, judgment, and learning | [script](scripts/14-fireside-andrew-ng.md) · [audio](audio/14-fireside-andrew-ng.mp3) |
| 15 | LLM-as-judge and evaluation infrastructure | [script](scripts/15-llm-as-judge.md) · [audio](audio/15-llm-as-judge.mp3) |
| 16 | The story of SWE-bench | [script](scripts/16-swe-bench-guest.md) · [audio](audio/16-swe-bench-guest.mp3) |
| 17 | Agent safety: accidents, attacks, misuse and defences | [script](scripts/17-safety.md) · [audio](audio/17-safety.mp3) |
| 18 | Coding agents: from program synthesis to SWE-agent and beyond | [script](scripts/18-coding-agents.md) · [audio](audio/18-coding-agents.mp3) |
| 19 | Proactive agents: perceive, model, predict, act | [script](scripts/19-proactive-agents.md) · [audio](audio/19-proactive-agents.mp3) |

## What to trust

- **Second-hand source.** Scripts are written from the study notes (slides + YouTube
  captions + paper abstracts), not from fresh listens of the lectures. Anything the notes
  got wrong, the episode repeats. Each script's header names its source file.
- **Sam's lines are commentary.** When Sam critiques a paper or a slide, that is the
  notes' *(my analysis)*, not what the lecturer said. Maya's lines summarise the lecture.
- **Numbers are rounded for speech** ("about forty percent"). Check the notes or the
  paper before quoting one.
- **Synthetic voices.** Audio is generated offline with
  [Kokoro-82M](https://github.com/thewh1teagle/kokoro-onnx) (voices `af_heart` for Maya,
  `am_michael` for Sam). Expect occasional mispronounced names and acronyms.
- **Pacing.** Speaking speed is set per episode (0.92–1.08×) from its word count so each
  episode lands near 10 minutes.

## Re-rendering

```bash
pip install kokoro-onnx soundfile          # plus ffmpeg on PATH
# download kokoro-v1.0.onnx and voices-v1.0.bin from
# https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0 into MODEL_DIR
python tools/render_podcast.py MODEL_DIR podcasts/audio podcasts/scripts/*.md
```

Edit a script (lines starting `MAYA:` or `SAM:` are spoken; everything else is ignored)
and re-render just that file.
