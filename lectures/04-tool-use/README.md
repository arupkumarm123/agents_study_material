# Lecture 4 — Tool Use & Function Calling

| | |
|---|---|
| Date | Mon Oct 5, 2026 (HW1 released) |
| Lecturer | Diyi Yang |
| Slides | [lecture04.pdf](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf) (68 slides) |
| Video | [youtu.be/s0S38lz6O7M](https://youtu.be/s0S38lz6O7M) |
| Readings | Schick et al. *Toolformer* (2023) · Patil et al. *Gorilla* (2023) · *MCP Specification* rev. 2025-06-18 |

> **Source note.** Slides + full YouTube captions + readings. `[mm]` = minute in the
> video. *(my analysis)* marks my commentary.

---

## 1. Simple introduction

LLMs are bad at some things no matter how big they get: exact arithmetic at scale,
facts after their training cutoff, your private data, and anything that isn't text (APIs,
databases, the physical world, live state like the time or prices). A **tool** is "a
function interface to a computer program that runs *externally* to the LM, where the LM
generates the function calls and arguments" (Wang et al., 2024). `[22m]`

Historically there were two answers to "how does a model learn to use tools?":
**train the model to fit the tools** (Toolformer, ToolkenGPT, ToolLLM, Gorilla), or
**describe the tools so any model can use them at runtime** (REST → function calling →
MCP). Industry went with the second. The lecture ends with how to *evaluate* tool use
(BFCL, ToolBench, τ-bench) and why **pass^k** matters more than pass@k for real users.

## 2. What the lecture covers

1. **RAG wrap-up** `[00m]`: *Lost in the Middle* (U-shaped accuracy by evidence position;
   closed-book GPT-3.5 ≈ 56%, oracle ≈ 88.5%, middle-position can fall below closed-book);
   reader accuracy saturates after 10–20 docs while retriever recall keeps rising;
   **citation hallucination** in generative search engines (precision ≈ 75%, recall
   lower); hallucinated references in NeurIPS papers and ICLR desk rejections; the
   needle-in-a-haystack test (Claude 2.1, GPT-4-128k).
2. **Why tools** `[16m]`: GPT-4 multiplying 3-digit numbers ≈ 59%; even o1 degrades as digit
   count grows; Dziri et al. "Faith and Fate" (accuracy collapses with compositional
   depth). Table: what LLMs can't compute / never saw / can't reach → calculators &
   code, search & RAG, function calling & MCP.
3. **What tools are** `[22m]`: "external" + "function interface"; examples across knowledge
   access, computation, world interaction, non-text modalities, and other ML models.
4. **Learning to call tools** `[30m]`:
   - **Toolformer**: sample candidate call positions where `P(<API>)` is high, sample
     calls, execute them, **keep only calls that reduce the weighted LM loss on the next
     tokens** by ≥ τ_f vs. the better of (no call, call without result); fine-tune GPT-J
     6B. Worked example: losses 2.5 / 2.1 / 0.8 → usefulness 1.3 → keep. `[40m]`
   - **ToolkenGPT**: each tool is a learned token embedding ("toolken"); predicting it
     switches into tool mode to fill arguments; one-hop ≫ multi-hop accuracy (≈0.7 vs
     ≈0.03–0.09). `[46m]`
   - **ToolLLM / ToolBench**: 16k RapidAPI APIs, ChatGPT-generated instructions and
     solution trees, distilled into LLaMA ("ToolLLaMA"), plus an API retriever. `[50m]`
   - **Gorilla**: 1,645 HF/TorchHub/TFHub APIs, GPT-4 self-instruct data, **retrieval-aware
     training** (mix correct and incorrect docs), **AST sub-tree matching** to separate
     *hallucinated* APIs from *wrong* calls. `[56m]`
5. **Standard interfaces** `[62m]`: REST (human-facing docs), function calling (JSON
   schema per tool; model emits name + args; harness validates), **MCP** (host / client /
   server; `tools/list`, `tools/call`; write a server once, reuse across hosts). FastMCP
   example turning a course-LMS OpenAPI spec into MCP tools; **inbound vs outbound auth**
   (the agent never sees the LMS token). `[74m]`
6. **Evaluation** `[74m]`: BFCL (AST, execution and state-based checks; multiple, parallel
   and *relevance-detection* cases), ToolBench, **τ-bench** (simulated user + domain
   policy), **pass^k** = probability all k trials succeed. Failure modes: wrong tool,
   made-up arguments, wrong order, ignoring policy, retrying the same failing call,
   assuming instead of asking, non-determinism.

### Things only said aloud

- **Why multi-hop tool use is hard**: combinatorial search space, and multi-step tool
  sequences are rare in natural training data. `[48m]`
- **Toolformer's dependence on live APIs**: a down server or a stale cached answer silently
  becomes training signal, one reason learning-based approaches fell out of favour. `[42m]`
- **"New-wave distillation"**: SFT a small model on a frontier model's *solution
  procedures* (not hidden reasoning traces) generated via simulated user tasks; Diyi notes
  this is now a live dispute between labs. `[54m]`
- **Models can write their own tools on the fly**, inheriting the same hallucination risks.
  `[30m]`
- **Typed interfaces question.** An audience member asked how semantic versioning works
  now that tool calls are just strings; answer: models still hallucinate fields and that
  remains a major failure. `[28m]`
- **Tool use as the agent/non-agent dividing line** in earlier debates. `[22m]`

## 3. Key concepts

| Concept | Practical meaning |
|---|---|
| Tool = external function + interface | The model only writes the call; something else executes it |
| Toolformer filter | `L⁻ − L⁺ ≥ τ_f`, with `L⁻ = min(L_no-call, L_call-no-result)` |
| Retrieval-aware training | Train with wrong docs too, so the model doesn't blindly copy |
| AST matching | Parse the call; unknown API path = hallucination, known API with bad args = error |
| Function calling | JSON-schema tool definitions in context; structured call out; harness executes |
| MCP | JSON-RPC protocol for discovering and invoking tools/resources/prompts across apps |
| Inbound vs outbound auth | Who may call the server vs. the server's own credentials to the backend |
| pass@k vs pass^k | "At least once in k" (capability) vs "every one of k" (reliability) |
| Relevance detection | Refusing when no available tool fits |

## 4. Research areas and open problems

- **Learning tool use**: self-supervised (Toolformer) vs synthetic distillation (ToolLLM,
  Gorilla) vs RL in tool environments.
- **Scaling to huge tool sets**: tool retrieval, tool descriptions as context cost.
- **Multi-step / multi-turn tool use**: long chains, state tracking, recovery.
- **Interfaces**: MCP, agent-friendly APIs, "should the web be redesigned for agents?".
- **Security**: tool permissions, authorization, prompt injection via tool outputs, tool
  poisoning in third-party MCP servers.
- **Evaluation**: AST vs execution vs state checks; reliability metrics like pass^k.

## 5. Paper analysis

### Schick et al., *Toolformer* (NeurIPS 2023)
- **Idea.** Self-supervised: let the LM annotate its own pretraining text with API calls,
  keep only calls whose results make the following text more predictable, fine-tune.
  Tools: QA, calculator, Wikipedia search, MT, calendar.
- **Results.** GPT-J 6B + Toolformer beats much larger GPT-3 175B on math (ASDiv, SVAMP,
  MAWPS), temporal and several QA benchmarks, without hurting perplexity on plain text.
- **Limitations (paper's own).** No chained tool use (each call is independent), no
  interactive use of a tool (e.g. refining a search), sample-inefficient (millions of
  candidate positions → few kept calls).
- **Critique *(my analysis)*.** The usefulness signal is *perplexity on the next tokens*,
  which rewards calls that help predict text, not calls that help accomplish tasks. It's a
  clever bootstrap for 2023 but the wrong objective for agents; that's why RL on task
  outcomes replaced it.

### Patil et al., *Gorilla: LLM Connected with Massive APIs* (2023; NeurIPS 2024)
- **Idea.** Fine-tune LLaMA-7B on 16k self-instruct examples over 1,645 ML APIs (APIBench),
  optionally with a retriever, using **retrieval-aware training**; evaluate with **AST
  sub-tree matching**, giving separate hallucination and error rates.
- **Results.** Lower hallucination and higher accuracy than GPT-4/Claude of the time on
  APIBench; adapts to API doc changes at test time when given retrieved docs.
- **Legacy.** The Berkeley Function-Calling Leaderboard (BFCL) grew from this work.
- **Critique *(my analysis)*.** APIBench is narrow (ML model hubs) and the AST check proves a
  call is *well-formed and existing*, not that it does what the user asked. Execution-
  and state-based checks (BFCL v3+, τ-bench) are the necessary next step.

### Model Context Protocol specification (revision 2025-06-18)
- **What it is.** A JSON-RPC 2.0 protocol between **hosts** (apps), **clients** (one per
  server connection) and **servers** that expose *tools* (model-controlled actions),
  *resources* (application-controlled context) and *prompts* (user-controlled templates).
  Clients can offer *sampling*, *roots* and *elicitation* to servers. Transports: stdio and
  Streamable HTTP. Authorization is OAuth-based for HTTP transports.
- **Changes in this revision (to the best of my knowledge, verify against the changelog).**
  Structured tool output (`structuredContent` + optional `outputSchema`), **elicitation**
  (server asks the user for input mid-task), resource links in tool results, MCP servers
  classified as OAuth Resource Servers with resource indicators to prevent token
  mis-redemption, removal of JSON-RPC batching, and a required protocol-version header on
  HTTP.
- **Critique *(my analysis)*.** MCP standardises *discovery and transport*, not *semantics*.
  It doesn't make tools safer or better described; third-party servers bring tool
  description injection and "rug-pull" risks (a server changing a tool after approval).
  Its security guidance is mostly SHOULDs.

### Also cited
*Lost in the Middle* (Liu et al., 2024 TACL) · *Evaluating Verifiability in Generative
Search Engines* (Liu, Zhang & Liang, 2023) · Dziri et al. *Faith and Fate* (2023) · Wang
et al. *What Are Tools Anyway?* (2024) · ToolkenGPT (Hao et al.) · ToolLLM (Qin et al.,
2023) · BFCL (Patil et al., ICML 2025) · τ-bench (Yao et al., 2024).

## 6. Critical review *(my analysis)*

- **Citation statistics are attributed to the wrong paper.** The lecture says the
  perceived-utility and citation precision/recall tables come "from the original *Lost in
  the Middle* paper". They come from **Liu, Zhang & Liang (2023), *Evaluating
  Verifiability in Generative Search Engines*** (citation recall ≈ 51.5%, precision ≈
  74.5%). Same first-author surname, different paper. `[08m]`
- **"MCP replaces JSON schemas" is misleading.** The lecture contrasts function calling
  ("needs JSON schemas") with MCP ("just a protocol"). In reality MCP tools *are* described
  by JSON Schema (`inputSchema`), and the host still uses the model's function-calling
  ability under the hood. MCP removes the **N×M integration problem** (every app × every
  tool), not schemas.
- **"Function calling limitation: rewrite for each API."** The real pain was each
  *provider's* tool format differing and each app re-implementing each integration; a
  single function's schema is stable.
- **Needle-in-a-haystack is a weak test** of long-context ability: it's a lexical lookup.
  Anthropic also showed the Claude 2.1 result largely flipped with a one-line prompt change.
  Aggregation benchmarks (OOLONG, Lecture 2) are more informative.
- **ToolkenGPT's multi-hop numbers** (≈0.03–0.09) are from a specific KB-QA setting; they
  shouldn't be read as "multi-hop tool use doesn't work" for modern models.
- **Caption errors to ignore:** "Matlab" = Meta AI; "parental analysis" = Pareto analysis;
  "Clause Desktop" = Claude Desktop.

## 7. Self-check questions

1. Give three categories of things LLMs can't do alone, with a tool for each.
2. Walk through Toolformer's three steps for "Pittsburgh is known as the Steel City".
3. Why does Gorilla train with *incorrect* retrieved docs?
4. How does AST matching distinguish a hallucinated API from a wrong argument?
5. Draw MCP's host / client / server picture for an IDE connected to a database server and
   a GitHub server.
6. An agent succeeds on 6 of 8 trials. Compute pass@2 and pass^2. Which would a customer
   care about?

See [`solved_problems.ipynb`](solved_problems.ipynb) and [`exercises.md`](exercises.md).
