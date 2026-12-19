# Episode 4 — Tool use: from Toolformer to MCP
Source: lectures/04-tool-use/README.md (CS329Z Lecture 4, Diyi Yang). Hosts: Maya (explainer), Sam (skeptic).

MAYA: Welcome to Agents, Unpacked. I'm Maya.
SAM: I'm Sam. Today: tools. How language models learn to call functions, how we standardised that, and how we test it.
MAYA: Let's start with why. Language models are bad at some things no matter how big they get. Exact arithmetic at scale. Facts after the training cutoff. Your private data. And anything that isn't text: APIs, databases, the physical world, the current time or price.
SAM: The lecture had some numbers.
MAYA: GPT-4 multiplying three-digit numbers gets about fifty-nine percent. Even o1 degrades as the digit count grows. And the paper "Faith and Fate" by Dziri and colleagues shows accuracy collapsing as compositional depth grows. So the fix is: calculators and code for computation, search and RAG for knowledge, and function calling and MCP for reaching the world.
SAM: What's the definition of a tool?
MAYA: From Wang and colleagues: a function interface to a computer program that runs externally to the language model, where the model generates the function call and its arguments. The model only writes the call. Something else executes it.
SAM: And the lecture framed two historical answers to how models learn to use tools.
MAYA: Right. Train the model to fit the tools, or describe the tools so any model can use them at runtime. Industry went with the second. But the first is where the research ideas came from, so let's walk through it.
SAM: Toolformer first.
MAYA: Toolformer, by Schick and colleagues, is self-supervised. Take ordinary text. Find positions where the model thinks an API call might be useful. Sample candidate calls, actually execute them, and then keep a call only if inserting the call and its result makes the following tokens more predictable, compared with both no call and a call without the result. Then fine-tune on the kept calls. Tools were a QA system, a calculator, Wikipedia search, translation and a calendar.
SAM: And the result?
MAYA: A six billion parameter GPT-J with Toolformer beat the hundred-seventy-five billion parameter GPT-3 on several math and QA benchmarks, without hurting plain language modelling.
SAM: Here's my critique. The usefulness signal is perplexity on the next tokens. It rewards calls that help predict text, not calls that help accomplish tasks. Clever bootstrap for 2023, wrong objective for agents. That's why reinforcement learning on task outcomes replaced it. And Diyi made a spoken point I liked: Toolformer depends on live APIs. If a server is down or a cached answer is stale, that silently becomes training signal.
MAYA: The paper's own limitations are also worth knowing: no chained tool use, no interactive use of a tool, like refining a search, and very sample-inefficient.
SAM: Then ToolkenGPT.
MAYA: Each tool becomes a learned token, a "toolken". When the model predicts it, it switches into tool mode to fill in the arguments. One-hop accuracy was decent, around seventy percent, but multi-hop dropped to single digits.
SAM: Context: those multi-hop numbers come from a specific knowledge-base QA setting. Don't read them as "multi-hop tool use doesn't work" for modern models. But the reason it's hard is real. Diyi said it aloud: the search space is combinatorial, and multi-step tool sequences are rare in natural training data.
MAYA: Then ToolLLM, which collected sixteen thousand RapidAPI APIs, had ChatGPT generate instructions and solution trees, and distilled that into a LLaMA model. And Gorilla, from Patil and colleagues.
SAM: Gorilla has two ideas I think everyone should steal.
MAYA: Go ahead.
SAM: First, retrieval-aware training. Train with retrieved docs that are sometimes wrong, so the model doesn't blindly copy whatever documentation it's given. Second, evaluation by matching the abstract syntax tree of the call. If the API path doesn't exist, that's a hallucination. If it exists but the arguments are wrong, that's an error. Two different failure rates, two different fixes.
MAYA: And Gorilla grew into the Berkeley Function-Calling Leaderboard, BFCL.
SAM: My critique of Gorilla, though: an AST match proves a call is well-formed and the API exists. It doesn't prove the call does what the user asked. You need execution checks and state checks for that.
MAYA: Now the second answer: standard interfaces. First there were REST APIs with docs written for humans. Then function calling: each tool described by a JSON schema in the context, the model emits a name and arguments, and the harness validates and executes. Then MCP, the Model Context Protocol.
SAM: Explain MCP without the hype.
MAYA: It's a JSON-RPC protocol between hosts, which are apps, clients, one per server connection, and servers that expose tools, resources and prompts. You write a server once and reuse it across any host. The demo turned a course learning-management system's API spec into MCP tools, and showed inbound versus outbound auth: who's allowed to call the server, versus the server's own credentials to the backend. The agent never sees the backend token.
SAM: Okay, two flags. First, the lecture contrasted function calling, which "needs JSON schemas", with MCP, which is "just a protocol". That's misleading. MCP tools are described by JSON schema too, and the host still uses the model's function calling under the hood. What MCP removes is the N times M integration problem, every app times every tool. Not schemas.
MAYA: And the second?
SAM: MCP standardises discovery and transport, not semantics. It doesn't make tools safer or better described. Third-party servers bring tool description injection, and "rug pulls", where a server changes a tool after you approved it. And a lot of its security guidance is "should", not "must".
MAYA: Then evaluation, which I think is the most important part. BFCL checks calls by AST, by execution and by resulting state, with cases for multiple tools, parallel calls, and relevance detection, meaning the model should refuse when no tool fits. ToolBench. And tau-bench, which uses a simulated user and a domain policy, like an airline's rules.
SAM: And the metric that matters.
MAYA: Pass hat k, versus pass at k. Pass at k means at least one of k tries succeeds. That's capability. Pass hat k means all k tries succeed. That's reliability. A customer doesn't get to retry until it works.
SAM: That distinction is the most useful idea in this lecture. If a model succeeds sixty percent of the time independently, pass hat eight is about two percent.
MAYA: Failure modes listed: wrong tool, made-up arguments, wrong order, ignoring the policy, retrying the same failing call, assuming instead of asking, and non-determinism.
SAM: The lecture also opened by wrapping up RAG, with "Lost in the Middle".
MAYA: Right. Accuracy is U-shaped by where the evidence sits. Closed-book was about fifty-six percent, with the right document about eighty-eight. But evidence in the middle could fall below closed-book. Reader accuracy saturated after ten to twenty documents even as retriever recall kept rising. And there were statistics on citation hallucination in generative search engines, with citation precision around seventy-five percent.
SAM: Fact check. The lecture attributes those citation statistics to the "Lost in the Middle" paper. They actually come from a different paper, "Evaluating Verifiability in Generative Search Engines", by Liu, Zhang and Liang. Same first-author surname, different paper. And the needle-in-a-haystack test that was shown is a weak test of long context, it's basically a lexical lookup. Anthropic showed the Claude 2.1 result largely flipped with a one-line prompt change.
MAYA: Spoken extras: models can write their own tools on the fly, inheriting the same hallucination risks. An audience member asked about versioning now that tool calls are just strings, and the answer was that models still hallucinate fields, and that remains a major failure. And Diyi described "new-wave distillation": fine-tune a small model on a frontier model's solution procedures, which is now a live dispute between labs.
SAM: Research frontiers then.
MAYA: How to learn tool use: self-supervision, synthetic distillation, or reinforcement learning in tool environments. Scaling to huge tool sets with tool retrieval, since tool descriptions cost context. Long multi-turn tool use with state tracking and recovery. Interfaces, including whether the web should be redesigned for agents. Security: permissions, authorization, injection through tool outputs, poisoned MCP servers. And evaluation: AST versus execution versus state checks, plus reliability metrics like pass hat k.
SAM: If I had to pick one open problem, it's security. Every tool output is untrusted text going straight into the model's context. We don't have a clean solution for that yet.
MAYA: Quiz to take away. Toolformer's losses are: two point five with no call, two point one with a call but no result, and zero point eight with the call and its result. Keep the call?
SAM: The better baseline is two point one. Two point one minus zero point eight is one point three. If the threshold is below that, keep it.
MAYA: Next time: frameworks, DSPy, LangGraph and agent harnesses. Thanks for listening.
