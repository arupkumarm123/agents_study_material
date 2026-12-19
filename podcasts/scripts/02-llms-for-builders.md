# Episode 2 — What builders need to know about LLMs, and context engineering
Source: lectures/02-llms-for-builders/README.md (CS329Z Lecture 2, Michael Ryan). Hosts: Maya (explainer), Sam (skeptic).

MAYA: Welcome back to Agents, Unpacked. I'm Maya.
SAM: I'm Sam, resident skeptic.
MAYA: Today is lecture two, "LLMs for builders", taught by Michael Ryan. The pitch is simple. You don't need to train a language model to build agents, but you do need a mental model of what it is, how it's built, how it's trained, and how it runs. Because those facts explain the practical rules of agent building.
SAM: Like what?
MAYA: Like why long contexts get slow and unreliable. Why you should append to context rather than insert into it. Why thinking longer costs money. And why structured outputs matter.
SAM: Okay, start at the bottom. What is a language model?
MAYA: A next-token probability machine. The probability of a whole sequence is the product of the probability of each token given all the tokens before it. You generate by sampling one token at a time.
SAM: And sampling is where the first trap is.
MAYA: Right. There's greedy decoding, top-k, top-p, also called nucleus sampling, and temperature. Low temperature for math and code, higher for creative work. Now, Sam, I know you have a flag about the temperature slide.
SAM: I do. The slide says you divide the probabilities by the temperature and renormalise. But if you divide every probability by the same constant and renormalise, nothing changes at all. You divide the logits, the raw scores before the softmax, by the temperature. Michael corrects this out loud at around minute ten, but if you're revising from the slides, the slide is wrong.
MAYA: Good catch. Next, architecture. The lecture walks step by step through a decoder-only transformer block: embeddings, positional information, layer norm, the query, key and value projections, the causal mask so each token only sees earlier tokens, then softmax of Q times K transposed, scaled, times V. Then a feed-forward layer, residual connections, many blocks stacked, and a head that predicts the next token.
SAM: And the key trade-off versus recurrent networks?
MAYA: Attention needs only a constant number of sequential steps, so training parallelises beautifully. But it's quadratic in sequence length. Double the context, roughly four times the attention cost. That's the root of why long context is expensive.
SAM: My critique of the reading here, "Attention Is All You Need", is that it was about translation with short sequences. Quadratic cost was a non-issue at five hundred tokens and it dominates at a million. And modern models differ in lots of details: pre-norm, rotary positions, grouped query attention. The lecture's block is a teaching model, not today's production block.
MAYA: Which brings us to linear attention, the second reading, "Transformers are RNNs" by Katharopoulos and colleagues. Drop the softmax, replace it with a kernel feature map, and use associativity to compute K transposed times V first. Now attention becomes a recurrent network with a fixed-size state, updated one token at a time. Constant memory, linear time.
SAM: But there's no free lunch.
MAYA: No. That fixed state is a lossy memory. Its capacity is fixed no matter how long the input is, so exact recall over long context degrades. The lecture shows models like RWKV and Mamba degrading more than Llama on the RULER benchmark. So modern models mix linear layers with some full attention layers.
SAM: And I'd say most of the research since then, gating, the delta rule, selective state spaces, is really about one question: what should the state forget? Also the slide just drops the softmax with no feature map and no normaliser. That's a simplification that would be numerically unstable if you actually implemented it.
MAYA: Training next. Pretraining on filtered web data, where one pipeline, DCLM, keeps only about one point four percent of Common Crawl. Then mid-training, which shifts the data mix toward target domains. Then post-training: supervised instruction tuning, reinforcement learning from human feedback, and reinforcement learning with verifiable rewards.
SAM: There's a great line from the talk. "Pre-training: you don't know what's in the data. Mid-training: you sort of know. Post-training: you know exactly."
MAYA: And another spoken point: human preference labels are unstable. In Michael's personalisation studies, the same people flipped their preferences weeks later.
SAM: Which should make everyone nervous about reward models built on one-shot human labels. Sycophancy is partly that problem.
MAYA: Also mentioned: SWE-smith, synthetic bug-fix data, took a thirty-two billion parameter Qwen model from about nine percent to about forty percent on SWE-bench Verified. And long-horizon training data mostly comes from reinforcement learning environment vendors, with code as the dominant domain.
SAM: Now inference, which is where builders actually feel the physics.
MAYA: Two phases. Prefill processes your whole prompt at once, and it's compute-bound. Decode generates one token at a time, and it's memory-bound, because each step has to read all the weights and the KV cache. The KV cache stores the keys and values for every earlier token so you don't recompute them. Two metrics: time to first token, driven by prefill, and time per output token, driven by decode.
SAM: And this is where "append, don't insert" comes from.
MAYA: Exactly. If you change something early in the prompt, every cached key and value after it is invalid.
SAM: Here's my nuance. The lecture attributes that to positional embeddings shifting. That's one reason. But even with no positions at all, inserting a token changes the hidden states of every later token from layer two upward, because they attend to it. So their cached values are stale either way. Prefix caching works for an unchanged prefix, full stop.
MAYA: Speculative decoding also came up. A small draft model guesses several tokens, and the big model verifies them in one pass. Acceptance rates are higher on code than on summaries, because code is more predictable.
SAM: Flag: it was only explained for greedy decoding. If you sample, you need a specific rejection-sampling rule to keep the output distribution exact. Don't call it lossless unless you've implemented that rule.
MAYA: Then test-time scaling. Chain of thought, reasoning models, effort levels like low, medium and high. Labs train effort control with length penalties or budget rewards. And you can sample many times and pick with a verifier, or with self-consistency when you don't have one.
SAM: Effort is a dial you pay for in tokens. Always plot accuracy against cost.
MAYA: Then the agent-specific part: structured inputs and outputs. Constrained decoding, where the decoder is forced to follow a grammar or a finite state machine, so output always parses, and it can even be faster because forced tokens are skipped. DSPy signatures. And the spoken observation that many practitioners find letting the model write code or bash is the most effective way to call tools.
SAM: And finally the part people came for, context engineering.
MAYA: Context engineering means deciding what goes into the window: system prompt, history, memories, tool results, files. The core problem is context rot. On the OOLONG benchmark, one model drops from roughly ninety percent to roughly ten percent as the number of documents grows. More context does not mean better answers.
SAM: And the third reading, Anthropic's "Effective Context Engineering for AI Agents", frames context as a finite attention budget. Find the smallest set of high-signal tokens that gets the outcome.
MAYA: Its practical guidance: system prompts at the right altitude, neither brittle if-else rules nor vague; small, non-overlapping tool sets; a few good examples rather than a laundry list; just-in-time retrieval, keep file paths and load content on demand; and for long tasks, compaction, structured note-taking outside the window, and sub-agents that return condensed results.
SAM: My critique: it's practitioner guidance from one vendor, with no controlled experiments. Good defaults, not laws. And honestly the lecture's own advice is the best correction: evaluate your context choices empirically.
MAYA: The lecture also cited the "harness tax" result. A minimal four-tool harness called Pi beat the Codex and Claude Code harnesses on Terminal-Bench for most models.
SAM: Single blog, single benchmark. Fewer tools winning there doesn't mean fewer tools win on tasks that need specialised APIs like databases or browsers. My reading: start minimal, add tools when your evals say so.
MAYA: Research frontiers to close: efficient architectures that keep recall; why aggregation tasks collapse at long context, and ideas like recursive language models, where the prompt is a variable the model slices and queries; data filtering and synthetic data; reliable post-training signals; inference systems like KV cache management; and adaptive compute, knowing when to stop thinking.
SAM: And context engineering as an actual empirical discipline, which it isn't yet. Right now it's mostly folklore with a few good blog posts.
MAYA: Quiz question to take away. You prepend a new document to a long prompt. Give two reasons the KV cache is now useless.
SAM: One, positions shifted. Two, every later token attended to the new one, so their hidden states changed anyway.
MAYA: Next time: retrieval-augmented generation. Thanks for listening.
