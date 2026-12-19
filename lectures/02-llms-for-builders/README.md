# Lecture 2 — LLMs for Builders (and Context Engineering)

| | |
|---|---|
| Date | Mon Sep 28, 2026 |
| Lecturer | Michael Ryan |
| Slides | [lecture02.pdf](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf) (176 slides, heavily animated) |
| Video | [youtu.be/Vr1NzH8bT44](https://youtu.be/Vr1NzH8bT44) |
| Readings | Vaswani et al. *Attention Is All You Need* (2017) · Katharopoulos et al. *Transformers are RNNs* (2020) · Rajasekaran et al. *Effective Context Engineering for AI Agents* (Anthropic, 2025) |

> **Source note.** Built from the slides, the full YouTube captions and the readings.
> `[mm]` = minute in the video. *(my analysis)* marks my own commentary.

---

## 1. Simple introduction

To build agents well you don't need to train an LLM, but you do need a mental model of
**what it is (a next-token probability machine), how it's built (transformers), how it's
trained (pre/mid/post-training), and how it runs (prefill, decode, KV cache)**. Those
facts explain the practical rules of agent building: why long contexts get slow and
unreliable, why you should append rather than insert into context, why "thinking longer"
costs money, and why structured outputs and careful context design matter.

## 2. What the lecture covers

1. **The LLM stack** `[00m]`: LLM engineering (kernels, distributed training, scaling laws;
   CS336) → LLM adaptation (fine-tuning, LoRA, distillation, ICL) → applications (agents,
   RAG, chatbots; this course).
2. **What a language model is** `[04m]`: `P(x₁…xₙ) = Πᵢ P(xᵢ | x<ᵢ)`, computed as a sum of
   logs. Generative vs discriminative (the boundary is "fuzzy"; LMs are called generative
   because they model whole sequences and can be sampled).
3. **Sampling** `[08m]`: greedy, top-k, top-p (nucleus), temperature, beam search. Low
   temperature for math/code, higher for creative work; beam search costs more memory/time.
4. **Architecture** `[16m]`: n-grams → neural LMs → RNN/LSTM → Transformer. A careful,
   step-by-step walk through a decoder-only block: embeddings + positional embeddings,
   LayerNorm, Q/K/V projections, causal mask, `softmax(QKᵀ/√d)V`, output projection,
   residual, multi-head attention, feed-forward, stacked blocks, LM head.
5. **Attention vs recurrence** `[28m]`: O(1) sequential ops → parallel training; O(n²) in
   sequence length → long context is expensive.
6. **Linear attention** `[30m]`: drop the softmax, reassociate to `Q(KᵀV)`, maintain a
   fixed-size state updated per token (an RNN). Faster, constant memory, but worse at
   recall over long context (RULER: RWKV/Mamba degrade more than Llama). Modern models
   *mix* linear and full/global attention (DeltaNet hybrids, Kimi K3).
7. **Training** `[36m]`: cross-entropy loss; pretraining data pipeline (HTML → text
   extraction → language ID → rule filters → model quality filters → dedup; DCLM keeps
   ~1.4% of Common Crawl); data mixing; **mid-training** (shift the mix toward target
   domains); **post-training** (SFT/instruction tuning; RLHF; problems with human
   feedback; RL with verifiable rewards); agent-specific data (SWE-smith).
8. **Inference** `[52m]`: GPU roofline model; **prefill is compute-bound, decode is
   memory-bound**; the KV cache; metrics TTFT and TPOT; speculative decoding.
9. **Test-time scaling** `[60m]`: CoT, reasoning models, reasoning-effort levels (GPT-OSS
   low/medium/high), how labs train effort control (Thinking Machines' length penalty; Kimi
   K3's +1/0/−1 budget reward + nine teachers distilled into one student), repeated
   sampling with a verifier, self-consistency without one.
10. **LLMs for agents** `[64m]`: structured I/O (constrained decoding via SGLang's FSM,
    DSPy signatures, classifier heads, "System 1" embedding-scoring models, tool calling).
11. **Context engineering** `[70m]`: what goes in context (system prompt, history,
    memories, tool results, files); context rot (OOLONG: Gemini ~90% → ~10% as documents
    grow); tips: avoid bloat (Harness Tax: the 4-tool *Pi* harness beat Codex and Claude
    Code harnesses for most models), retrieve instead of stuffing, **append, don't
    insert** (KV-cache invalidation), evaluate context choices empirically, be careful
    with compaction, and Recursive LMs (prompt as a variable the model can slice and
    sub-query).

### Things only said aloud (not on slides)

- Context-length limits come from the **positional encodings the model was trained on**,
  plus long-context extension training. `[32m]` `[48m]`
- Human preference labels are **unstable over time**: Michael's personalization studies saw
  the same people flip preferences weeks later. `[44m]`
- SWE-smith took Qwen 2.5 32B from ~9% to ~40% on SWE-bench Verified with synthetic
  bug-fix data. `[48m]`
- Long-horizon training data mostly comes from **RL environment vendors**; code is by far the
  most common domain. `[50m]`
- Open models train on ≤ ~36T tokens; we could generate that synthetically today, but
  internet diversity is the point. `[50m]`
- "Pre-training: you don't know what's in the data; mid-training: you sort of know;
  post-training: you know exactly." `[52m]`
- Speculative decoding acceptance is higher on code (HumanEval) than summarization
  (XSum): code is more predictable. `[58m]`
- Many practitioners find **letting the model write code/bash** is the most effective way
  to call tools. `[68m]`
- The Harness Tax result held for every model tested **except Claude Fable**. `[72m]`

## 3. Key concepts

| Concept | Practical consequence for agents |
|---|---|
| Autoregressive factorisation | Every token costs a forward pass; output length drives latency |
| Temperature / top-p | Lower for tool calls and code; use sampling diversity only where it's verified |
| Causal mask + KV cache | Later tokens' cached K/V depend on *everything before them*: change the prefix and the cache is gone |
| Prefill compute-bound, decode memory-bound | Long prompts hurt TTFT; long outputs hurt total latency; batching helps decode throughput |
| Linear vs full attention | Hybrid/linear models are cheap at long context but weaker at exact recall ("needle" lookups) |
| Test-time compute | Reasoning effort is a dial you pay for in tokens; measure accuracy *and* cost |
| Constrained decoding | Guarantees parseable output, and can be faster (FSM skips forced tokens) |
| Context rot | More context ≠ better; performance can collapse with document count |

## 4. Research areas and open problems

- **Efficient architectures**: linear attention / state-space hybrids that keep recall.
- **Long-context reliability**: why aggregation tasks (OOLONG) collapse; recursive LMs.
- **Data**: filtering, mixing, mid-training, synthetic data and its diversity limits.
- **Post-training signals**: unreliable human preferences, sycophancy, verifiable rewards.
- **Inference systems**: speculative decoding, KV-cache management, prefix caching.
- **Adaptive compute**: effort control, budgets, when to stop thinking.
- **Context engineering as an empirical discipline**: compaction policies, tool-set size.

## 5. Paper analysis

### Vaswani et al., *Attention Is All You Need* (NeurIPS 2017)
- **Problem.** RNN seq2seq models are sequential (slow to train) and struggle with long
  dependencies.
- **Method.** Encoder-decoder built only from multi-head self-attention, position-wise
  feed-forward layers, residuals, LayerNorm and sinusoidal positional encodings.
- **Results.** SOTA BLEU on WMT14 En-De (28.4) and En-Fr (41.8 single model) at a fraction
  of the training cost of prior models; "big" model ≈ 213M parameters.
- **Why in this course.** The complexity table (O(n²·d) per layer, O(1) sequential ops)
  is the root of both the transformer's training advantage and the long-context costs
  agents feel.
- **Critique *(my analysis)*.** The paper is about translation with short sequences; the
  quadratic cost was a non-issue at 512 tokens and dominates at 1M. Modern decoders differ
  in many details (pre-norm, RoPE, GQA/MLA, SwiGLU), so the lecture's diagram is a
  faithful teaching model, not today's production block.

### Katharopoulos et al., *Transformers are RNNs* (ICML 2020)
- **Method.** Replace `softmax(qᵢ·kⱼ)` with a kernel feature map `φ(qᵢ)·φ(kⱼ)` (they use
  `elu(x)+1`). By associativity, attention becomes `φ(Q)(φ(K)ᵀV)`, computable in O(n), and
  causal attention becomes an RNN with state `S = Σ φ(kⱼ)vⱼᵀ`.
- **Results.** Up to thousands of times faster autoregressive generation on long sequences
  with comparable quality on image generation and speech tasks they tested.
- **Why in this course.** It's the bridge from attention to the "state" view; the lecture's
  `Sₜ = Sₜ₋₁ + kₜvₜᵀ` animation is this paper (without φ).
- **Critique *(my analysis)*.** The fixed state is a lossy memory: capacity is d×d no matter
  how long the input is, which is exactly why recall degrades. Later work (gating, the
  delta rule in DeltaNet, Mamba's selective SSMs) is largely about *what to forget*. Note
  the lecture's slide simply "drops softmax" with no feature map or normaliser, which is a
  simplification; it would be numerically unstable as written.

### Rajasekaran et al., *Effective Context Engineering for AI Agents* (Anthropic, 2025)
- **Thesis.** Context is a finite "attention budget" with diminishing returns (context
  rot). The goal is the *smallest set of high-signal tokens* that gets the outcome.
- **Guidance.** System prompts at the "right altitude" (not brittle if-else rules, not
  vague); minimal, non-overlapping tool sets; a few canonical examples rather than
  laundry lists of edge cases; **just-in-time retrieval** (keep identifiers/paths, load on
  demand) instead of pre-loading; for long horizons, **compaction**, **structured
  note-taking** (persistent notes outside the window) and **sub-agent architectures**
  that return condensed results.
- **Critique *(my analysis)*.** Practitioner guidance from one vendor, without controlled
  experiments; good defaults rather than laws. The lecture's own advice ("evaluate context
  choices empirically") is the right corrective.

### Also cited (worth a skim)
RULER (long-context evaluation) · DeltaNet blog series (Songlin Yang) · DCLM, The Pile,
Nemotron-CC-Math, Olmix (data) · *The Finetuner's Fallacy* and *Midtraining Bridges
Pretraining and Posttraining* (mid-training) · InstructGPT · DeepSeekMath (GRPO/RLVR) ·
SWE-smith · Speculative sampling (Chen et al., 2023) · Large Language Monkeys (repeated
sampling) · Self-Consistency · SGLang · DSPy · OOLONG · Harness Tax · Recursive Language
Models (Zhang et al.).

## 6. Critical review *(my analysis)*

- **Temperature slide is wrong as written.** It says "divide all the *probabilities* by T
  and renormalize". Dividing probabilities by a constant and renormalizing changes
  nothing. You divide the **logits** by T before the softmax (equivalently raise
  probabilities to the power 1/T). Michael corrects this verbally at `[10m]`, but the
  slide will mislead anyone revising from it. Notebook problem 1 shows both.
- **KV-cache invalidation is attributed to positional embeddings.** That's one reason,
  but even without positions, inserting a token at the front changes every later token's
  hidden states from layer 2 up (they attend to it), so their cached K/V are stale anyway.
  Prefix caching only works for an unchanged prefix, full stop.
- **Speculative decoding is explained only for greedy decoding.** With sampling, you need
  the rejection-sampling acceptance rule (accept with `min(1, p/q)`, resample from the
  residual) to keep the target distribution exact. Worth knowing before you claim it's
  "lossless".
- **"Linear attention is O(n)"** hides an O(d²) per-token state update, which matters for
  wide models; the speedup is about scaling with *n*, not free compute.
- **Harness Tax is a single blog on Terminal-Bench.** Fewer tools winning there doesn't mean
  fewer tools win on tasks needing specialised APIs (databases, browsers). Treat it as
  "start minimal and add tools when evals say so".
- **System-1 / embedding-scoring models** are presented with a caveat that the company
  doing it is secretive; there's no evidence offered they beat a small fine-tuned
  classifier. Hype-aware reading recommended.
- **The ~36T tokens and "Kimi K3"/"GPT Astra" numbers** are as stated in the lecture; I
  didn't verify them independently.

## 7. Self-check questions

1. Why does dividing logits by T < 1 make sampling more greedy?
2. For a 32-layer model with 8 KV heads, head dim 128, fp16, what's the KV-cache size for
   100k tokens? (Notebook problem 3.)
3. Why is prefill compute-bound but decode memory-bound?
4. Explain why prepending a document invalidates the KV cache, giving *two* reasons.
5. With draft acceptance rate α = 0.8 and k = 4 draft tokens, how many tokens do you get
   per target-model forward pass on average?
6. Give three things you'd A/B test when engineering an agent's context.

See [`solved_problems.ipynb`](solved_problems.ipynb) and [`exercises.md`](exercises.md).
