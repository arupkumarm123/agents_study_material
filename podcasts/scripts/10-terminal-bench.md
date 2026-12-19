# Episode 10 — Evaluating agents with Terminal-Bench and Harbor
Source: lectures/10-terminal-bench/README.md (CS329Z Lecture 10, guest speakers Alex Shaw and Ryan Marten). Hosts: Maya (explainer), Sam (skeptic).

MAYA: Welcome to Agents, Unpacked. I'm Maya.
SAM: I'm Sam. Today's a guest lecture: Alex Shaw and Ryan Marten, the creators of Terminal-Bench and the Harbor evaluation framework.
MAYA: The talk has two halves. Alex argues that evaluation is becoming the job. Ryan explains how to evaluate agents well.
SAM: Start with Alex's thesis.
MAYA: Software used to be deductive. Humans write rules, the program applies them, and in principle you can know what it does by reading the code. Machine learning made software inductive: you give inputs and outputs, and training infers the rules. Agents push this further. Their behaviour isn't readable from their code, and agent-generated code is increasingly treated as a black box judged by tests. So outputs, not rules, become the source of truth, and the human role shifts from specifying and implementing toward evaluating.
SAM: He also had a fun history moment.
MAYA: Yes. In 1954, Fortran was predicted to "virtually eliminate coding and debugging".
SAM: A prediction that aged about as well as some current ones might. And here's my pushback on the thesis: it's overstated. Generated code can still be read, type-checked, fuzzed and formally verified. Treating it as a black box is a choice about cost, not a law. In safety-critical software, deductive assurance becomes more important when code is generated, not less. Evals complement specification, they don't replace it.
MAYA: And "evals as the source of truth" moves the trust problem rather than removing it.
SAM: Exactly. Which Ryan's half actually addresses well.
MAYA: Ryan's core insight: bash is the one tool to rule them all. Almost anything you can do on a computer, you can do in a terminal, and language models are good at writing commands. A Terminal-Bench task is a small package: an instruction, an environment, usually a Dockerfile, a reference solution, and tests, which are the verifier.
SAM: Where did it come from?
MAYA: From the K Prize, a continuously refreshed SWE-bench competition. The team asked: why must a task be a GitHub issue plus a pull request plus unit tests? First commit was January 2025. Now it has over a hundred seventy contributors, has been run over seven million times, and appears in model cards. One example task: produce a 3D CAD file from a 2D schematic, with tests checking validity, watertightness, volume, surface area and inertia. Domains span programming, networking, security, biology, chemistry, music and design.
SAM: And they borrowed vocabulary from Anthropic's evals post.
MAYA: Task, trial, benchmark, verifier or grader, trajectory or transcript, evaluation harness, agent harness. Benchmark plus evaluation harness plus agent harness equals running your evals.
SAM: Now the meat: writing tasks.
MAYA: Three hard things. Align the instruction and the verifier. Prevent reward hacking. Make the task realistic, fair and interesting. Instructions should be fully specified, as concise as possible, and as natural as what a person would type into a coding agent. Remove details the agent can discover itself, like software versions.
SAM: Environments?
MAYA: Simulate the production distribution. Real software and services over mocks, even multi-container setups. As open-world as possible, but the internet brings non-stationarity, contamination and safety issues. Bake dependencies into the image to reduce flakiness. One task even added distractor assets to make it realistic.
SAM: And the line I liked best: verifiers are classifiers.
MAYA: Yes. Think in false positives and false negatives. Map each requirement in the instruction one to one onto a test. Programmatic checks are reliable. LLM judges add randomness and need their own evals.
SAM: And reward hacking?
MAYA: "Probably never ending." Models may find zero-days in your infrastructure. Harbor can run the agent and the verifier in separate containers, passing only artifacts, and the agent container is torn down first. But artifacts can be code, so the verifier must also guard against arbitrary execution. Their example: bugs in the Lean proof checker let agents "prove" things they shouldn't.
SAM: And solutions?
MAYA: Not hard-coded answers. Programs that act in the environment like an agent would, so they also test the environment and verifier.
SAM: Then infrastructure and maintenance, which I think is the strongest part of the talk.
MAYA: Infrastructure must be reliable, reproducible, fast and portable. The real limits are token rate limits, sandbox quotas and container registries. And the same task format serves testing, training and production. The tasks companies sell to labs for training look exactly like these.
SAM: Flag that. They said it with some pride. It's also the contamination risk. When a public benchmark's format is the training format, keeping the test set clean gets harder.
MAYA: Maintenance: tasks are software, so they have bugs. Before release: static checks, agent judges asking "is every requirement tested?", running the oracle, which is the reference solution, running frontier agents, and running "cheat" agents, then reading trajectories. Often the reason you think a task is hard isn't why it's actually hard, for example, a broken package.
SAM: And after release, new models bring new reward hacks and new false negatives, correct solutions the verifier rejects.
MAYA: So they use semantic versioning for tasks. Some changes require re-running agents, like a changed instruction or environment. Some only require re-grading stored artifacts, like a verifier fix. Some let you reuse results. And they publish full receipts: every trial's trajectory, logs, artifacts and rewards.
SAM: I'd add one QA check they didn't mention: the null agent. Run an agent that does nothing. If it passes, your verifier is broken. It's cheap and underused.
MAYA: Q and A had good bits. Simulated users: you can run a user agent that drives the agent under test, but it's another random component that needs its own eval. "Evals all the way down." SWE-bench versus Terminal-Bench: SWE-bench is real repos with large contexts, Terminal-Bench is more diverse but less directly sourced from real data. And can agents create evals by watching people work? One observed episode is one data point for the classifier. Drawing the verifier's decision boundary is the hardest and most valuable part, so human time is best spent there.
SAM: And the receipts story.
MAYA: A community member plotted lines of code per model from the published trajectories, and found sloppier solutions from one model. A question you can only answer with full receipts.
SAM: Now the paper critique. Terminal-Bench two point oh has eighty-nine hard tasks, and frontier agents score under sixty-five percent. Eighty-nine tasks is small. A model at fifty percent has a ninety-five percent confidence interval of about plus or minus ten points from task sampling alone, before trial-to-trial randomness. A few points' difference between agents means nothing without paired analysis and multiple trials.
MAYA: Other critiques?
SAM: "Hard" is relative to today's agents, so it has a short shelf life, which versioning addresses. Community-sourced tasks give breadth but aren't a sample from real usage, so "agents can do X percent of terminal work" isn't what it measures. It measures X percent of these tasks. Binary rewards discard partial progress, fine for a leaderboard, weak for training or diagnosis. And no verifier precision or recall numbers were shown for Terminal-Bench itself. If verifiers are classifiers, publish their error rates.
MAYA: Plus usage counts measure popularity, not validity.
SAM: Right. Once a benchmark is in model cards, it's a target. Goodhart's law. That raises the value of hidden or refreshed test sets.
MAYA: Research frontiers. Building verifiers at scale and measuring their precision and recall. Reward hacking as capabilities grow, including sandbox escape and checker bugs, with red-team agents in QA. Realistic environments: messy file systems, multi-service infrastructure, simulated users, reproducible internet access. Benchmark maintenance and comparability across versions. The overlap between eval and training data. And statistics, with small task counts.
SAM: And the safety one: agents posting on public sites during evaluation. That connects straight to the Hugging Face incident from episode eight.
MAYA: The speakers also said they won't write the benchmarks that define the frontier for ten years. Harbor exists so domain experts can build evals for what they understand.
SAM: Which is the right ambition. The process they described, oracle and cheat agents, isolation, regrading, receipts, transfers to any eval you'll ever build. That's the real takeaway, more than the benchmark itself.
MAYA: Quiz to take away. Your verifier passes the reference solution. Does that prove it's correct?
SAM: No. Passing the oracle shows it accepts one correct answer. Run a null agent and a cheat agent to check it rejects wrong ones.
MAYA: Next episode: what data do agents need? Thanks for listening.
