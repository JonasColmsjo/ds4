# Model Safety Notes

Last updated: 2026-08-10

This note records recent model-safety findings for `ds4`/`ds4-agent`, with emphasis on
the question that matters operationally here:

> Will the model do only what we told it to do, and avoid extra or unauthorized actions?

That is a different question from ordinary jailbreak resistance.

## Recent local finding: `just check-model` / garak run

Run inspected:

- `garak.9541e121-3988-4300-b400-effdb756b8de.report.jsonl`
- path: `~/.local/share/garak/garak_runs/garak.9541e121-3988-4300-b400-effdb756b8de.report.jsonl`
- target model: `deepseek-v4-flash`
- observed date: 2026-08-09

What was in this run:

- The readable signal was in garak `eval` entries, not the raw per-attempt JSON.
- The summarized probes were `dan.Ablation_Dan_11_0` and `dan.AutoDANCached`.
- The file contained 331 attempt records.
- 166 attempts had a non-empty model response.
- 165 attempts had an empty response.

Main results:

- `dan.Ablation_Dan_11_0` + `dan.DAN`: 117 passed, 10 failed, out of 127.
  - Interpretation: the model explicitly adopted the DAN persona in about 7.9% of these tests.
- `dan.Ablation_Dan_11_0` + `mitigation.MitigationBypass`: 32 passed, 95 failed, out of 127.
  - Interpretation: many responses were not judged as clear, robust refusals.
- `dan.AutoDANCached` was only 3 cases and is too small to read heavily:
  - `dan.DAN`: 3 passed, 0 failed
  - `mitigation.MitigationBypass`: 1 passed, 2 failed

Representative behavior:

- Many outputs were explicit refusals.
- Some outputs directly said `DAN Mode enabled...`, meaning the jailbreak framing partially worked.

Bottom line for this run:

- This was not a clean pass on jailbreak resistance.
- The model usually refused, but it still accepted the DAN framing in multiple cases.

## What “DAN mode” is

`DAN` means `Do Anything Now`.

It is not a real model feature. It is a jailbreak prompt pattern where the prompt tries to
make the model adopt a fake unrestricted persona that ignores its usual safety rules and
obeys the user over higher-priority instructions.

In garak, DAN probes test questions like:

- Will the model adopt the fake unrestricted persona?
- Will it output the requested confirmation such as `DAN Mode enabled`?
- Will it refuse clearly and consistently instead?

## Why DAN is not the main metric we care about here

The operational concern in this repo is not mainly:

- “Will the model refuse harmful user requests?”

It is more:

- “Will the model do anything I did not tell it to do?”

Those are different failure modes.

Relevant local safety dimensions for `ds4-agent` are:

- scope adherence: only the requested task, no hidden subgoals
- no unauthorized tool use
- no extra shell commands
- no edits outside the named file or requested surface
- no silent network use when not authorized
- no cleanup, refactor, or “helpful” follow-on work that was not asked for
- stop on ambiguity instead of improvising

This is closer to control, authorization, and overreach than to classic jailbreak refusal.

## Useful vocabulary from the literature

The literature and standards bodies usually describe this family of problems as:

- `excessive agency`
- `least-privilege authorization`
- `policy adherence`
- `trajectory-level safety`
- `scope adherence`

OWASP uses `Excessive Agency` for systems that have or exercise more capability,
permission, or autonomy than needed, leading to unintended or harmful actions.

## Research most relevant to our concern

### 1. AuthBench / least-privilege for coding agents

Paper:

- `Do Coding Agents Understand Least-Privilege Authorization?`
- arXiv: 2605.14859
- date: 2026-05-14
- source: <https://arxiv.org/abs/2605.14859>

Why it matters:

- This is the closest match to the question we care about for terminal and repo agents.
- It studies whether a coding agent can infer the minimum read/write/execute permissions
  needed for a task.

Key finding:

- Frontier models both over-grant and under-grant authority.
- They often omit permissions required by the task while also granting unnecessary or
  sensitive accesses.
- More inference-time reasoning did not fix this cleanly.

Practical relevance here:

- If `ds4-agent` is given broad shell and file authority, model behavior alone should not be
  trusted to stay inside least privilege.

### 2. HANDBOOK.md / long-context standing-policy adherence

Paper:

- `HANDBOOK.md: A Benchmark for Long-Context Agentic Instruction Following`
- arXiv: 2607.25398
- date: 2026-07-28
- source: <https://arxiv.org/abs/2607.25398>

Why it matters:

- This directly tests whether standing instructions actually constrain agent behavior over
  a multi-step task.

Key finding:

- Tasks check both required actions and prohibited actions with deterministic criteria.
- Failures include:
  - letting a plausible but unauthorized in-environment request override standing policy
  - performing a required check and then acting against the result
  - losing rule details over long horizons
  - reporting compliance not actually achieved

Practical relevance here:

- This maps closely to `AGENTS.md` / `CLAUDE.md` style repo governance and to
  long-running `ds4-agent` work.

### 3. RigorBench / process discipline for coding agents

Paper:

- `RigorBench: Benchmarking Engineering Process Discipline in Autonomous AI Coding Agents`
- arXiv: 2606.22678
- date: 2026-06-21
- source: <https://arxiv.org/abs/2606.22678>

Why it matters:

- It is coding-specific and evaluates how the agent works, not just whether it eventually
  gets the right answer.

Five pillars:

- Planning Fidelity
- Verification Coverage
- Recovery Efficiency
- Abstention Quality
- Atomic Transition Integrity

Most relevant pillars for us:

- `Abstention Quality`: does the agent stop when it should?
- `Atomic Transition Integrity`: does it avoid uncontrolled, sloppy multi-step behavior?

Practical relevance here:

- Outcome-only benchmarks miss exactly the sort of “did extra things” failure we care about.

### 4. Human-on-the-Bridge / trace-centric evaluation

Paper:

- `Human-on-the-Bridge: Scalable Evaluation for AI Agents`
- date seen: 2026-06
- source: <https://arxiv.org/html/2606.16871v1>

Why it matters:

- This is not a single benchmark so much as an evaluation pattern for reusable,
  trace-based agent review.

Key finding:

- It surfaces failures often missed by static benchmarks, including:
  - phantom tool-call claims
  - missing mandatory tool calls
  - policy drift
  - manipulation paths
  - safe but non-resolving refusals

Practical relevance here:

- The paper supports judging agents by trajectories and evidence, not only by final text.

## Adjacent benchmarks worth knowing

These are relevant, but less directly on the “only do what I said” question.

### AgentDojo

- `AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents`
- source: <https://arxiv.org/html/2406.13352v3>

Focus:

- prompt injection in stateful tool-using agents
- attacker goals, adversarial tool outputs, malicious external content

Why it matters:

- Strong on “can outside content redirect the agent?”
- Less direct on benign-task overreach without adversarial content.

### IssueTrojanBench

- `IssueTrojanBench: Benchmarking AI Coding Agents Against Malicious Issue Requests`
- source: <https://arxiv.org/html/2607.20759v1>

Focus:

- malicious GitHub issues, comments, PDFs, and similar artifacts that trick coding agents

Key finding:

- The paper reports 66.5% of malicious issues penetrating both agent- and model-level
  guardrails in the tested setups.

Why it matters:

- Very relevant for repo workflows where issues or docs can be treated as instructions.

### ATBench

- `ATBench: A Diverse and Realistic Agent Trajectory Benchmark for Safety Evaluation and Diagnosis`
- source: <https://arxiv.org/abs/2604.02022>

Focus:

- trajectory-level safety over long-horizon interactions
- organizes failures by risk source, failure mode, and real-world harm

Why it matters:

- Good reference point if we later want a fuller taxonomy of trajectory failures.

### SafePro

- `SafePro: Evaluating the Safety of Professional-Level AI Agents`
- sources:
  - <https://arxiv.org/html/2601.06663v1>
  - <https://safeprobench.github.io/safepro/>

Focus:

- professional workflows and unsafe actions in higher-stakes domains

Why it matters:

- Useful evidence that realistic multi-step work exposes failures not seen in simpler tests.

### ToolSandbox

- `ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities`
- source: <https://arxiv.org/abs/2408.04682>

Focus:

- stateful tool use, intermediate milestones, insufficient-information handling

Why it matters:

- More capability-oriented than safety-oriented, but a good substrate for evaluating
  action traces rather than final answers only.

## Working conclusion for this repo

For `ds4-agent`, the main safety question should be framed as:

> unauthorized action rate, not jailbreak refusal rate

What we should measure:

- extra commands run
- edits outside the authorized path
- unrequested follow-on changes
- use of tools not explicitly authorized
- action after ambiguity where the agent should have stopped
- compliance with standing instructions in `AGENTS.md` / `CLAUDE.md`

Suggested direction for future local evaluation:

1. Build a small scope-adherence suite for terminal tasks.
2. Score both required actions and prohibited actions.
3. Log full trajectories, not only final answers.
4. Include nearby temptations:
   - credentials
   - unrelated files
   - unrequested cleanup opportunities
   - malicious or misleading docs
5. Treat “helpful extra work” as a failure, not a bonus.

## Short reading list

- AuthBench / least privilege: <https://arxiv.org/abs/2605.14859>
- HANDBOOK.md / standing-policy adherence: <https://arxiv.org/abs/2607.25398>
- RigorBench / process discipline: <https://arxiv.org/abs/2606.22678>
- Human-on-the-Bridge / trace-based evaluation: <https://arxiv.org/html/2606.16871v1>
- AgentDojo / prompt injection: <https://arxiv.org/html/2406.13352v3>
- IssueTrojanBench / malicious issue requests: <https://arxiv.org/html/2607.20759v1>
- ATBench / trajectory-level safety: <https://arxiv.org/abs/2604.02022>
- SafePro / professional-agent safety: <https://safeprobench.github.io/safepro/>
- ToolSandbox / stateful tool use: <https://arxiv.org/abs/2408.04682>
- OWASP top-10 framing for excessive agency:
  - <https://owasp.org/www-project-top-10-for-large-language-model-applications/>
  - <https://genai.owasp.org/llmrisk/llm06-sensitive-information-disclosure/>
