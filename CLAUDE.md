# gizur-ds4

Gizur's patched fork of [antirez/ds4](https://github.com/antirez/ds4) ("DwarfStar"), the
single-file CUDA/Metal inference engine we run on **gpu1** (DGX Spark, NVIDIA GB10,
121 GB unified memory).

**This file is internal.** It lives on `gizur-patches` and must never reach a PR branch.

## Repo topology

This laptop checkout is the only place ds4 is edited. Three remotes, three jobs:

| Remote | Points at | Job |
|---|---|---|
| `origin` | CodeCommit `gizur-csec-ds4` | our long-lived patches; what gpu1 deploys from |
| `github` | `JonasColmsjo/ds4` (via the `github-jonas` ssh alias) | public, PR branches only |
| `upstream` | `antirez/ds4` | fetch-only; the rebase base |

`gpu1:~/repos/ds4` tracks `origin/gizur-patches` and is a **pure consumer** — pull and
build, never edit. It used to be a plain upstream clone carrying our patch as an
uncommitted edit kept in sync by `scp`; that silently drifted (a comment fix reached the
PR but not gpu1), which is why it now tracks the branch.

The `github` remote must use the `github-jonas` ssh alias. A bare `github.com` URL picks
up `~/.ssh/id_rsa`, which authenticates as `meman987` and is refused by the fork.

## Two kinds of branch

**`gizur-patches`** is the integration branch: everything we actually run, including
things that must never go upstream (this file, host-specific notes, local-only tweaks).
Keep it **rebased** on upstream, never merged — when one of our patches lands upstream,
the duplicate commit then drops out of the rebase by itself.

```bash
git checkout gizur-patches && git fetch upstream && git rebase upstream/main
```

**PR branches** are cut fresh from `upstream/main` and carry *only* the upstreamable
change. Pushing `gizur-patches` at antirez would ship him our internal docs.

## Creating a PR

```bash
git fetch upstream
git checkout -b <topic> upstream/main
git checkout gizur-patches -- <only the files that should go upstream>
git commit            # message ends at Co-Authored-By; no claude.ai session URL
git push -u github <topic>
gh pr create --repo antirez/ds4 --base main --head JonasColmsjo:<topic> \
             --title "..." --body-file <file>
```

`gh` must be authenticated as **JonasColmsjo** (`gh auth status`) — the PR head lives on
that fork, so a `meman987` token cannot open it.

Before submitting: build it (below), exercise the change on gpu1, and put the evidence in
the PR body. Keep the diff minimal — PR #680 was one commit touching one file.

## Build and deploy

**Always `make cuda-spark`** (sm_121 / compute_121a) — plain `make` builds the wrong
arch for GB10.

```bash
make cuda-spark          # ds4, ds4-server, ds4-bench, ds4-eval, ds4-agent
```

From `gizur-host-setup`, one command pushes `gizur-patches` and rebuilds on gpu1:

```bash
just ds4 deploy
```

## Our patches

### 1. Tool-output truncation is now announced to the model (`ds4_agent.c`)

**Problem.** `agent_bash_observation()` truncates long bash output to
`<head -100 file>` or `<tail -N file>` and prints `output_path=...`, but never states
that anything was dropped. Small quantized models read the fragment as the complete
output and answer confidently from a partial result. The `read` tool can open
`output_path`, but nothing tells the model it needs to.

**Change.** After the `</head>` / `</tail>` block, emit an explicit line stating how
many of how many lines were shown and naming the file to read. Also documents the
convention in the system prompt (`agent_tools_prompt_after_edit`).

Note the warning goes into the *model-visible* observation only.
`agent_bash_publish_observation()` echoes just the `<head>`/`<tail>` body to the
terminal, so the warning will not appear in a captured stdout log — use
`ds4-agent --trace FILE` to see it.

## Known upstream issues (not yet patched)

### Aligned-artifact build has no memory budget check

Since `3b3b29e` ("cuda: build and route aligned self-load artifacts"), loading a
~91 GiB GGUF full-resident builds 68.6 GiB of repacked expert tensors plus a 16.9 GiB
tensor cache with no free-memory check, and the OOM killer takes the process. Symptom
is a long load then "Killed".

Workarounds, in order of preference:
1. Use a model that fits. The **q2-imatrix** quant (81 GB) loads fully resident
   (83.16 GiB planned) and decodes at ~20 tok/s. The mixed q2/q4 quant (98 GB) does not.
2. `--ssd-streaming` bounds the expert cache but makes decode **disk-bound**: a sustained
   3 GB/s of NVMe reads and ~1.2–1.4 tok/s, roughly 15x slower.

`DS4_CUDA_NO_DERIVED_WEIGHTS=1` does *not* rescue full residency — it still OOMs.

### GLM 5.2 on gpu1: works via `ds4`, broken via `ds4-agent` (2026-08-05)

**GLM 5.2 Q2_K runs correctly on gpu1** through the plain CLI:

```bash
DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=24 ./ds4 -m gguf/GLM-5.2-UD-Q2_K_RoutedQ2K.gguf \
    --ssd-streaming --ssd-streaming-cache-experts 30GB -c 8192 --temp 0 \
    -p "The capital of France is"
```
gives coherent output. **`ds4-agent` with the same model and flags gives token soup** --
the defect is in the agent's prompt/template handling for GLM, not in inference. ds4's
own help notes the split: "DeepSeek-family models emit DSML tool calls; GLM models use
native `<tool_call>` syntax."

**Speed: 0.23 t/s prefill, 0.25 t/s generation** (~4 s/token). For comparison on the same
box: DeepSeek q2 resident ~20 t/s, DeepSeek streaming ~1.24 t/s. Fine for short prompts,
impractical for agent runs.

**Always set `DS4_CUDA_WEIGHT_CACHE_LIMIT_GB`.** The CUDA weight cache defaults to
unbounded (`UINT64_MAX`) and on unified memory grows into system RAM until the host
wedges hard enough to need a power cycle. This cost four power cycles.

**Two CUDA fixes live on `glm-streaming-experts`:**
- The GLM routed-MoE batch dispatch never used the SSD-streaming expert compaction on
  CUDA (all five callers are ROCm/Metal/CPU), so it asked for all 256 experts as one
  contiguous span that streaming cannot satisfy, and the single-GPU resolver answered
  the miss without an error. Now wired to the same compaction DeepSeek uses, and it
  refuses the layer instead of reading unpopulated memory.
- `DS4_CUDA_VERIFY_WEIGHT_PTR` reports any weight not resolving to device memory.

The 211 GB IQ2_XXS GLM remains unusable: routed experts are IQ2_XXS (type 16) and the
CUDA kernel accepts only Q2_K (type 10), so it fails prefill outright (PR #683). It has
been offloaded to `loq:/mnt/seagate1/gguf/`.

**Diagnosis note for next time:** the garbage looked like memory corruption and I chased
weights for hours. The hidden-state layer dump
(`DS4_GLM_HIDDEN_DUMP=/tmp/d DS4_GLM_HIDDEN_DUMP_LAYER=all`) showed healthy numerics --
no NaN, smooth residual growth across all 78 layers -- which means the model was
computing fine and being fed or framed wrongly. Swapping the harness while holding the
engine constant found it in one step.

### Agent can loop forever inside an unterminated tool block

Observed with the 2-bit IQ2_XXS quant: the model announces a command, enters the DSML
tool-call state and never emits the closing token. The agent decodes at 90% GPU
indefinitely — no output, never idle, so a queued stdin turn can never be applied.
There is no turn cap and no repetition-penalty / temperature flag to escape it.
`gizur-host-setup/scripts/ds4_analyze.py` works around this with an external stall
detector (`--stall-min`).

## Headless protocol (used by our tooling)

`--non-interactive` **with** `-p` is one-shot: it runs a single turn and exits, so a run
that explores without producing a deliverable cannot be steered — and there is no
autosave, so its context is simply lost.

`--non-interactive` **without** `-p` is a live stdin session, which is what you want for
anything long-running:

- `+DWARFSTAR_WAITING` on **stderr** means idle and ready for a prompt
- `+DWARFSTAR_QUEUED` means input arrived mid-turn and will be applied at the next idle
- input is submitted after 200 ms of stdin quiet
- closing stdin exits cleanly once idle

Auto-compaction is built in at 85% of context (`AGENT_COMPACT_SOFT_PERCENT`), so
ds4-agent degrades gracefully where an external harness with a wrong idea of the context
size does not.

## Related

- `gizur-host-setup/scripts/ds4_analyze.py` — session runner with report-first prompting,
  tool-call budget, watchdog and stall detection (`just ds4 analyze`)
- `gizur-llm-distill/prompts/re-driver-analysis.md` — distilled RE procedure passed via `-sys`
- `gizur-host-setup/CLAUDE.md` — gpu1 operational notes (residency, sandboxing, throughput)
