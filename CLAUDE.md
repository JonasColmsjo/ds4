# gizur-ds4

Gizur's patched fork of [antirez/ds4](https://github.com/antirez/ds4) ("DwarfStar"), the
single-file CUDA/Metal inference engine we run on **gpu1** (DGX Spark, NVIDIA GB10,
121 GB unified memory).

Upstream is tracked as the `upstream` remote. Our work lives on **`gizur-patches`**;
keep it rebased on upstream `main` rather than merging, so patches stay reviewable and
easy to submit back.

```bash
git fetch upstream && git rebase upstream/main
```

## Build

**Always `make cuda-spark`** (sm_121 / compute_121a) — plain `make` builds the wrong
arch for GB10.

```bash
make cuda-spark          # ds4, ds4-server, ds4-bench, ds4-eval, ds4-agent
```

Deploy is push-based: build on gpu1 from a pushed checkout, never edit in place on the
host. The live checkout is `gpu1:~/repos/ds4`.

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
  tool-call budget, watchdog and stall detection (`just ds4-analyze`)
- `gizur-llm-distill/prompts/re-driver-analysis.md` — distilled RE procedure passed via `-sys`
- `gizur-host-setup/CLAUDE.md` — gpu1 operational notes (residency, sandboxing, throughput)
