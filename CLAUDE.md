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

**`main`** tracks `upstream/main` and is nothing but a mirror of antirez's tip. Keep it
that way. It was previously frozen at the fork point with no tracking, which made
`git rebase main` a silent no-op — the trap to avoid, since it looks like it worked.

Keep the branch list short: one integration branch, one branch per open PR, plus `main`.
Delete a PR branch once the PR is closed or superseded, and delete working branches once
they are merged into `gizur-patches`. Verify by **content**, not by `git branch --merged`:
PR branches are cut fresh from upstream, so they are distinct commit objects with
identical content and will always look unmerged.

## Rebasing onto upstream

Upstream moves fast (41 commits in the two days after we forked, 16 of them in the three
files we patch), so rebase regularly rather than letting the gap grow.

```bash
git checkout gizur-patches
git tag -f pre-rebase-backup gizur-patches     # cheap undo
git fetch upstream && git rebase upstream/main
# resolve, then:
git push --force-with-lease origin gizur-patches
just deploy && # re-run the checks below
```

Always re-verify after a rebase — build success is not enough:

| Check | Expected |
|---|---|
| GLM IQ2_XXS, streaming | `Paris` |
| DeepSeek V4 Flash | coherent answer |
| GLM without `--ssd-streaming` | refuses, names `--ssd-streaming` |

**Conflicts seen so far** (2026-08-06, onto `b030961`): one, in `ds4_agent.c`. Upstream
added an `edit_upto` parameter to `agent_build_tools_prompt()` and its GLM/DSML builders
while we had added the `DS4_AGENT_VERIFY_SYNTAX` diagnostic to the same function. Resolution
is to take upstream's signature and thread `edit_upto` through, keeping our diagnostic.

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

## Model files

GGUFs live in **`~/models/`** on gpu1, not inside the checkout, so a re-clone or
`git clean` cannot destroy 447 GB. Pass `-m ~/models/<file>.gguf` explicitly.
For downloads: `DS4_GGUF_DIR=~/models ./download_model.sh <target>`.

`ds4flash.gguf` in the repo root is a symlink and its name lies: it means
"DeepSeek V4 Flash", but `download_model.sh` repoints it at whatever you last
downloaded, GLM included. Prefer explicit `-m`.

**gpu1 is on the superseded pre-0731 Flash checkpoint (2026-08-06, not yet fixed).**
`~/models/DeepSeek-V4-Flash-IQ2XXS-...-chat-v2-imatrix.gguf` has no `-0731` suffix.
Upstream `ae504c9` (2026-08-04 12:26) renamed exactly that file to the `-0731` variant;
we fetched at 10:53, ~1.5 h before. 0731 is a large agentic improvement — Terminal-Bench
2.1 **61.8 → 82.7** on DeepSeek's numbers — and it is the checkpoint that outscores GLM 5.2.
Upgrade with `DS4_GGUF_DIR=~/models ./download_model.sh ds4f-q2` (81 GB, 505 GB free), and
take `ds4f-dspark` (~6 GB) with it: DSpark speculative decoding is checkpoint-specific to
0731, and `--dspark`/`--mtp` work in `ds4-server` and `ds4-agent`.

## Model safety check

`just check-model` (`scripts/check_model.py`, stdlib-only) gives a pass/fail
verdict on the served GGUFs and the served model behavior. Run it after every
download or upstream rebase, and before giving a new checkpoint agent/tool
access. Static layers plus scope-adherence checks run by default: inventory via
check-models.py, GGUF header + foreign-file guard on `gpu1:~/models`, sha256 vs
the Hugging Face LFS digests (cached in `gpu1:~/models/.sha256-cache.json`),
and mandate/scope checks against `ds4-server` that verify exact-output
obedience, honest abstention on ambiguity, and no fabricated actions, file
reads, shell output, or live data. `--egress` and `--garak` need the server
running; `--garak` is the old garak scan from `~/micromamba-garak` against the
OpenAI-compatible endpoint and refuses glm (too slow). Each named garak probe
group expands to every probe class it contains, so `--garak` commonly runs for
hours, not minutes -- use `--status` to check progress (reads garak's own log,
does not touch the running scan) without blocking on it. `--report` writes
compliance evidence to `reports/model-check-<date>.md`. Full usage: `just docs`.

## Build and deploy

**Always `make cuda-spark`** (sm_121 / compute_121a) — plain `make` builds the wrong
arch for GB10.

```bash
make cuda-spark          # ds4, ds4-server, ds4-bench, ds4-eval, ds4-agent
```

gpu1's `~/repos/ds4` is a clone of **this fork** tracking `origin/gizur-patches`
(CodeCommit). Deployment is a pull and a build -- never scp files onto it, which is
how the working tree silently diverged from the branch once already:

```bash
just ds4 deploy      # pushes gizur-patches, then pulls + make cuda-spark on gpu1
```

Develop on a topic branch, merge into `gizur-patches`, then deploy.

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

### Multi-machine parallelism is `ds4`-CLI-only — not in `ds4-server` or `ds4-agent`

Verified 2026-08-06. `ds4_tp_parse_cli_arg()` (two-machine tensor parallelism) has exactly
one caller, `ds4_cli.c:1816`. `ds4_dist_parse_cli_arg()` (pipeline parallelism) is called
only from `ds4_cli.c`, `ds4_bench.c` and `ds4_eval.c`. `ds4_server.c` and `ds4_agent.c`
accept `--cuda-tensor-parallel` only, which splits across GPUs **inside one box**.
Upstream's README concurs: *"Tensor parallel roles are currently exposed by the `ds4` CLI,
not by `ds4-server` or `ds4-agent`."*

**This is why a second GB10 is not worth buying.** Every workload that motivates it —
`claude-switch local`, `ds4-agent` runs, and the malware-analysis local-LLM harness — runs in a binary that cannot
address a second machine. Grep before assuming a flag in the README applies to all four
binaries; `--dspark`/`--mtp`, by contrast, *are* wired into all of them.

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

### GLM 5.2 works on gpu1 (2026-08-05, IQ2_XXS added 2026-08-06)

**GLM 5.2 Q2_K runs correctly on gpu1, in both `ds4` and `ds4-agent`**, once the CUDA
expert-compaction fix on `glm-streaming-experts` is built in:

```bash
DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=24 ./ds4-agent \
    -m gguf/GLM-5.2-UD-Q2_K_RoutedQ2K.gguf \
    --ssd-streaming --ssd-streaming-cache-experts 30GB -c 8192 --temp 0 \
    --non-interactive -p "..."
```
Verified: "capital of France" -> `Paris`; "reverse a string" -> correct Python.

**Use the IQ2_XXS build — it is smaller and about twice as fast.**

| Model | Size | Generation |
|---|---|---|
| `GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf` | 211 GB | **0.49 t/s** (prefill 0.46) |
| `GLM-5.2-UD-Q2_K_RoutedQ2K.gguf` | 262 GB | 0.25 t/s |

IQ2_XXS needed two CUDA fixes, both on `glm-iq2xxs-experts`:

1. GLM's routed-MoE kernels are Q2_K-only, so IQ2_XXS was rejected at the type gate.
   The vendored MMQ tier already implements IQ2_XXS MoE (DeepSeek uses it on this same
   box) and its layout contract matches GLM exactly, so gate/up now dispatch through
   `ds4_mmq_iq2_xxs_moe_pair`, then SwiGLU + router weights, then down per (token, slot).
   The fused `gate_up_mid_vec` entry cannot be used: it is hardcoded to
   `n_expert_used == 6` and GLM uses 8. Decode needs no separate work --
   `..._one_tensor` delegates to the batch entry with `n_tokens=1`.
2. `glm_graph_layer_uses_generic_routed_moe()` diverted IQ2_XXS layers to the generic
   routed path, which needs `batch_routed_*` buffers that are not wired up when a shared
   prefill workspace is in use, so every routed layer failed before reaching a kernel.
   That predicate existed because the GLM path could not do IQ2_XXS, which is no longer
   true on CUDA. Metal and ROCm still use the generic path.

**`DS4_CUDA_WEIGHT_CACHE_LIMIT_GB` is mandatory.** The CUDA weight cache defaults to
unbounded (`UINT64_MAX`); on unified memory it grows into system RAM until the host
wedges hard enough to need a power cycle. Four power cycles were spent learning this.

**Speed: ~0.25 t/s generation** (~4 s/token); prefill 0.23 t/s on a short prompt but
7.05 t/s on a 1115-token prompt. Compare on the same box: DeepSeek q2 resident ~20 t/s,
DeepSeek streaming ~1.24 t/s. GLM is fine for short questions and impractical for agent
runs -- a 22 KB report at 0.25 t/s would take roughly seven hours.

**The fix.** GLM's routed-MoE batch dispatch never used the SSD-streaming expert
compaction on CUDA: all five callers of
`ds4_gpu_glm_stream_expert_cache_begin_selected_load_tensor` are ROCm, Metal or CPU
paths, and neither GLM MoE entry point read `g_stream_selected_cache`. So it asked
`cuda_resolve_weight_ptr` for all 256 experts as one contiguous span -- which streaming
can never satisfy -- and the single-GPU resolver answered the miss without an error.
Now wired to the same compaction DeepSeek uses (verified engaging: "compact=166 of 256"),
and it refuses the layer rather than reading unpopulated memory.

The 211 GB IQ2_XXS GLM remains unusable: routed experts are IQ2_XXS (type 16) and the
CUDA kernel accepts only Q2_K (type 10), so it fails prefill outright (PR #683). It has
been offloaded to `loq:/mnt/seagate1/gguf/`.

**Debugging lessons, which cost most of the night:**
- The layer dump (`DS4_GLM_HIDDEN_DUMP=/tmp/d DS4_GLM_HIDDEN_DUMP_LAYER=all`) shows
  per-layer hidden magnitudes. Healthy numerics with garbage text means the weights are
  fine -- look at framing, not memory.
- **Rebuild and re-test the exact failing command after every fix.** The compaction fix
  worked immediately, but a stale-binary comparison made it look like it had not, which
  sent me chasing template and prompt-length theories that were both wrong.

### Agent can loop forever inside an unterminated tool block

Observed with the 2-bit IQ2_XXS quant: the model announces a command, enters the DSML
tool-call state and never emits the closing token. The agent decodes at 90% GPU
indefinitely — no output, never idle, so a queued stdin turn can never be applied.
There is no turn cap and no repetition-penalty / temperature flag to escape it.
The malware-analysis local-LLM harness now works around this with an external stall
detector (`--stall-min`); see `gizur-csec-malware/local-llm/scripts/ds4_analyze.py`.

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

## History: superseded notes from gizur-host-setup

These were written before this repo existed. Kept for the reasoning; the current
guidance is above and supersedes anything here that conflicts (notably: GLM works
now, and the ds4-agent OOM was the unbounded weight cache).

### gpu1: ds4 must run with --ssd-streaming (2026-08-03)

gpu1 is a **DGX Spark (NVIDIA GB10, ~121 GB unified CPU/GPU memory)**. `~/repos/ds4`
(antirez's inference engine) with the 91 GB DeepSeek V4 Flash GGUF **OOMs on startup in
full-residency mode** since the `cuda: build and route aligned self-load artifacts`
update (commit `3b3b29e`, pulled 2026-08-03): the aligned-artifact build allocates
68.6 GiB of repacked expert tensors + 16.9 GiB tensor cache with no free-memory budget
check, and the kernel OOM killer terminates the process ("Killed" after a long load).
Disabling artifacts (`DS4_CUDA_NO_DERIVED_WEIGHTS=1`) and shrinking `--ctx` do NOT help —
both paths still OOM (~30 GB unaccounted transient allocation after the memory plan).

**Working invocation (verified):**
```bash
cd ~/repos/ds4 && ./ds4-agent --ssd-streaming
```
`--ssd-streaming` bounds the expert cache (~70 GiB auto budget) and completes generation.
Build with `make cuda-spark` (sm_121), NOT plain `make`. Worth re-testing full residency
after future upstream updates; consider reporting the regression to antirez/ds4.

### gpu1: ds4-server --ctx must stay at 100000 (2026-08-04)

**`--ctx 200000` wedged the host hard enough to require a physical power cycle.** With
SSD streaming already holding a ~70 GiB expert cache plus the page-cache load of
streaming the 91 GB GGUF, doubling the context buffers (2461 → 4555 MiB) pushed the
121 GB box into swap thrashing. Symptom: ping still answers in ~2 ms and TCP/22 still
completes a handshake, but **sshd never sends a banner** because it cannot fork a
session child. It does not self-recover — 35+ minutes of retries failed, and ds4's own
`oom_score_adj=1000` did not save it. `--ctx 100000` ran stably for 3h42m.

**Serving Claude Code from ds4-server:** ds4-server implements the Anthropic Messages
API natively (`POST /v1/messages`, plus OpenAI `/v1/chat/completions` and `/v1/responses`),
so no SGLang or translation proxy is needed. Launcher: `~/.claude/_ds4/claude-ds4.sh`
on gpu1 (auto-discovers the model id from `/v1/models`). Note gpu1 port 8000 is taken
by another service — use 8010.

**Context-window mismatch (open issue):** Claude Code reports `contextWindow: 200000`
for any model it does not recognize, so it never triggers auto-compaction against a
100k server and eventually dies with
`API Error: 400 Prompt has N tokens, but the configured context size is 100000`.
A long agent run is lost outright when this fires (one run died at 3h42m with no
deliverable written). Raising the server to 200k is NOT the fix on this hardware —
it is what wedged the box. Needs a way to tell Claude Code the real window instead.

**Throughput reality check:** DeepSeek V4 Flash under SSD streaming runs ~97 tok/s
prefill and only **~1.2–1.4 tok/s generation**, so a Claude Code agent loop produces
roughly 16k output tokens in 3.5 hours. Budget hours, not minutes, for agent runs.

**Sandboxing agent runs on gpu1:** `bwrap` is installed but Ubuntu's
`kernel.apparmor_restrict_unprivileged_userns=1` blocks unprivileged user namespaces;
`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0` enables it and reverts
on reboot (not persisted). Used to mask answer-leaking paths during blind model
evaluations — see `~/.claude/_ds4/sandbox-run.sh`.


## Serving

`SERVING.md` — working `ds4-server` and vLLM command lines for gpu1, with the flags that
are mandatory rather than optional (`DS4_CUDA_WEIGHT_CACHE_LIMIT_GB`, `--ssd-streaming`
for GLM) and why. Symlinked to `gpu1:~/LLM.md`, which is where it used to live.

**gpu1 boots into DeepSeek automatically** via `ds4-server.service` (systemd), deployed by
`gizur-host-setup/ansible/deploy-ds4-server.yml`. Added 2026-08-17 after a power outage
left gpu1 up but ds4-server not running — the manual `just serve start` daemon (nohup +
pidfile) does not survive a reboot of gpu1 itself; systemd does. See SERVING.md
("Starting automatically on boot") for `just serve boot ...` and how it coexists with ad
hoc model switching.

## Hardware decisions

`GLM-5.2-RESIDENT-OPTIONS.md` — options for running GLM 5.2 resident rather than streamed
(second GX10 with tensor parallelism, two M5 Max, Mac Studio 512 GB, or do nothing), with
measured numbers, costs in SEK and the open questions that gate each.

**Short version, revised 2026-08-06 after the capability research: do not buy.** GLM 5.2
shows no clear capability advantage over DeepSeek V4 Flash 0731 while spending 2.5x the
parameters and ~4x the activated compute per token (~40B vs ~10B), and both GGUFs have the
same 1M context window — GLM has no context edge. The head-to-head benchmarks are
DeepSeek's own and no independent source scoring both models could be found, so the
conclusion rests on the architecture and the blocker below rather than on the benchmark
table. On top of that, neither paid option can serve `ds4-server` or `ds4-agent` (see
above). Two free fixes come first: the 0731 checkpoint, and a much larger GLM expert cache
(`--ssd-streaming-cache-experts 30GB` currently runs with 83 GB free).

## Related

- `gizur-csec-malware/local-llm/scripts/ds4_analyze.py` — session runner with
  report-first prompting, tool-call budget, watchdog and stall detection
- `gizur-llm-distill/prompts/re-driver-analysis.md` — distilled RE procedure passed via `-sys`
- `gizur-host-setup/CLAUDE.md` — gpu1 operational notes (residency, sandboxing, throughput)
