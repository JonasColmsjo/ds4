# Serving models on gpu1

Working command lines for gpu1 (ASUS Ascent GX10, GB10, 128 GB unified).
Was `gpu1:~/LLM.md`; now lives here and is symlinked back.

## ds4-server

**`DS4_CUDA_WEIGHT_CACHE_LIMIT_GB` is not optional.** The CUDA weight cache defaults to
unbounded, and on unified memory it grows into system RAM until the host wedges hard
enough to need a power cycle. This cost four power cycles before it was understood.

Models live in **`~/models/`**, not in the repo. Pass `-m` with a full path — the
`ds4flash.gguf` symlink in the repo root is named for DeepSeek V4 **Flash** but points at
whatever was downloaded last, so it lies.

### Run it as a daemon

```bash
just serve start deepseek 8000    # launch the 0731 Flash on port 8000
just serve status                 # is it alive, on which port?
just serve stop                   # SIGTERM, then SIGKILL after 1 s
just serve start glm 8000         # the streaming GLM, same port
just serve                        # default: start deepseek on 8000
```

The target ssh's into gpu1 and launches ds4-server under `nohup setsid`, with stdin from
`/dev/null` and both stdout and stderr redirected to `~/ds4-server.log` on gpu1. The pid
is written to `~/ds4-server.pid`, so `just serve stop` is a clean kill by pid rather than
a `pkill` that could catch the wrong process. `start` waits two seconds and re-checks the
pid before reporting success; if the server crashed it prints the last 20 log lines.

`start deepseek` automatically enables `--dspark`/`--mtp` if the DSpark support GGUF is
present, and falls back to plain 0731 otherwise with a printed warning. `start glm` passes
`--ssd-streaming --ssd-streaming-cache-experts 30GB` regardless.

Run `just serve stop` before re-running `start` — it refuses to launch while a pid file
points at a live process. The ds4-server itself also holds an instance lock; trying to
launch a second one exits immediately with "another ds4 process is already running".

### Starting automatically on boot

`just serve start` (above) is a manual, ad hoc daemon: `nohup setsid` plus a pid file in
`~/`. It does **not** survive a reboot of gpu1 itself — confirmed 2026-08-17, when a power
outage left gpu1 up but ds4-server not running until someone noticed.

**`ds4-server.service`** (systemd, deployed by `gizur-host-setup`'s
`ansible/deploy-ds4-server.yml`) is the fix: it starts DeepSeek V4 Flash 0731 (+ DSpark if
present) on port 8000 whenever gpu1 boots, `After=network-online.target
nvidia-persistenced.service`. `ExecStart` runs `scripts/ds4-server-launch.sh` (in this
repo, deployed by `git pull` like everything else — the ansible playbook only installs the
unit file) in the foreground; systemd is the supervisor instead of the nohup/pidfile
scheme, and `Restart=on-failure` with a 3-in-300s start limit keeps a bad checkpoint from
crash-looping forever.

```bash
just serve boot status              # is the boot service alive?
just serve boot logs                # journalctl -u ds4-server
```

It shares ds4-server's instance lock with the manual daemon, so only one can run at a
time. To switch to GLM temporarily:

```bash
just serve boot stop                # free the instance lock
just serve start glm 8000           # ad hoc — will not survive the next reboot
# ... when done:
just serve stop
just serve boot start               # back to the boot default (DeepSeek)
```

### GLM 5.2 (211 GB, streamed)

```bash
cd ~/repos/ds4 && DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=24 ./ds4-server \
    -m ~/models/GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf \
    --ssd-streaming --ssd-streaming-cache-experts 30GB \
    --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192 \
    --host 0.0.0.0 --port 8000
```

Verified 2026-08-06: memory plan 52.86 GiB (KV 17.74 + buffers 4.19 + resident 0.94 +
expert cache 25.35 + prefill reserve 4.64), 83 GB still free, `/v1/models` reports
`glm-5.2`, chat completions coherent.

- `--ssd-streaming` is **required** — 211 GB does not fit in ~113 GiB usable. Without it
  the memory guard refuses and tells you so.
- `--ssd-streaming-cache-experts 30GB` gives 2797 cached experts against the 608 a token
  needs. Leave it out and the auto budget can undershoot and thrash.
- Needs the CUDA fixes on `gizur-patches` (PR #717). Stock upstream cannot run IQ2_XXS
  GLM on CUDA at all.
- **~0.49 t/s decode.** Fine for short questions; a long report takes hours.

> **The 30GB cache is almost certainly too small — untested headroom, 2026-08-06.**
> The run above leaves **83 GB free**. Upstream's auto budget is "80% working set minus
> non-routed weights", far above 30 GB, and `ds4_help.c` notes GLM **demand-fills unless
> `--ssd-streaming-preload-experts N` is passed explicitly**, so the cache also starts cold.
> Upstream measures a single M5 Max streaming this same GGUF at **4.8 t/s against our
> 0.49 t/s**. Some of that 10x is Mac bandwidth and a faster SSD, but cache residency is a
> lever we have never pulled. Raise it **incrementally** and watch free memory —
> overshooting is what cost four power cycles.

### DeepSeek V4 Flash (87 GB, resident — the fast one)

> **Status 2026-08-07.** `just models` reports the 0731 GGUF as `[CURRENT]` and the
> pre-0731 file as `[SUPERSEDED]`. Both still sit in `~/models/`; nothing has been
> deleted. The DeepSeek command line above points at 0731; `just ask deepseek` is also
> updated. DSpark support GGUF (`DS4F_DSPARK_FILE`) is still missing — see
> "Checking for model updates" below to install it and enable speculative decoding.

```bash
cd ~/repos/ds4 && DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=48 ./ds4-server \
    -m ~/models/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
    --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192 \
    --host 0.0.0.0 --port 8000
```

No `--ssd-streaming`: it fits resident, which is why it runs at **~20 t/s** — roughly 40x
GLM. Prefer this unless something specifically needs GLM.

After the 0731 upgrade, add speculative decoding:

```bash
cd ~/repos/ds4 && DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=48 ./ds4-server \
    -m ~/models/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
    --mtp ~/models/DeepSeek-V4-Flash-DSpark-support-0731.gguf --dspark \
    --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192 \
    --host 0.0.0.0 --port 8000
```

The support GGUF adds its own weights and runtime state to the memory requirement, so
re-check the memory plan. DSpark helps most on predictable continuations such as code and
can be neutral or slower on low-yield prompts — it is opt-in for that reason.

### Multi-machine parallelism is not available here

**Neither `ds4-server` nor `ds4-agent` can drive a second machine.** `ds4_tp_parse_cli_arg()`
(two-machine tensor parallelism) is called only from `ds4_cli.c`, and
`ds4_dist_parse_cli_arg()` (pipeline parallelism) only from `ds4_cli.c`, `ds4_bench.c` and
`ds4_eval.c`. Both binaries accept `--cuda-tensor-parallel`, which splits across GPUs
*within one box* — not across hosts. Upstream says the same in its README. This is why a
second GB10 would not accelerate anything served from this file.

### Checking for model updates

`just models` answers three questions at once: do gpu1's files match what
`download_model.sh` expects, which canonical files are still missing, and — with
`--remote` — whether Hugging Face has gained a checkpoint the tree doesn't reference.
Exit status is **1** when anything is stale or missing, so it scripts cleanly.

**Status 2026-08-07.** The 0731 Flash GGUF is downloaded and `[CURRENT]`; the pre-0731
file is still there as `[SUPERSEDED]`. DSpark support GGUF is still missing — that is the
only outstanding fix. Run `just models` after every upstream rebase; filename drift is
silent, since the old GGUF keeps loading and serving perfectly and just is an older model.

### What the upgrade actually buys

The 0731 card carries a direct head-to-head against the preview — the checkpoint gpu1 is
running. All nine benchmarks it reports are agentic, and all nine improve:

| Benchmark              | Preview (ours) | 0731 | Delta      |
| ---------------------- | -------------- | ---- | ---------- |
| DeepSWE                | 7.3            | 54.4 | **+47.1**  |
| Cybergym               | 38.7           | 76.7 | **+38.0**  |
| DSBench-Hard           | 25.8           | 59.6 | **+33.8**  |
| DSBench-FullStack      | 37.0           | 68.7 | **+31.7**  |
| Terminal-Bench 2.1     | 61.8           | 82.7 | **+20.9**  |
| Toolathlon-Verified    | 49.7           | 70.3 | **+20.6**  |
| AutomationBench Public | 10.8           | 25.1 | **+14.3**  |
| NL2Repo                | 39.4           | 54.2 | **+14.8**  |
| Agents' Last Exam      | 15.8           | 25.2 | **+9.4**   |

DeepSeek describes 0731 as "the official release of DeepSeek-V4-Flash, superseding the
preview version, with substantially enhanced agentic capabilities". Parameters go 291B to
304B; the card notes 0731 shares its structure with DeepSeek-V4-Flash-DSpark and carries an
attached speculative-decoding module, which plausibly accounts for most of the +13B. It
also adds three reasoning-effort levels (`low`, `high`, `max`).

**Two honest caveats.** These are DeepSeek's own numbers — though a within-family
before/after is far more trustworthy than a cross-vendor table, since the harness is
presumably held constant. And the coverage is one-sided: the preview card reports 23
benchmarks spanning knowledge, reasoning and long context; the 0731 card reports only these
nine agentic ones. **No benchmark appears on both cards outside this comparison table**, so
there is no public evidence either way about MMLU-Pro, GPQA, LiveCodeBench or long-context
behaviour on 0731. The upgrade is well-evidenced for agent work specifically, which is what
we use the box for; treat everything else as unmeasured.

For the record, this also explains the 384K figure that confused an earlier draft of
`GLM-5.2-RESIDENT-OPTIONS.md`: 384K is 0731's **recommended maximum output length** at high
reasoning effort, not its context window. The context window is 1M, as the GGUF header says.

### Run the check

```bash
just models              # gpu1's GGUFs vs the canonical names in download_model.sh
just models --remote     # also list what is actually published on Hugging Face
```

Exit status is **1** when anything is stale or missing, so it works in a script or a cron
job. It checks three layers:

| Layer                  | Question it answers                                              |
| ---------------------- | ---------------------------------------------------------------- |
| local vs canonical     | do gpu1's files match the `*_FILE` names in `download_model.sh`?  |
| canonical vs published | has Hugging Face gained a checkpoint our tree does not reference? |
| canonical vs upstream  | did antirez rename anything since our last rebase?                |

The third is a `git` check the script prints as a reminder:

```bash
git fetch upstream && git log upstream/main --oneline -20 -- download_model.sh
```

**Run `just models` after every upstream rebase.** Filename drift is silent — the old GGUF
keeps loading and serving perfectly, it is just an older model.

Other hosts: `just models --host loq --models-dir /mnt/seagate1/gguf`. What the box is
expected to hold is `--want` (default: Flash q2, DSpark, GLM IQ2_XXS).

### Apply the upgrade

For the Flash main quant (81 GB; gpu1 already has it):

```bash
ssh gpu1 'cd ~/repos/ds4 && git pull --ff-only && DS4_GGUF_DIR=~/models ./download_model.sh ds4f-q2'
```

For the DSpark support GGUF (~6 GB; still missing on gpu1):

```bash
ssh gpu1 'cd ~/repos/ds4 && git pull --ff-only && DS4_GGUF_DIR=~/models ./download_model.sh ds4f-dspark'
```

`just models` prints exactly the `download_model.sh` lines needed for whichever files are
missing, so prefer that to memorising these targets. Then update the `-m` paths above and
in the justfile (already done as of 2026-08-07), and re-run `just models` to confirm.

Keep or delete the superseded GGUF deliberately — nothing removes it for you. It still
loads and serves perfectly; it just is the older preview. If you keep it as a rollback,
note that `--mtp` and `--dspark` will reject it explicitly (the support file is
checkpoint-specific).

### Inspecting a GGUF

`just gguf-arch FILE` prints architecture straight from the file's header — expert counts,
context length, layer and embedding dimensions — without loading the model:

```bash
just gguf-arch ~/models/GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf   # from the laptop
ssh gpu1 'python3 ~/repos/ds4/scripts/gguf-arch.py ~/models/*.gguf'     # on the box
```

Useful because model cards and hosted APIs disagree with the weights. Both our GGUFs
declare `context_length = 1048576`, for instance, while a published card advertises 384K —
which turns out to be a recommended maximum *output* length, not a context window.

## Notes

- The `just serve` daemon assumes `gpu1` is reachable over ssh with a key from
  `~/.ssh/config`. See CLAUDE.md for the ssh setup.
- Pid and log files live in `gpu1:~/` and survive reboots of the laptop, but not of
  gpu1. If gpu1 reboots, `just serve status` will report "not running"; the pid file will
  need to be cleared before `start` will accept it again (`just serve stop` does this).
- `start` honours the same `--port` semantics as `ds4-server`. Pick a different port
  (e.g. `just serve start deepseek 8010`) if 8000 is already taken; vLLM on gpu1 uses
  8050 by default.



- **Port 8000** is free as of 2026-08-06 (the python service that held it is gone). Use
  `--port 8010` if something else takes it.
- **`--host 0.0.0.0`** exposes the server to the home network. gpu1 sits on DMZ1
  (192.168.3.14); LAN reaches DMZ1, DMZ1 cannot initiate back. That is how
  `claude-switch local` connects.
- **`--kv-disk-dir /tmp/ds4-kv`** is fine — `/tmp` is on the NVMe, not tmpfs, so it does
  not consume RAM. It does clear on reboot; use a path under `~` to persist the KV cache.
- ds4 holds an **instance lock**: only one ds4 process at a time. Starting a second says
  `another ds4 process is already running` and exits.
- Serves OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`) and Responses APIs
  from the same port.

## vLLM

Separate stack, separate env (`~/micromamba-vllm-k3`). Runs alongside ds4 on a different
port; both compete for the same unified memory, so watch `--gpu-memory-utilization`.

```bash
vllm serve Qwen/Qwen3.6-27B --served-model-name Qwen3.6-27B-FP8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":4}' \
    --max-num-seqs 10 --max-model-len 40960 --port 8050 \
    --enable-prefix-caching --gpu-memory-utilization 0.8 \
    --reasoning-parser qwen3 --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder --tensor-parallel-size 1
```

```bash
vllm serve google/gemma-4-31B-it \
    --max-num-batched-tokens 4096 --gpu-memory-utilization 0.8 --max-model-len 32768
```

## See also

- `CLAUDE.md` — build, deploy, debug flags, known upstream bugs
- `GLM-5.2-RESIDENT-OPTIONS.md` — hardware options for making GLM fast
- `just ask glm|deepseek "prompt"` — one-off questions without running a server
