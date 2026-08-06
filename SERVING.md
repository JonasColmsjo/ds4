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

### DeepSeek V4 Flash (87 GB, resident — the fast one)

```bash
cd ~/repos/ds4 && DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=48 ./ds4-server \
    -m ~/models/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
    --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192 \
    --host 0.0.0.0 --port 8000
```

No `--ssd-streaming`: it fits resident, which is why it runs at **~20 t/s** — roughly 40x
GLM. Prefer this unless something specifically needs GLM.

### Notes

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
