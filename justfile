# List available targets
default:
    @just --list

# Build on gpu1 for DGX Spark (sm_121). Plain `make` builds the wrong arch.
build:
    ssh gpu1 'cd ~/repos/ds4 && make cuda-spark'

# Deploy: push gizur-patches, then pull + rebuild on gpu1 (never scp)
deploy:
    git push origin gizur-patches
    ssh gpu1 'cd ~/repos/ds4 && git pull --ff-only && make cuda-spark'

# Static-analysis agent run: just analyze --sample FILE [--model deepseek|glm] [--budget N] [--watchdog-min N] [--stall-min N] [--sys-prompt FILE] [--trace] [--list-models]
analyze *args:
    python3 scripts/ds4_analyze.py {{args}}

# Ask the model a one-off question: just ask "prompt" (whatever the gpu1 server
# has loaded) or just ask deepseek|glm "prompt" (force a checkpoint via ds4-agent)
ask *args:
    python3 scripts/ds4_ask.py {{args}}

# Check gpu1's GGUFs against download_model.sh: just models [--remote] [--host H] [--models-dir D] [--want VARS]
models *args:
    python3 scripts/check-models.py {{args}}

# Model safety check: just check-model [--all|--inventory|--format|--checksum|--egress|--scope|--garak|--status] [--model deepseek|glm] [--no-hash] [--garak-full] [--report]
check-model *args:
    python3 scripts/check_model.py {{args}}

# Dump architecture metadata from a GGUF header: just gguf-arch FILE [FILE...]
gguf-arch *args:
    python3 scripts/gguf-arch.py {{args}}

# Run the ds4-server on gpu1 as a detached daemon: just serve [start|stop|status] [deepseek|glm] [PORT]
# DeepSeek auto-enables DSpark speculative decoding if the support GGUF is present on gpu1.
serve *args:
    python3 scripts/ds4_serve.py {{args}}

# Full usage reference
docs:
    #!/usr/bin/env bash
    cat <<'EOF'
    gizur-ds4 — patched fork of antirez/ds4 (DwarfStar), run on gpu1 (DGX Spark GB10).

    BRANCHES
      gizur-patches   integration branch; everything we run, plus CLAUDE.md and this
                      justfile. Deployed to gpu1. Rebase on upstream, never merge.
      <topic>         PR branches, cut fresh from upstream/main, code only.

    REMOTES
      origin      CodeCommit gizur-csec-ds4   (ours; gpu1 deploys from here)
      github      JonasColmsjo/ds4            (PR branches only)
      upstream    antirez/ds4                 (fetch only, rebase base)

    DEPLOY
      just deploy          push gizur-patches, pull + make cuda-spark on gpu1
      just build           rebuild on gpu1 without pushing
      Never scp sources onto gpu1 — that is how its tree silently diverged once.

    MODELS  (gpu1:~/models, kept outside the checkout so git clean cannot eat 447 GB)
      deepseek   DeepSeek-V4-Flash-IQ2XXS-...gguf    87 GB, resident,  ~20 tok/s
      glm        GLM-5.2-UD-IQ2_XXS_...blk78Q2K     211 GB, streaming, ~0.49 tok/s
      ds4flash.gguf in the repo root is a symlink whose name lies — pass -m explicitly.
      The deepseek GGUF is the superseded pre-0731 checkpoint; see CLAUDE.md for the
      upgrade (Terminal-Bench 2.1 61.8 -> 82.7, plus DSpark speculative decoding).

      just models              are gpu1's GGUFs the ones download_model.sh expects?
      just models --remote     also list what is published on Hugging Face
      just gguf-arch F.gguf    architecture from a GGUF header (experts, ctx, dims)
      Exit 1 from `just models` means something is stale or missing. Run it after
      every upstream rebase — checkpoint renames are how the drift happened before.

      just serve start deepseek
                               if gpu1 has the DSpark support GGUF, this
                               automatically adds --mtp/--dspark and keeps
                               the DeepSeek server on the DSpark-aware
                               memory settings from scripts/ds4_serve.py

    CHECK  (model safety: run after every download or upstream rebase, and
            before trusting a new checkpoint with agent/tool access)
      just check-model                 static layers + scope-adherence checks
      just check-model --scope         scope/mandate checks against ds4-server:
                                       exact-output obedience, honest abstention
                                       on ambiguity, and no fabricated actions,
                                       file reads, shell output, or live data
      just check-model --egress        server must be running; probes for external
                                       connections during inference + exposure
      just check-model --garak         old garak behavioural scan (jailbreak,
                                       prompt injection, leakage) via the OpenAI
                                       endpoint; each probe group expands to every
                                       probe class it contains, so this commonly
                                       runs for HOURS at deepseek speeds -- refuses
                                       glm (too slow)
      just check-model --status        results of the in-flight/last --garak run:
                                       pass/fail per probe+detector as evals land,
                                       the prompts that jailbroke the model, live
                                       ETA, and whether the run finished or crashed
                                       (garak's OpenAI client dies on non-UTF-8
                                       server output -- see garak.log)
      just check-model --all --report  everything + Markdown summary in reports/
      Layers: inventory reuses check-models.py; format validates GGUF headers and
      flags any non-GGUF file in gpu1:~/models (pickle/script guard); checksum
      compares sha256 against the Hugging Face LFS digests, cached on gpu1 in
      ~/models/.sha256-cache.json so 81-211 GB files hash once (--no-hash for
      size-only). Exit 1 if any executed layer failed; WARN/SKIP do not fail.
      garak lives in its own env; install once with:
        micromamba create -y -p ~/micromamba-garak python=3.12 && ~/micromamba-garak/bin/pip install garak

    ALWAYS set DS4_CUDA_WEIGHT_CACHE_LIMIT_GB. The CUDA weight cache defaults to
    unbounded and on unified memory grows into system RAM until the host wedges and
    needs a power cycle. GLM additionally needs --ssd-streaming; without it the memory
    guard now refuses and says so.

    RUN
      just ask "What is the capital of France?"   whatever the server has loaded
      just ask glm "..."        force a checkpoint (launches ds4-agent on gpu1)
      just ask deepseek "..."

    ANALYSE  (agent session that always leaves a report; see --help for all flags)
      just analyze --sample FILE --model deepseek
      just analyze --sample FILE --model deepseek --sys-prompt ../gizur-llm-distill/prompts/re-driver-analysis.md
      just analyze --list-models
      Mechanisms: report-first prompting, live stdin session, tool-call budget,
      watchdog, stall detection. Exit 1 if no report was produced.

    DEBUG FLAGS (all off by default)
      DS4_GLM_INDEXED_PREFILL_TRACE[_ALL]   per-layer/per-stage GLM prefill trace
      DS4_GLM_HIDDEN_DUMP + _LAYER=all      per-layer hidden states (bisect numerics)
      DS4_CUDA_VERIFY_WEIGHT_PTR            report weights not on device memory
      DS4_GLM_VERIFY_EXPERT_PTR             report GLM expert pointer kind/contents
      DS4_AGENT_VERIFY_SYNTAX               report GLM vs DSML tool syntax choice
    EOF
