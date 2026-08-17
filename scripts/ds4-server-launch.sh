#!/usr/bin/env bash
# Foreground launcher for ds4-server.service (systemd). Mirrors the
# "deepseek" config in scripts/ds4_serve.py's MODELS dict, but does not
# background/detach itself -- systemd is the process supervisor here, not
# the nohup+pidfile scheme ds4_serve.py uses for ad hoc `just serve` runs.
set -euo pipefail

cd "$(dirname "$0")/.."

GGUF=~/models/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf
DSPARK=~/models/DeepSeek-V4-Flash-DSpark-support-0731.gguf
PORT="${DS4_PORT:-8000}"

extra=()
if [ -f "$DSPARK" ]; then
    extra=(--mtp "$DSPARK" --dspark)
fi

exec env DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=48 ./ds4-server \
    -m "$GGUF" "${extra[@]}" \
    --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192 \
    --host 0.0.0.0 --port "$PORT"
