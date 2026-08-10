#!/usr/bin/env python3
"""One-off question to a model: `just ask "prompt"` queries whatever model
the gpu1 ds4-server has loaded right now; `just ask deepseek|glm "prompt"`
forces a specific checkpoint by launching ds4-agent with it on gpu1.

Diagnostics (call type, endpoint/command, model, full prompt, parameters,
usage) go to stderr, so stdout carries only the model's answer."""
import json
import shlex
import subprocess
import sys
import time
import urllib.request

ENDPOINT = "http://192.168.3.14:8000"

CHECKPOINTS = {
    "glm": ("~/models/GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf",
            "--ssd-streaming --ssd-streaming-cache-experts 30GB"),
    "deepseek": ("~/models/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-"
                 "OutQ8-chat-v2-imatrix-0731.gguf", ""),
}

USAGE = 'Usage: just ask [deepseek|glm] "prompt"'


def diag(msg):
    print(f"ask: {msg}", file=sys.stderr)


def ask_served(prompt):
    diag("call type : HTTP chat completion against the running ds4-server "
         "(non-streaming)")
    diag(f"endpoint  : {ENDPOINT}/v1/chat/completions")
    diag(f"prompt    : {prompt!r}")
    try:
        with urllib.request.urlopen(f"{ENDPOINT}/v1/models",
                                    timeout=10) as resp:
            model = json.load(resp)["data"][0]["id"]
    except Exception:
        sys.exit(f"no ds4-server answering at {ENDPOINT} -- start one with: "
                 "just serve start deepseek")
    request = {"model": model, "temperature": 0,
               "messages": [{"role": "user", "content": prompt}]}
    diag(f"model     : {model} (whatever the server has loaded)")
    diag(f"parameters: {json.dumps({k: v for k, v in request.items() if k not in ('model', 'messages')})}"
         " + server defaults for the rest")
    body = json.dumps(request).encode()
    req = urllib.request.Request(f"{ENDPOINT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.load(resp)
    elapsed = time.monotonic() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    usage = data.get("usage") or {}
    diag(f"response  : finish_reason={choice.get('finish_reason')}, "
         f"{elapsed:.1f}s, usage={json.dumps(usage)}")
    out = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    if not msg.get("content") and msg.get("reasoning_content"):
        diag("note      : content was empty; showing reasoning_content "
             "instead")
    print(out or "(empty response)")


def ask_checkpoint(name, prompt):
    path, flags = CHECKPOINTS[name]
    cmd = (f"cd ~/repos/ds4 && DS4_CUDA_WEIGHT_CACHE_LIMIT_GB=24 "
           f"./ds4-agent -m {path} {flags} -c 8192 --temp 0 "
           f"--non-interactive -p {shlex.quote(prompt)}")
    diag("call type : ds4-agent on gpu1 via ssh (agent loop, non-interactive, "
         "streams its own output)")
    diag(f"model     : {name} -> {path}")
    diag(f"prompt    : {prompt!r}")
    diag(f"ssh gpu1   : {cmd}")
    return subprocess.run(["ssh", "gpu1", cmd]).returncode


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(USAGE)
    if args[0] in CHECKPOINTS:
        prompt = " ".join(args[1:])
        if not prompt:
            sys.exit(USAGE)
        return ask_checkpoint(args[0], prompt)
    ask_served(" ".join(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
