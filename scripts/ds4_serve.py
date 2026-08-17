#!/usr/bin/env python3
"""Start, stop, or status-check the ds4-server daemon on gpu1.

Self-contained: stdlib only. The justfile is a thin wrapper -- this script
holds the actual logic so the justfile stays short and argument parsing
lives in argparse.

Commands:
  start MODEL PORT   launch ds4-server on gpu1, detached from the shell.
                     MODEL is deepseek (default) or glm.
                     PORT is 8000 by default.
  stop               kill the running daemon by pid file on gpu1.
  status             print whether the daemon is alive and what port it owns.
  boot ACTION        control ds4-server.service, the systemd unit that starts
                     DeepSeek on boot (gizur-host-setup ansible/deploy-ds4-server.yml).
                     ACTION is start|stop|restart|status|enable|disable|logs.

Daemonisation strategy: ssh -f into gpu1, then `nohup setsid` with stdin from
/dev/null and stdout/stderr to ~/ds4-server.log. The ssh process returns as
soon as the server has actually started, so a broken launch is visible.
This is for ad hoc model switching only; it does not survive a reboot of
gpu1 itself, which is what `boot`/ds4-server.service is for. The two share
ds4-server's own instance lock, so stop one before starting the other:
`just serve boot stop` before `just serve start glm`, `just serve stop` then
`just serve boot start` to hand back to the boot default.

Pid file: ~/ds4-server.pid on gpu1.
Log file: ~/ds4-server.log on gpu1.
"""
import argparse
import os
import shlex
import subprocess
import sys

GPU1 = "gpu1"
PID_PATH = "~/ds4-server.pid"
LOG_PATH = "~/ds4-server.log"
KV_DIR = "/tmp/ds4-kv"
CTX = "100000"
KV_MB = "8192"

MODELS = {
    "deepseek": {
        "gguf": "~/models/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf",
        "dspark": "~/models/DeepSeek-V4-Flash-DSpark-support-0731.gguf",
        "cache_gb": "48",
        "extra_no_dspark": "",
        "extra_with_dspark": "--mtp ~/models/DeepSeek-V4-Flash-DSpark-support-0731.gguf --dspark",
        "label": "DeepSeek V4 Flash 0731",
    },
    "glm": {
        "gguf": "~/models/GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf",
        "cache_gb": "24",
        "extra": "--ssd-streaming --ssd-streaming-cache-experts 30GB",
        "label": "GLM 5.2 IQ2_XXS",
    },
}


def ssh(cmd, check=True):
    args = ["ssh", "-o", "BatchMode=yes", GPU1, cmd]
    r = subprocess.run(args, capture_output=True, text=True, check=False)
    if check and r.returncode != 0:
        sys.stderr.write(r.stderr or "")
        sys.exit(r.returncode)
    return r


def start(model, port):
    cfg = MODELS.get(model)
    if cfg is None:
        sys.exit(f"unknown model {model!r}; choose: {', '.join(MODELS.keys())}")

    extra = cfg.get("extra", "")
    if "dspark" in cfg:
        r = ssh(f"test -f {cfg['dspark']}", check=False)
        if r.returncode == 0:
            extra = cfg["extra_with_dspark"]
            print("DSpark support GGUF found -- speculative decoding enabled")
        else:
            print("DSpark support GGUF missing -- running without speculative decoding")
            print(f"  fetch with: ssh {GPU1} 'cd ~/repos/ds4 && "
                  f"DS4_GGUF_DIR=~/models ./download_model.sh ds4f-dspark'")

    cmd = (
        f"set -e; cd ~/repos/ds4; "
        f"if [ -f {PID_PATH} ] && kill -0 $(cat {PID_PATH}) 2>/dev/null; then "
        f"  echo 'ds4-server already running (pid '$(cat {PID_PATH})')'; exit 1; "
        f"fi; "
        f"rm -f {PID_PATH}; "
        f"nohup setsid env DS4_CUDA_WEIGHT_CACHE_LIMIT_GB={cfg['cache_gb']} "
        f"./ds4-server -m {cfg['gguf']} {extra} "
        f"--ctx {CTX} --kv-disk-dir {KV_DIR} --kv-disk-space-mb {KV_MB} "
        f"--host 0.0.0.0 --port {port} "
        f"</dev/null >{LOG_PATH} 2>&1 & "
        f"echo $! > {PID_PATH}; "
        f"disown; "
        f"sleep 2; "
        f"if kill -0 $(cat {PID_PATH}) 2>/dev/null; then "
        f"  echo started pid=$(cat {PID_PATH}); "
        f"else "
        f"  echo FAILED -- last 20 log lines:; tail -n 20 {LOG_PATH}; exit 1; "
        f"fi"
    )
    r = ssh(cmd, check=False)
    print(r.stdout.strip())
    if r.returncode != 0:
        sys.exit(r.returncode)
    print(f"\nlog:   ssh {GPU1} tail -f {LOG_PATH}")
    print(f"stop:  just serve-stop")


def stop():
    cmd = (
        f"if [ -f {PID_PATH} ]; then "
        f"  pid=$(cat {PID_PATH}); "
        f"  if kill -0 $pid 2>/dev/null; then "
        f"    kill $pid; sleep 1; "
        f"    kill -0 $pid 2>/dev/null && kill -9 $pid || true; "
        f"  fi; "
        f"  rm -f {PID_PATH}; echo stopped; "
        f"else echo 'not running'; fi"
    )
    r = ssh(cmd)
    print(r.stdout.strip())


def status():
    cmd = (
        f"if [ -f {PID_PATH} ] && kill -0 $(cat {PID_PATH}) 2>/dev/null; then "
        f"  echo \"running, pid=$(cat {PID_PATH})\"; "
        f"  ss -ltnp 2>/dev/null | grep ds4-server || "
        f"  lsof -iTCP -sTCP:LISTEN -P -n 2>/dev/null | grep ds4-server || "
        f"  echo '(could not list listening ports -- no ss/lsof?)'; "
        f"else echo 'not running'; fi"
    )
    r = ssh(cmd)
    print(r.stdout.strip())


def boot(action):
    if action == "logs":
        cmd = "journalctl -u ds4-server -n 50 --no-pager"
    elif action == "status":
        cmd = "sudo -n systemctl status ds4-server --no-pager"
    else:
        cmd = f"sudo -n systemctl {action} ds4-server"
    r = ssh(cmd, check=False)
    print(r.stdout.strip())
    if r.stderr.strip():
        print(r.stderr.strip(), file=sys.stderr)
    if r.returncode != 0:
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="launch ds4-server on gpu1")
    s.add_argument("model", nargs="?", default="deepseek",
                   choices=list(MODELS), help="model to serve (default: deepseek)")
    s.add_argument("port", nargs="?", default="8000",
                   help="TCP port (default: 8000)")
    sub.add_parser("stop", help="kill the running daemon")
    sub.add_parser("status", help="show daemon state and listening port")
    b = sub.add_parser("boot", help="control ds4-server.service (starts DeepSeek on boot)")
    b.add_argument("action", choices=["start", "stop", "restart", "status", "enable", "disable", "logs"])
    args = ap.parse_args()

    if args.cmd == "start":
        start(args.model, args.port)
    elif args.cmd == "stop":
        stop()
    elif args.cmd == "status":
        status()
    elif args.cmd == "boot":
        boot(args.action)


if __name__ == "__main__":
    main()
