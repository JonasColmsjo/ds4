#!/usr/bin/env python3
"""Check whether gpu1's GGUFs match the checkpoints download_model.sh expects.

Three layers of staleness, checked in order:

  1. local vs canonical  -- files on the host against the *_FILE variables in
                            download_model.sh (the tree we deploy from).
  2. canonical vs remote -- download_model.sh against the GGUFs actually
                            published in the Hugging Face repos (--remote).
  3. canonical vs upstream -- reminder to check whether antirez bumped the
                            filenames since our last rebase.

Layer 1 is the one that bit us: on 2026-08-04 upstream renamed the Flash quant
to a -0731 checkpoint 1.5 h after we downloaded the previous one, and nothing
reported the drift.

Self-contained: stdlib only, safe to scp anywhere.

Exit status: 0 when everything is current, 1 when anything is stale or missing.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

FILE_VAR_RE = re.compile(r'^([A-Z0-9_]+_FILE)="([^"]+\.gguf)"', re.M)
REPO_VAR_RE = re.compile(r'^([A-Z0-9_]*REPO)="([^"]+)"', re.M)
# Trailing checkpoint stamp, e.g. "...-imatrix-0731.gguf" -> stamp "0731".
STAMP_RE = re.compile(r"^(?P<stem>.+?)-(?P<stamp>\d{4})\.gguf$")
# Sharded sets, e.g. "GLM-5.2-UD-Q4_K_XL-00001-of-00011.gguf".
SHARD_RE = re.compile(r"^(?P<stem>.+)-\d{5}-of-\d{5}\.gguf$")

# What this box is supposed to hold. Everything else in download_model.sh is
# either sized for a different machine (PRO, Q4) or superseded (GLM Q2_K, which
# IQ2_XXS replaced -- see CLAUDE.md). Override with --want.
DEFAULT_WANTED = ("DS4F_Q2_FILE", "DS4F_DSPARK_FILE", "GLM_ANTIREZ_IQ2XXS_FILE")


def find_download_script(explicit):
    if explicit:
        return explicit
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "..", "download_model.sh"),
        os.path.join(os.getcwd(), "download_model.sh"),
        "/tmp/download_model.sh",
    ):
        cand = os.path.normpath(cand)
        if os.path.exists(cand):
            return cand
    sys.exit("error: download_model.sh not found; pass --download-script PATH")


def parse_canonical(path):
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    files = dict(FILE_VAR_RE.findall(text))
    repos = dict(REPO_VAR_RE.findall(text))
    if not files:
        sys.exit(f"error: no *_FILE entries parsed from {path}")
    return files, repos


def split_stamp(name):
    """Return (stem, stamp) where stamp is a checkpoint date or None."""
    m = STAMP_RE.match(name)
    if m:
        return m.group("stem"), m.group("stamp")
    return name[:-5] if name.endswith(".gguf") else name, None


def list_remote_models(host, models_dir, timeout):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout}",
           host, f"ls -1 {models_dir}/*.gguf 2>/dev/null || true"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout + 20, check=False).stdout
    except subprocess.TimeoutExpired:
        sys.exit(f"error: timed out connecting to {host}")
    return sorted(os.path.basename(line) for line in out.split() if line.strip())


def hf_list_ggufs(repo, timeout=20):
    url = f"https://huggingface.co/api/models/{repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "check-models"})
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return None, str(exc)
    names = [s.get("rfilename", "") for s in data.get("siblings", [])]
    return sorted(n for n in names if n.endswith(".gguf")), None


def main():
    ap = argparse.ArgumentParser(
        description="Check gpu1's GGUFs against the canonical checkpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  check-models.py                 # local vs canonical\n"
               "  check-models.py --remote        # also query Hugging Face\n"
               "  check-models.py --host loq --models-dir /mnt/seagate1/gguf\n")
    ap.add_argument("--host", default="gpu1",
                    help="ssh host holding the GGUFs (default: gpu1)")
    ap.add_argument("--models-dir", default="~/models",
                    help="directory on the host (default: ~/models)")
    ap.add_argument("--download-script", default=None,
                    help="path to download_model.sh (default: auto-detect)")
    ap.add_argument("--remote", action="store_true",
                    help="also list GGUFs published in the Hugging Face repos")
    ap.add_argument("--timeout", type=int, default=10,
                    help="ssh connect timeout in seconds (default: 10)")
    ap.add_argument("--want", default=",".join(DEFAULT_WANTED),
                    help="comma-separated *_FILE vars this box should hold "
                         f"(default: {','.join(DEFAULT_WANTED)})")
    args = ap.parse_args()

    wanted = [w.strip() for w in args.want.split(",") if w.strip()]

    script = find_download_script(args.download_script)
    canonical, repos = parse_canonical(script)
    print(f"canonical checkpoints from {script}")

    by_stem = {}
    for var, name in canonical.items():
        stem, stamp = split_stamp(name)
        by_stem.setdefault(stem, []).append((var, name, stamp))

    local = list_remote_models(args.host, args.models_dir, args.timeout)
    if not local:
        print(f"\nno GGUFs found at {args.host}:{args.models_dir}")
        return 1

    print(f"\nGGUFs on {args.host}:{args.models_dir}\n")
    stale = []
    for name in local:
        stem, stamp = split_stamp(name)
        matches = by_stem.get(stem, [])
        exact = any(n == name for _, n, _ in matches)
        if exact:
            print(f"  [CURRENT] {name}")
        elif matches:
            var, want, want_stamp = matches[0]
            # If we already hold the canonical checkpoint, the un-stamped file is just
            # leftover; do not pretend it needs fixing.
            have_canonical = any(n == want for n in local)
            have = stamp or "none"
            label = "[SUPERSEDED]" if have_canonical else "[STALE]   "
            print(f"  {label} {name}")
            if not have_canonical:
                print(f"            checkpoint {have} -> canonical is "
                      f"{want_stamp} ({var})")
                print(f"            want: {want}")
                stale.append((name, want, var))
            else:
                print(f"            canonical {want_stamp} is also present; "
                      "safe to delete the old file when ready")
        else:
            print(f"  [UNKNOWN] {name}")
            print("            not referenced by download_model.sh (removed upstream?)")

    missing = [(v, canonical[v]) for v in wanted
               if v in canonical and canonical[v] not in local]
    if missing:
        print("\nwanted on this box but not present:\n")
        for var, name in missing:
            print(f"  [MISSING] {name}  ({var})")

    if stale or missing:
        print("\nto fix, on the host:\n")
        print("  cd ~/repos/ds4 && git pull --ff-only")
        seen = set()
        for _, _, var in stale:
            if var in seen:
                continue
            seen.add(var)
            target = var.lower().replace("_file", "").replace("_", "-")
            print(f"  DS4_GGUF_DIR=~/models ./download_model.sh {target}")
        for var in [v for v, _ in missing]:
            if var in seen:
                continue
            seen.add(var)
            target = var.lower().replace("_file", "").replace("_", "-")
            print(f"  DS4_GGUF_DIR=~/models ./download_model.sh {target}")
        print("\n  then update the -m paths in SERVING.md and the justfile.")

    if args.remote:
        print("\npublished in the Hugging Face repos\n")
        for var, repo in sorted(repos.items(), key=lambda kv: kv[1]):
            names, err = hf_list_ggufs(repo)
            if err:
                print(f"  {repo}: query failed ({err})")
                continue
            known = set(canonical.values())
            # Collapse "-00001-of-00033.gguf" shard sets into one line each.
            groups = {}
            for n in names:
                base = os.path.basename(n)
                m = SHARD_RE.match(base)
                key = f"{m.group('stem')}.gguf" if m else base
                groups.setdefault(key, []).append(base)
            print(f"  {repo} ({var}) — {len(names)} GGUF files, "
                  f"{len(groups)} distinct models")
            for key in sorted(groups):
                shards = groups[key]
                mark = " " if any(s in known for s in shards) or key in known else "*"
                suffix = f"  [{len(shards)} shards]" if len(shards) > 1 else ""
                print(f"    {mark} {key}{suffix}")
            print("    (* = published but not referenced by download_model.sh)")

    print("\nalso worth checking, from the repo:\n")
    print("  git fetch upstream && \\")
    print("    git log upstream/main --oneline -20 -- download_model.sh")
    print("\n  Upstream renames these variables when it moves to a new checkpoint;")
    print("  that log is the earliest warning that our filenames went stale.")

    return 1 if (stale or missing) else 0


if __name__ == "__main__":
    sys.exit(main())
