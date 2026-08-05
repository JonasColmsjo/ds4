#!/usr/bin/env python3
"""Run a static-analysis agent session on ds4-agent and guarantee a report file.

Drives ds4-agent (antirez/ds4) on the GPU host over its headless stdin protocol
instead of one-shot `-p`, so the session stays alive and can be steered. Four
mechanisms keep a run from exploring forever without producing a deliverable:

  1. report-first  -- the prompt tells the model to create the report skeleton
                      before investigating and update it as findings land, so a
                      killed run still leaves a partial report on disk
  2. live session  -- `--non-interactive` without `-p`; the agent announces
                      `+DWARFSTAR_WAITING` when idle and we can submit another
                      turn into the same loaded model (no 3-minute reload)
  3. budget        -- an explicit tool-call budget in the prompt, enforced from
                      outside by counting tool markers on stdout
  4. watchdog      -- if the report is still missing after a deadline, inject a
                      "stop and write it now" turn; input sent while the agent
                      is busy is queued by ds4-agent and applied at next idle

Runs from a laptop by default: copies itself to the GPU host and re-executes
there with --_local (nothing but stdlib is required on either side).

Examples:
  ds4_analyze.py --sample ./malware.sys --model deepseek
  ds4_analyze.py --sample ./malware.sys --model glm --budget 30 --watchdog-min 60
  ds4_analyze.py --list-models
"""

import argparse
import hashlib
import os
import re
import shlex
import subprocess
import sys
import threading
import time

REMOTE_SELF = "/tmp/ds4_analyze.py"
DS4_DIR = "/home/me/repos/ds4"
EVAL_ROOT = "/home/me/ds4-eval"

# Model id -> filename glob under $DS4_DIR/gguf.
# "deepseek" is the q2-imatrix quant upstream recommends for 96-128 GB machines: it is
# the largest DeepSeek that loads fully resident on a 121 GB DGX Spark. The mixed q2/q4
# quant is ~10 GiB bigger, only loads with --ssd-streaming, and then decodes ~15x slower
# because every token reads experts off NVMe.
MODELS = {
    "deepseek": "DeepSeek-V4-Flash-IQ2XXS-*.gguf",
    "deepseek-mixed": "DeepSeek-V4-Flash-Layers37-42Q4KExperts-*.gguf",
    "glm": "GLM-5.2-UD-IQ2_XXS_*.gguf",
    "glm-q2": "GLM-5.2-UD-Q2_K_*.gguf",
}

# Above this size a model cannot be fully resident on the GPU host and must stream.
SSD_STREAM_THRESHOLD_BYTES = 100 * (1000 ** 3)

# Paths masked with empty tmpfs so a blind evaluation cannot read prior
# analysis of the same sample. $DS4_DIR stays visible: ds4-agent loads the
# GGUF in-process and would fail if its own repo were hidden.
SANDBOX_MASKS = [
    "/home/me/repos/gizur-csec-malware",
    "/home/me/repos/gizur-llm-distill",
    "/home/me/tmp",
    "/home/me/work",
    "/home/me/.ds4",
    "/home/me/.claude/projects",
    "/home/me/.claude/file-history",
]

TOOL_MARKER = "\U0001f6e0"  # ds4-agent prefixes each shell tool call with this

PROMPT = """\
You are performing static analysis of the file {sample} in your current working \
directory ({workdir}).

FIRST ACTION, before any investigation: create {report} containing a Markdown \
skeleton with these section headers, each with "TODO" underneath:
{sections}

Then investigate, and after every few steps REWRITE {report} so each section \
holds what you have confirmed so far. The report on disk must always reflect \
your current best understanding -- never leave findings only in your reasoning. \
A partial report is valuable; no report is worthless.

Budget: about {budget} shell commands total. Spend at most {investigate} of them \
investigating, then finalise the report. Do not exceed the budget.

Rules:
- Static analysis ONLY. Never execute the sample.
- Analyse only this file. Do not search the filesystem for related files, notes \
or prior analysis of it.
- Tools: r2/radare2, objdump, strings, file, xxd, and pefile via \
~/micromamba-base/bin/python.
- Cite concrete evidence (offsets, addresses, strings) for each claim.

When the report covers every section, say DONE and stop.
"""

DEFAULT_SECTIONS = [
    "Executive summary (what the file is and does)",
    "PE metadata (format, sections, entry point, version resources, signing)",
    "Imports and implied capabilities",
    "Identity and installation artifacts (service/device/symlink/objects/ports)",
    "Configuration mechanism and options",
    "Embedded data or payloads in sections",
    "Command/rule interface",
    "IOCTL interface and IRP handling",
    "Sensors and actuators",
    "Detection anchors / IOCs",
    "Assessment: classification and risk",
]

NUDGE_WRITE = (
    "STOP investigating now. Immediately rewrite {report} so every section "
    "contains everything you have established so far. Mark anything unverified "
    "as UNCONFIRMED. Do not run any more shell commands before the file is written."
)

NUDGE_FINISH = (
    "The report still has TODO sections. Fill them in from what you already know, "
    "then say DONE. Do not start new investigation."
)


def log(msg):
    print(f"[ds4-analyze] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# remote dispatch
# --------------------------------------------------------------------------

def run_remote(args):
    """Copy this script plus the sample to the GPU host and re-exec there."""
    host = args.host
    sample = os.path.abspath(args.sample)
    if not os.path.isfile(sample):
        sys.exit(f"sample not found: {sample}")

    digest = sha256(sample)
    log(f"sample {os.path.basename(sample)} sha256={digest}")

    remote_sample = f"/tmp/{os.path.basename(sample)}"
    log(f"copying script and sample to {host}")
    subprocess.run(["scp", "-q", os.path.abspath(__file__), f"{host}:{REMOTE_SELF}"],
                   check=True)
    subprocess.run(["scp", "-q", sample, f"{host}:{remote_sample}"], check=True)

    cmd = [
        "python3", REMOTE_SELF, "--_local",
        "--sample", remote_sample,
        "--model", args.model,
        "--name", args.name or f"{args.model}-{time.strftime('%Y%m%d-%H%M%S')}",
        "--budget", str(args.budget),
        "--watchdog-min", str(args.watchdog_min),
        "--timeout-min", str(args.timeout_min),
        "--expect-sha256", digest,
    ]
    if args.no_sandbox:
        cmd.append("--no-sandbox")
    if args.ctx:
        cmd += ["--ctx", str(args.ctx)]
    if args.ssd_streaming != "auto":
        cmd += ["--ssd-streaming", args.ssd_streaming]
    cmd += ["--stall-min", str(args.stall_min)]
    if args.trace:
        cmd.append("--trace")
    cmd += ["--max-turn-tokens", str(args.max_turn_tokens)]
    if args.temp is not None:
        cmd += ["--temp", str(args.temp)]
    if args.sys_prompt:
        remote_prompt = "/tmp/ds4_sys_prompt.md"
        subprocess.run(["scp", "-q", os.path.abspath(args.sys_prompt),
                        f"{host}:{remote_prompt}"], check=True)
        cmd += ["--sys-prompt", remote_prompt]

    log(f"starting remote run on {host} (this takes hours; safe to detach)")
    return subprocess.run(["ssh", host, " ".join(shlex.quote(c) for c in cmd)]).returncode


# --------------------------------------------------------------------------
# local (on-GPU-host) run
# --------------------------------------------------------------------------

def resolve_model(name):
    import glob
    pattern = MODELS.get(name)
    if not pattern:
        sys.exit(f"unknown model '{name}'; known: {', '.join(sorted(MODELS))}")
    hits = sorted(glob.glob(os.path.join(DS4_DIR, "gguf", pattern)))
    if not hits:
        sys.exit(f"no GGUF matching {pattern} under {DS4_DIR}/gguf -- download it first")
    return hits[-1]


def ensure_userns():
    """bwrap needs unprivileged user namespaces; Ubuntu ships them AppArmor-blocked."""
    key = "kernel.apparmor_restrict_unprivileged_userns"
    try:
        cur = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
    except FileNotFoundError:
        return
    if cur.returncode == 0 and cur.stdout.strip() == "1":
        log(f"enabling user namespaces ({key}=0; reverts on reboot)")
        subprocess.run(["sudo", "sysctl", "-w", f"{key}=0"],
                       stdout=subprocess.DEVNULL, check=False)


def want_ssd_streaming(model_path, mode):
    if mode == "on":
        return True
    if mode == "off":
        return False
    return os.path.getsize(model_path) > SSD_STREAM_THRESHOLD_BYTES


def extract_system_prompt(path):
    """Playbook files carry rationale above '## SYSTEM PROMPT' and the prompt below it."""
    text = open(path, errors="replace").read()
    marker = re.search(r"^## SYSTEM PROMPT.*$", text, re.M)
    if not marker:
        sys.exit(f"marker '## SYSTEM PROMPT' not found in {path}")
    body = text[marker.end():].strip()
    if not body:
        sys.exit(f"no prompt text after the marker in {path}")
    return body


def build_command(workdir, model_path, ctx, sandbox, ssd, sysprompt, trace,
                  max_turn_tokens, temp):
    agent = [
        os.path.join(DS4_DIR, "ds4-agent"),
        "-m", model_path,
        "--non-interactive",          # no -p: keeps the stdin session open
    ]
    if ssd:
        agent.append("--ssd-streaming")
    if trace:
        agent += ["--trace", trace]
    # ds4-agent defaults to n_predict=50000 per turn. A model that loops inside an
    # unterminated tool block runs to that cap -- ~42 min at 20 tok/s, which looks
    # exactly like a hang. Cap it well above a full report but far below 50k.
    # (-n/--tokens and --temp are real flags but absent from ds4-agent --help.)
    agent += ["-n", str(max_turn_tokens)]
    if temp is not None:
        agent += ["--temp", str(temp)]
    if sysprompt:
        agent += ["-sys", sysprompt]
    if ctx:
        agent += ["-c", str(ctx)]
    if not sandbox:
        return agent
    ensure_userns()
    cmd = ["bwrap", "--dev-bind", "/", "/"]
    for path in SANDBOX_MASKS:
        if os.path.isdir(path):
            cmd += ["--tmpfs", path]
    cmd += ["--bind", workdir, workdir, "--chdir", workdir]
    return cmd + agent


class Session:
    """Owns the ds4-agent subprocess and the two reader threads."""

    def __init__(self, cmd, logpath):
        self.logfile = open(logpath, "w", buffering=1, errors="replace")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, errors="replace")
        self.tool_calls = 0
        self.idle = threading.Event()
        self.last_output = time.monotonic()
        self._lock = threading.Lock()
        for stream, is_err in ((self.proc.stdout, False), (self.proc.stderr, True)):
            threading.Thread(target=self._reader, args=(stream, is_err),
                             daemon=True).start()

    def _reader(self, stream, is_err):
        for line in stream:
            self.logfile.write(line)
            self.last_output = time.monotonic()
            if not is_err:
                with self._lock:
                    self.tool_calls += line.count(TOOL_MARKER)
                # any output means it is working again
                self.idle.clear()
            else:
                if "+DWARFSTAR_WAITING" in line:
                    self.idle.set()
                elif "+DWARFSTAR_QUEUED" in line:
                    log("nudge queued (agent busy; applies at next idle)")

    def send(self, text):
        self.idle.clear()
        try:
            self.proc.stdin.write(text.rstrip() + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            return False
        return True

    def wait_idle(self, timeout):
        """Block until the agent announces it is waiting for input."""
        return self.idle.wait(timeout)

    def finish(self, grace=120):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.logfile.close()


def report_state(path):
    """Return (exists, bytes, todo_count)."""
    if not os.path.isfile(path):
        return False, 0, 0
    text = open(path, errors="replace").read()
    return True, len(text), len(re.findall(r"\bTODO\b", text))


def run_local(args):
    sample_src = os.path.abspath(args.sample)
    if not os.path.isfile(sample_src):
        sys.exit(f"sample not found: {sample_src}")
    if args.expect_sha256:
        got = sha256(sample_src)
        if got != args.expect_sha256:
            sys.exit(f"sample hash mismatch: {got} != {args.expect_sha256}")

    name = args.name or f"{args.model}-{time.strftime('%Y%m%d-%H%M%S')}"
    workdir = os.path.join(EVAL_ROOT, name)
    os.makedirs(workdir, exist_ok=True)
    # the eval dir must hold the sample and nothing else
    for stale in os.listdir(workdir):
        os.remove(os.path.join(workdir, stale))
    sample = os.path.join(workdir, os.path.basename(sample_src))
    with open(sample_src, "rb") as src, open(sample, "wb") as dst:
        dst.write(src.read())

    report = os.path.join(workdir, "static_analysis_report.md")
    logpath = os.path.join(EVAL_ROOT, f"{name}.log")
    model_path = resolve_model(args.model)
    ssd = want_ssd_streaming(model_path, args.ssd_streaming)
    sysprompt = extract_system_prompt(args.sys_prompt) if args.sys_prompt else None

    log(f"model    {os.path.basename(model_path)}")
    log(f"residency {'SSD streaming (slow decode)' if ssd else 'full (fast decode)'}")
    if sysprompt:
        log(f"sysprompt {args.sys_prompt} ({len(sysprompt.split())} words)")
    log(f"workdir  {workdir}")
    log(f"report   {report}")
    log(f"log      {logpath}")

    trace = os.path.join(EVAL_ROOT, f"{name}.trace") if args.trace else None
    if trace:
        log(f"trace    {trace}")
    cmd = build_command(workdir, model_path, args.ctx, not args.no_sandbox,
                        ssd, sysprompt, trace, args.max_turn_tokens, args.temp)
    session = Session(cmd, logpath)

    started = time.time()
    deadline = started + args.timeout_min * 60
    watchdog_at = started + args.watchdog_min * 60
    load_budget = 45 * 60  # model load + first prefill can take a while

    log("waiting for agent to load the model and become ready")
    if not session.wait_idle(load_budget):
        session.finish()
        sys.exit("agent never became ready -- see the log")

    # A supplied playbook owns the report structure; don't impose a competing one.
    sections = ("  (use exactly the section list your system prompt specifies)"
                if sysprompt else "\n".join(f"  - {s}" for s in DEFAULT_SECTIONS))
    prompt = PROMPT.format(
        sample=os.path.basename(sample), workdir=workdir,
        report=os.path.basename(report), sections=sections,
        budget=args.budget, investigate=max(1, int(args.budget * 0.7)))
    log(f"submitting task (budget {args.budget} commands)")
    session.send(prompt)
    time.sleep(2)  # let it leave the idle state before we start polling

    nudged_write = False
    nudged_finish = False
    result = "unknown"

    while True:
        if session.proc.poll() is not None:
            result = "agent exited"
            break

        became_idle = session.wait_idle(30)
        exists, size, todos = report_state(report)
        now = time.time()

        if became_idle:
            # Agent finished a turn. Decide whether to accept or steer.
            if exists and todos == 0 and size > 500:
                result = "report complete"
                break
            if not exists:
                if nudged_write:
                    result = "agent idle but wrote no report despite nudge"
                    break
                log("idle with no report -- asking it to write one")
                session.send(NUDGE_WRITE.format(report=os.path.basename(report)))
                nudged_write = True
            else:
                if nudged_finish:
                    result = f"report written with {todos} TODO section(s) remaining"
                    break
                log(f"idle, report has {todos} TODO section(s) -- asking it to finish")
                session.send(NUDGE_FINISH.format(report=os.path.basename(report)))
                nudged_finish = True
            time.sleep(2)
            continue

        # Still working: enforce watchdog and budget from outside.
        if not nudged_write and (now > watchdog_at or session.tool_calls > args.budget):
            why = "watchdog expired" if now > watchdog_at else "budget exceeded"
            log(f"{why} ({session.tool_calls} tool calls, report="
                f"{'yes' if exists else 'no'}) -- queueing write-now turn")
            session.send(NUDGE_WRITE.format(report=os.path.basename(report)))
            nudged_write = True

        # A model that loops inside an unterminated tool block emits nothing and
        # never goes idle, so no nudge can ever reach it -- only a stall check
        # frees the host. Salvage whatever the report already holds.
        silent = time.monotonic() - session.last_output
        if silent > args.stall_min * 60:
            result = f"stalled: no output for {silent / 60:.0f} min (generation loop?)"
            break

        if now > deadline:
            result = "hard timeout"
            break

    session.finish()
    exists, size, todos = report_state(report)
    mins = (time.time() - started) / 60
    log(f"finished: {result}")
    log(f"elapsed {mins:.0f} min, {session.tool_calls} tool calls")
    if exists:
        log(f"report {report} ({size} bytes, {todos} TODO left)")
        return 0
    log("NO REPORT PRODUCED")
    return 1


def main():
    p = argparse.ArgumentParser(
        description="Run a ds4-agent static-analysis session that always leaves a report.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--sample", help="file to analyse (local path; copied to the GPU host)")
    p.add_argument("--model", default="deepseek",
                   help=f"model to run: {', '.join(sorted(MODELS))} (default: deepseek)")
    p.add_argument("--host", default="gpu1", help="GPU host (default: gpu1)")
    p.add_argument("--name", help="run name; also the eval directory name")
    p.add_argument("--budget", type=int, default=35,
                   help="approximate tool-call budget (default: 35)")
    p.add_argument("--watchdog-min", type=int, default=90,
                   help="minutes before forcing the report to be written (default: 90)")
    p.add_argument("--timeout-min", type=int, default=360,
                   help="hard cap on the whole run (default: 360)")
    p.add_argument("--stall-min", type=int, default=12,
                   help="abort if the agent emits nothing for this long, which means "
                        "it is looping inside an unterminated turn (default: 12)")
    p.add_argument("--ctx", type=int, help="context tokens (default: ds4-agent's own)")
    p.add_argument("--sys-prompt", metavar="FILE",
                   help="playbook file; text below a '## SYSTEM PROMPT' line is passed "
                        "to the agent with -sys (e.g. a distilled RE procedure)")
    p.add_argument("--ssd-streaming", choices=("auto", "on", "off"), default="auto",
                   help="expert residency; auto streams only models too big to fit "
                        "(default: auto)")
    p.add_argument("--max-turn-tokens", type=int, default=12000,
                   help="cap generation per turn; ds4-agent defaults to 50000, which "
                        "lets a looping turn run ~42 min (default: 12000)")
    p.add_argument("--temp", type=float,
                   help="sampling temperature; raising it can break a repetition loop")
    p.add_argument("--trace", action="store_true",
                   help="write ds4-agent's token/DSML trace next to the log (diagnoses stalls)")
    p.add_argument("--no-sandbox", action="store_true",
                   help="skip bubblewrap masking of prior-analysis paths")
    p.add_argument("--list-models", action="store_true", help="list known models and exit")
    p.add_argument("--_local", action="store_true",
                   help=argparse.SUPPRESS)  # internal: already on the GPU host
    p.add_argument("--expect-sha256", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.list_models:
        for k, v in sorted(MODELS.items()):
            print(f"{k:12s} {v}")
        return 0
    if not args.sample:
        p.error("--sample is required")
    return run_local(args) if args._local else run_remote(args)


if __name__ == "__main__":
    sys.exit(main())
