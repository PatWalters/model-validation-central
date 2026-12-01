#!/usr/bin/env python
"""Keep three machines off each other's folds, from the workstation.

The fine-tuned arm is the long pole: 750 fold models, and the three machines
that run it differ in throughput by a factor of five (measured, per epoch after
the encoder unfreezes: mercury 9.5 s, apollo 19.5 s with gradient
checkpointing, spark 44 s). A static split by repeat or by target would leave
one machine idle for days while another finished, and the split would be wrong
again the moment a machine finishes a different arm and joins.

So the machines pull from one queue instead. Each runs the whole sweep and skips
what the others have claimed, reading `folds/claimed_<arm>.txt` before every
fold; this script is what keeps those files current. Every cycle it:

  1. asks each machine which folds it has finished (a prediction file) and which
     it is running (a `running_*` marker under diagnostics/);
  2. writes to each machine the union of *the others'* finished and running
     folds;
  3. copies finished predictions back to the workstation.

A fold can still be computed twice -- if two machines start the same one inside
one cycle -- but the second copy overwrites the first with an identical result,
and the marker files make that window about one fold long rather than the whole
sweep. Nothing is lost either way.

    python coordinate.py --arm bio_ft                  # one cycle
    python coordinate.py --arm bio_ft --loop 300       # every five minutes

`--loop` is what runs for the duration of the sweep. Stop it with ctrl-C or
TaskStop; the machines keep working from whatever claims they last read.
"""

import argparse
import shlex
import subprocess
import time
from pathlib import Path

import config as cfg

MACHINES = ["apollo", "mercury", "spark"]
REMOTE = "/home/pwalters/software/model-validation-central/studies/molecule-ace"

# How each machine is launched, and in what order it takes the arms. run_sweep.sh
# restarts the step script if it dies, but nothing restarts run_sweep.sh itself,
# and over a week-long sweep a machine does lose its watchdog. `--revive` closes
# that loop: any machine with no watchdog is started again on the first arm in
# its list that is not finished, and the restart is then confirmed in the remote
# process table rather than assumed from the ssh returning.
#
# The per-machine settings are execution, not recipe. apollo's 16 GB card cannot
# hold the encoder's activations once it unfreezes, so it checkpoints gradients;
# spark deadlocks if the loader forks workers after cuEquivariance starts its
# threads, so it runs with none. Neither changes what is trained.
LAUNCH = {
    "apollo": [
        {"arm": "chemeleon", "env": "chemprop", "args": [], "vars": {}},
        {"arm": "bio_ft", "env": "atomjepa_bio", "args": ["--order", "size-desc"],
         "vars": {"ATOMJEPA_GRAD_CHECKPOINTING": "1",
                  "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}},
    ],
    "mercury": [
        {"arm": "bio_ft", "env": "atomjepa", "args": ["--order", "size-desc"], "vars": {}},
    ],
    "spark": [
        # The slowest machine takes the cheapest folds: at 44 s an epoch it would
        # sit on the largest target for well over two hours a fold.
        {"arm": "bio_ft", "env": "atomjepa", "args": ["--order", "size-asc"],
         "vars": {"ATOMJEPA_NUM_WORKERS": "0"}},
    ],
}


def ssh(host: str, command: str, timeout: int = 120) -> str:
    try:
        out = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
            capture_output=True, text=True, timeout=timeout,
        )
        return out.stdout
    except subprocess.TimeoutExpired:
        print(f"  {host}: timed out")
        return ""


# A marker older than this is treated as stale rather than as work in progress.
# A fold takes 8 to 40 minutes; a marker much older than that belongs to a run
# that was killed, and leaving it in the claims would retire that fold from the
# whole sweep.
STALE_MARKER_MINUTES = 180


def remote_state(host: str, arm: str) -> tuple[set[str], set[str]]:
    """(finished, running) fold keys on one machine, as '<target> <repeat> <fold>'."""
    script = (
        f"cd {shlex.quote(REMOTE)} 2>/dev/null || exit 0; "
        f"ls predictions/{arm} 2>/dev/null | sed 's/\\.csv$//'; "
        "echo ---; "
        f"find diagnostics/{arm} -name 'running_*' -mmin -{STALE_MARKER_MINUTES} "
        "2>/dev/null | xargs -r -n1 basename | sed 's/^running_//'"
    )
    out = ssh(host, script)
    finished, running = set(), set()
    bucket = finished
    for line in out.splitlines():
        line = line.strip()
        if line == "---":
            bucket = running
            continue
        key = parse_name(line)
        if key:
            bucket.add(key)
    return finished, running


def parse_name(name: str) -> str | None:
    """'CHEMBL204_Ki_r0_f3' -> 'CHEMBL204_Ki 0 3'."""
    if "_r" not in name or "_f" not in name:
        return None
    target, _, rest = name.rpartition("_r")
    repeat, _, fold = rest.partition("_f")
    if target not in cfg.TARGET_INFO or not repeat.isdigit() or not fold.isdigit():
        return None
    return f"{target} {int(repeat)} {int(fold)}"


def write_claims(host: str, arm: str, claims: set[str]) -> None:
    """Replace the machine's claim file with the other machines' work."""
    body = "\n".join(sorted(claims))
    header = (f"# folds the other machines have finished or are running, written by "
              f"coordinate.py at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    script = (
        f"cd {shlex.quote(REMOTE)} && mkdir -p folds && "
        f"cat > folds/claimed_{arm}.txt"
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, script],
        input=header + body + ("\n" if body else ""), text=True,
        capture_output=True, timeout=120,
    )


def pull(host: str, arm: str) -> None:
    """Copy finished predictions and diagnostics to the workstation.

    Plain `rsync -a`, not `--ignore-existing`: a fold recomputed on another
    machine must overwrite the older copy, or the diagnostics end up describing
    a run whose predictions were replaced.
    """
    for sub in (f"predictions/{arm}", f"diagnostics/{arm}"):
        local = cfg.PROJECT_DIR / sub
        local.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-a", "--exclude", "running_*",
             f"{host}:{REMOTE}/{sub}/", f"{local}/"],
            capture_output=True, timeout=600,
        )


def watchdog_alive(host: str) -> bool:
    """Is run_sweep.sh running on this machine?

    Matched on the command's own argv rather than with `pgrep -f`, because the
    pattern would otherwise match the ssh invocation that carries it and every
    machine would look busy.
    """
    out = ssh(host, "ps -eo args | grep -c '^bash \\./run_sweep\\.sh'")
    return out.strip().isdigit() and int(out.strip()) > 0


def arm_finished(host: str, arm: str, total: int) -> bool:
    """Has this arm's queue been exhausted from this machine's point of view?

    True when the arm's predictions, counted across every machine, reach the
    full 750. A machine whose own share is done but whose arm is not finished
    should still be revived, because the claim file may since have freed folds.
    """
    done = set()
    for other in MACHINES:
        finished, _ = remote_state(other, arm)
        done |= finished
    return len(done) >= total


# A revived watchdog is confirmed, not assumed. The ssh that launches it returns
# as soon as the remote shell forks, which says nothing about whether the thing
# survived: a machine still finishing its boot will accept the connection, fail
# to activate the conda environment, and leave no process behind. That happened
# on apollo on 2026-11-13 -- the cycle logged REVIVED->chemeleon and the machine
# then sat idle, because `revive` reported the launch rather than the result. So
# the launch is now followed by a poll for the watchdog's own argv, and retried
# once if it is not there, which also closes the boot race without waiting out a
# whole cycle.
REVIVE_CONFIRM_TRIES = 6
REVIVE_CONFIRM_SLEEP = 10
REVIVE_ATTEMPTS = 2


def launch(host: str, spec: dict) -> None:
    env = " ".join(f"{k}={v}" for k, v in spec["vars"].items())
    args = " ".join(spec["args"])
    command = (
        f"cd {shlex.quote(REMOTE)} && "
        f"nohup setsid env SWEEP_CONDA_ENV={spec['env']} {env} "
        f"./run_sweep.sh {spec['arm']} {args} "
        f">> logs/sweep_{spec['arm']}.log 2>&1 < /dev/null & "
        "echo started"
    )
    ssh(host, command)


def confirm_watchdog(host: str) -> bool:
    """Poll until run_sweep.sh appears in the remote process table."""
    for attempt in range(REVIVE_CONFIRM_TRIES):
        if watchdog_alive(host):
            return True
        if attempt < REVIVE_CONFIRM_TRIES - 1:
            time.sleep(REVIVE_CONFIRM_SLEEP)
    return False


def revive(host: str, total: int) -> str | None:
    """Start the first arm in this machine's list that is not finished.

    Returns what is now confirmed running, or a string beginning with "FAILED"
    if no watchdog appeared, so the log says which of the two happened. A
    failure needs no handling beyond being logged: the next cycle finds no
    watchdog and tries again.
    """
    for spec in LAUNCH.get(host, []):
        if arm_finished(host, spec["arm"], total):
            continue
        args = " ".join(spec["args"])
        label = f"{spec['arm']}{' ' + args if args else ''}"
        for attempt in range(1, REVIVE_ATTEMPTS + 1):
            launch(host, spec)
            if confirm_watchdog(host):
                return label if attempt == 1 else f"{label} (attempt {attempt})"
        # run_sweep.sh also exits 0 and leaves no watchdog when the queue is
        # empty from this machine's point of view, which is not a failure; the
        # sweep log's last line is what tells the two apart.
        tail = ssh(host, f"cd {shlex.quote(REMOTE)} && "
                         f"tail -1 logs/sweep_{spec['arm']}.log 2>/dev/null").strip()
        return f"FAILED to start {label}" + (f" | last log line: {tail}" if tail else "")
    return None


def cycle(arm: str, pull_results: bool, do_revive: bool = False) -> None:
    state = {}
    for host in MACHINES:
        finished, running = remote_state(host, arm)
        state[host] = (finished, running)

    done_everywhere = set().union(*(f for f, _ in state.values()))
    total = len(cfg.TARGETS) * cfg.N_FOLD_MODELS
    parts = []
    for host in MACHINES:
        finished, running = state[host]
        others = set()
        for other in MACHINES:
            if other != host:
                others |= state[other][0] | state[other][1]
        write_claims(host, arm, others)
        note = ""
        if do_revive and not watchdog_alive(host):
            started = revive(host, total)
            if not started:
                note = " idle, nothing left"
            elif started.startswith("FAILED"):
                note = f" !! REVIVE {started}"
            else:
                note = f" REVIVED->{started}"
        parts.append(f"{host} {len(finished)} done"
                     + (f", {len(running)} running" if running else "") + note)
        if pull_results:
            pull(host, arm)

    local = len(list((cfg.PRED_DIR / arm).glob("*.csv"))) if (cfg.PRED_DIR / arm).is_dir() else 0
    print(f"[{time.strftime('%H:%M:%S')}] {arm}: {len(done_everywhere)}/{total} "
          f"({local} on the workstation) | " + " | ".join(parts), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default=cfg.FT_METHOD, choices=cfg.ALL_METHODS)
    parser.add_argument("--loop", type=int, default=0,
                        help="seconds between cycles; 0 runs one cycle and stops")
    parser.add_argument("--no-pull", action="store_true",
                        help="update the claim files but do not copy results back")
    parser.add_argument("--revive", action="store_true",
                        help="restart run_sweep.sh on any machine that has lost it, using "
                             "the per-machine LAUNCH table above")
    args = parser.parse_args()

    while True:
        try:
            cycle(args.arm, not args.no_pull, args.revive)
        except Exception as exc:          # a machine rebooting must not stop the loop
            print(f"[{time.strftime('%H:%M:%S')}] cycle failed: {exc!r}", flush=True)
        if not args.loop:
            return
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
