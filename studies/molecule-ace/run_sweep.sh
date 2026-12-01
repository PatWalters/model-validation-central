#!/usr/bin/env bash
# Keep one arm's sweep running on this machine until it is finished.
#
# The fine-tuned arm takes about a week across three machines, and a sweep that
# dies at 3 a.m. -- a CUDA fault, an OOM on one unusually large molecule, a
# driver reset -- would otherwise cost the rest of the night. Every fold is a
# resume point (a fold with a prediction file is skipped), so restarting the
# sweep loses at most the fold in flight.
#
#   ./run_sweep.sh bio_ft [extra args for the step script...]
#   ./run_sweep.sh chemeleon
#
# Env:
#   SWEEP_CONDA_ENV   conda environment to activate (default: per arm, below)
#   SWEEP_MAX_RESTARTS  give up after this many consecutive failures (default 50)
#   plus whatever the step script itself reads -- ATOMJEPA_NUM_WORKERS,
#   ATOMJEPA_GRAD_CHECKPOINTING, PYTORCH_CUDA_ALLOC_CONF
#
# Run it detached:
#   nohup ./run_sweep.sh bio_ft >> logs/sweep_bio_ft.log 2>&1 &

set -u
cd "$(dirname "$0")" || exit 1

ARM="${1:-bio_ft}"
shift || true

case "$ARM" in
  bio_ft)    SCRIPT=07_run_finetune.py; DEFAULT_ENV=atomjepa ;;
  chemeleon) SCRIPT=04_run_chemprop.py; DEFAULT_ENV=chemprop ;;
  monroe)    SCRIPT=05_run_monroe.py;   DEFAULT_ENV=monroe ;;
  *) echo "unknown arm: $ARM" >&2; exit 1 ;;
esac

ENV_NAME="${SWEEP_CONDA_ENV:-$DEFAULT_ENV}"
MAX_RESTARTS="${SWEEP_MAX_RESTARTS:-50}"

for base in "$HOME/miniforge3" "$HOME/anaconda3" "$HOME/miniconda3"; do
  if [ -f "$base/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    . "$base/etc/profile.d/conda.sh"
    break
  fi
done
conda activate "$ENV_NAME" || { echo "cannot activate $ENV_NAME" >&2; exit 1; }

echo "=== $(date '+%F %T') $(hostname): sweeping $ARM in $ENV_NAME, args: $* ==="

fails=0
while [ "$fails" -lt "$MAX_RESTARTS" ]; do
  # A fold in flight leaves a marker; it is this machine's own, and a restart
  # would otherwise leave it behind for coordinate.py to read as live work.
  rm -f "diagnostics/$ARM"/running_* 2>/dev/null

  # The step script's own output goes to logs/<arm>.log, where it would go if it
  # were run by hand, so one file is always the live training log whether or not
  # the watchdog is in front of it. This script's restart messages stay here.
  python "$SCRIPT" "$@" >> "logs/$ARM.log" 2>&1
  status=$?

  done_n=$(ls "predictions/$ARM" 2>/dev/null | wc -l | tr -d ' ')
  if [ "$status" -eq 0 ]; then
    echo "=== $(date '+%F %T') $ARM exited cleanly with $done_n folds on this machine ==="
    # Exit 0 means the queue is empty from this machine's point of view: either
    # everything is done, or the rest is claimed by the others. Either way there
    # is nothing to restart into, so stop rather than spin.
    break
  fi

  fails=$((fails + 1))
  echo "=== $(date '+%F %T') $ARM exited $status ($done_n folds here); restart $fails of $MAX_RESTARTS in 60s ==="
  sleep 60
done

if [ "$fails" -ge "$MAX_RESTARTS" ]; then
  echo "=== $(date '+%F %T') giving up after $fails consecutive failures ===" >&2
  exit 1
fi
