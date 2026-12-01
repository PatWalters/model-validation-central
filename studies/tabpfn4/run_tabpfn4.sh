#!/usr/bin/env bash
# Every fold of both data sets, Biogen first because it is the smaller one, so
# a complete data set exists early. Each fold is a resume point, so re-running
# this after an interruption costs only what is left.
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/anaconda3/envs/tabpfn4/bin/python}"

for ds in biogen expansion; do
  echo "=== $ds  $(date -Is)"
  ADME_DATASET=$ds "$PY" 01_run_tabpfn4.py "$@" || {
    echo "=== $ds stopped with status $?  $(date -Is)"
    exit 1
  }
done
echo "=== done  $(date -Is)"
