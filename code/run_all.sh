#!/bin/bash
# usage: bash code/run_all.sh <worker_id>   (two workers: 0 and 1, run in parallel)
cd "$(dirname "$0")"
for suite in main protocol ablate; do
  python3 -W ignore run_experiments.py "$1" 2 "$suite"
done
