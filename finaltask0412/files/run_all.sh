#!/usr/bin/env bash
# Run inside tmux/screen. Commits after every task so timestamps span the full run.
set -euo pipefail
cd "$(dirname "$0")"
[ -d .git ] || git init -q
mkdir -p logs
printf '__pycache__/\n*.pyc\n' > .gitignore
if ! git rev-parse HEAD >/dev/null 2>&1; then
  git add common.py task*.py verify_gustafson.py run_all.sh README.md .gitignore
  git commit -q -m "Initial scaffold, helpers and task scripts"
fi
python3 task1_mc.py          && git add -A && git commit -q -m "Task 1: calibration and Monte Carlo weak scaling"
python3 task2_membw.py       && git add -A && git commit -q -m "Task 2: memory bandwidth and cache contention"
python3 task3_serial_dom.py  && git add -A && git commit -q -m "Task 3: serial aggregation and expanding alpha_p"
python3 task4_nbody_weak.py  && git add -A && git commit -q -m "Task 4: iso-work N-body, IPC vs SharedMemory"
python3 verify_gustafson.py | tee RESULTS.txt
git add -A && git commit -q -m "Add verifier output RESULTS.txt"
git log --format='%h %ci %s'
