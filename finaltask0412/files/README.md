# gustafson-scaling-lab

Pure-Python (3.9+, no third-party packages), Linux/macOS.

```bash
tmux new -s lab          # keep it alive if SSH drops
./run_all.sh             # calibrates, runs all 4 tasks, commits after each, writes RESULTS.txt
git remote add origin <url> && git push -u origin HEAD
```

Smoke test (~1 min, writes to a temp dir): 
`GUSTAFSON_LOGDIR=/tmp/gl python3 task1_mc.py --ps 1,2 --trials 1 --target 3 --lo 2 --hi 5`

Per-task flags: `--ps`, `--trials`, `--target/--lo/--hi`, `--recalibrate`, `--n1`.
Calibration is cached in `logs/calibration_taskN.json`; real calibration runs are logged and count toward the 5700 s gate.
Set `git config user.name/user.email` first if git complains.
