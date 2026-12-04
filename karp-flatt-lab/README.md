# Karp-Flatt Empirical Scalability Lab

Standard-library-only benchmark project intended for Linux/WSL2.

## Environment

Use Ubuntu under WSL2. The `resource` module is required by the assignment and is not available in native Windows Python.

```bash
sudo apt update
sudo apt install -y python3 git
python3 --version
```

Keep this repository in the Linux filesystem (for example `~/projects/karp-flatt-lab`) for more consistent multiprocessing performance.

## Setup

```bash
mkdir -p ~/projects/karp-flatt-lab
cd ~/projects/karp-flatt-lab
# Copy the project files here, then:
mkdir -p logs
git init
git config user.name "YOUR NAME"
git config user.email "YOUR EMAIL"
```

## Smoke tests

Quick mode is only for checking that scripts run. It is not valid evidence for the 7,000-second requirement.

```bash
python3 task1_gil.py --quick
python3 task2_ipc.py --quick
python3 task3_shm.py --quick
python3 task4_granularity.py --quick
```

## Full experiments

Run one task at a time. Each task appends its own raw JSONL log. `--commit` creates a Git commit after the task finishes.

```bash
python3 task1_gil.py --commit
python3 task2_ipc.py --commit
python3 task3_shm.py --commit
python3 task4_granularity.py --commit
```

Optional controls:

- `--target-seconds N`: calibration target (Task 1).
- `--trials N`: repetitions per worker count.
- `--workers 1 2 4 8`: worker counts.
- `--size N`: explicit workload size override.
- `--quick`: short smoke test only.
- `--commit`: commit after the task.

The default workload parameters for Tasks 2–4 are conservative starting values, not a guarantee of the instructor's exact target duration. Increase `--size` / `--items` only after a smoke test and monitor temperatures and available memory.

## Verification

```bash
python3 verify_lab.py | tee RESULTS.txt
```

The verifier checks JSONL parsing, deterministic output hashes, Task 2/3 stencil parity, and the recorded 7,000-second total. A failed runtime gate means more genuine benchmark execution is required; do not edit logs or Git timestamps to bypass it.

## Important interpretation notes

- Karp-Flatt `e(p)` is calculated only for p > 1; p=1 is shown as 0 by convention.
- Task 4 has no p=1 baseline in its prescribed sweep, so its Karp-Flatt values are omitted from the unified table.
- Process telemetry in the JSONL currently records the parent process resource counters; worker PIDs are not fully enumerated by every task implementation. Extend worker-level telemetry if your instructor requires a separate record for every worker process.
- Task 2/3 are designed to use identical periodic Rule-90 stencil semantics and should produce matching hashes for identical grid size and step count.
- Never fabricate runtime, PIDs, hashes, context-switch counts, or commit timestamps.
