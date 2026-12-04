#!/usr/bin/env python3
"""Task 2: iterative stencil using serialized Pool.map slice exchange."""
import argparse
import multiprocessing as mp
import time
import common
from stencil_core import initial_grid, sha

def chunk_update(job):
    start, values, n = job
    out = bytearray(len(values) - 2)
    for j in range(1, len(values) - 1):
        out[j - 1] = values[j - 1] ^ values[j + 1]
    return start, out

def run(n, steps, p):
    grid = initial_grid(n)
    # Each step ships each partition plus one ghost cell on either side through Pool.map.
    with mp.Pool(processes=p) as pool:
        for _ in range(steps):
            jobs = []
            base, rem = divmod(n, p)
            start = 0
            for w in range(p):
                size = base + (1 if w < rem else 0)
                lo, hi = start, start + size
                left = grid[(lo - 1) % n]
                right = grid[hi % n]
                payload = bytearray([left]) + grid[lo:hi] + bytearray([right])
                jobs.append((lo, payload, n))
                start = hi
            pieces = pool.map(chunk_update, jobs)
            nxt = bytearray(n)
            for start, piece in pieces:
                nxt[start:start + len(piece)] = piece
            grid = nxt
    return sha(grid)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    common.add_common_args(ap, default_target=300.0, default_trials=3)
    ap.add_argument("--steps", type=int, default=500)
    args = ap.parse_args()
    root, log = common.prepare(args, "task2")
    n = args.size or (2048 if args.quick else 32768)
    steps = min(args.steps, 20) if args.quick else args.steps
    print(f"[task2] grid={n} steps={steps} workers={args.workers}", flush=True)
    for p in args.workers:
        for trial in range(1, args.trials + 1):
            st = common.telemetry_start()
            digest = run(n, steps, p)
            telem = common.telemetry_end(st)
            elapsed = telem["wall_ns"] / 1e9
            common.write_trial(log, "task2", "ipc", p, trial, elapsed,
                               n * steps, digest, {"grid_size": n, "steps": steps,
                                                   "telemetry": telem})
    if args.commit:
        common.git_commit(root, "Task 2: serialized stencil IPC telemetry")

if __name__ == "__main__":
    main()
