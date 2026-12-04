#!/usr/bin/env python3
"""Task 1: CPU-bound modular arithmetic; compare threads and processes."""
import argparse
import concurrent.futures as cf
import hashlib
import math
import os
import random
import time
import common

def kernel(job):
    start, count, seed = job
    rng = random.Random(seed)
    acc = 0
    # Deterministic CPU work: modular exponentiation plus a small prime-gap sieve.
    for i in range(start, start + count):
        a = 1000003 + (rng.randrange(1, 100000) + i)
        e = 400 + (i % 97)
        acc ^= pow(a, e, 1000000007)
        x = 10000 + (i % 2000)
        # Trial division is deliberately CPU-heavy and deterministic.
        if x % 2:
            d, prime = 3, True
            limit = math.isqrt(x)
            while d <= limit:
                if x % d == 0:
                    prime = False
                    break
                d += 2
            if prime:
                acc = (acc + x) & 0xFFFFFFFFFFFFFFFF
    return start, count, acc

def execute(mode, p, n):
    # Fixed total work N for all p; chunks are independent and merged in index order.
    chunk_size = 64  # fixed independently of p, so every mode has identical work units
    jobs, offset, j = [], 0, 0
    seed0 = common.worker_seed(0, "task1")
    while offset < n:
        size = min(chunk_size, n - offset)
        jobs.append((offset, size, seed0 + j))
        offset += size
        j += 1
    t0 = time.perf_counter()
    Executor = cf.ThreadPoolExecutor if mode == "threads" else cf.ProcessPoolExecutor
    with Executor(max_workers=p) as ex:
        results = list(ex.map(kernel, jobs))
    results.sort()
    digest = hashlib.sha256("|".join(f"{a}:{b}:{c}" for a,b,c in results).encode()).hexdigest()
    return time.perf_counter() - t0, digest

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    common.add_common_args(ap, default_target=780.0, default_trials=3)
    args = ap.parse_args()
    root, log = common.prepare(args, "task1")
    n = args.size
    if not n:
        # Calibrate one worker to the target. Quick mode deliberately uses a tiny fixed N.
        n = common.calibrate_seconds(lambda x: execute("processes", 1, x),
                                     args.target_seconds, 1000, args.quick)
    print(f"[task1] N={n}; modes=threads,processes; workers={args.workers}", flush=True)
    modes = ("threads", "processes")
    records = []
    for mode in modes:
        for p in args.workers:
            for trial in range(1, args.trials + 1):
                start = common.telemetry_start()
                elapsed, digest = execute(mode, p, n)
                telem = common.telemetry_end(start)
                records.append(common.write_trial(log, "task1", mode, p, trial,
                    elapsed, n, digest, {"N": n, "telemetry": telem}))
    if args.commit:
        common.git_commit(root, "Task 1: GIL versus process benchmark telemetry")

if __name__ == "__main__":
    main()
