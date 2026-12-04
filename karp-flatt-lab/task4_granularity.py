#!/usr/bin/env python3
"""Task 4: heavy-tailed deterministic work; compare static and dynamic chunks."""
import argparse
import concurrent.futures as cf
import hashlib
import math
import time
import common

def item_work(item):
    idx, cost = item
    x = (idx * 2654435761) & 0xFFFFFFFF
    acc = 0
    for j in range(cost):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        acc = (acc + ((x ^ (x >> 13)) * (j + 1))) & 0xFFFFFFFFFFFFFFFF
    return idx, acc

def run(p, m, regime):
    # Deterministic heavy tail: most items are cheap, a few are much more expensive.
    items = []
    for i in range(m):
        cost = 80 + ((i * 7919) % 120)
        if i % 97 == 0:
            cost *= 35
        elif i % 23 == 0:
            cost *= 8
        items.append((i, cost))
    t0 = time.perf_counter()
    results = []
    if regime == "static":
        blocks = [items[i::p] for i in range(p)]
        with cf.ProcessPoolExecutor(max_workers=p) as ex:
            futures = [ex.submit(_run_block, block) for block in blocks]
            for f in futures:
                results.extend(f.result())
    else:
        chunksize = 1 if regime == "fine" else max(1, m // (8 * p))
        with cf.ProcessPoolExecutor(max_workers=p) as ex:
            # map dynamically feeds small chunks to workers.
            results = list(ex.map(item_work, items, chunksize=chunksize))
    results.sort()
    digest = hashlib.sha256("|".join(f"{i}:{v}" for i,v in results).encode()).hexdigest()
    return time.perf_counter() - t0, digest

def _run_block(block):
    return [item_work(item) for item in block]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    common.add_common_args(ap, default_target=240.0, default_trials=2)
    ap.add_argument("--items", type=int, default=0)
    args = ap.parse_args()
    root, log = common.prepare(args, "task4")
    m = args.items or args.size or (100 if args.quick else 50000)
    regimes = ("static", "medium", "fine")
    workers = [p for p in args.workers if p in (4, 8)]
    if args.quick and not workers:
        workers = [2]
    print(f"[task4] items={m} workers={workers} regimes={regimes}", flush=True)
    for regime in regimes:
        for p in workers:
            for trial in range(1, args.trials + 1):
                st = common.telemetry_start()
                elapsed, digest = run(p, m, regime)
                telem = common.telemetry_end(st)
                common.write_trial(log, "task4", regime, p, trial, elapsed,
                    m, digest, {"items": m, "telemetry": telem})
    if args.commit:
        common.git_commit(root, "Task 4: scheduling granularity telemetry")

if __name__ == "__main__":
    main()
