#!/usr/bin/env python3
"""Task 3: same stencil using shared memory and a process barrier."""
import argparse
import multiprocessing as mp
from multiprocessing import shared_memory
import time
import common
from stencil_core import initial_grid, sha

def shm_worker(name_a, name_b, n, steps, start, end, barrier):
    a = shared_memory.SharedMemory(name=name_a)
    b = shared_memory.SharedMemory(name=name_b)
    try:
        av, bv = a.buf, b.buf
        for step in range(steps):
            src, dst = (av, bv) if step % 2 == 0 else (bv, av)
            for i in range(start, end):
                dst[i] = src[(i - 1) % n] ^ src[(i + 1) % n]
            barrier.wait()
    finally:
        del av, bv
        a.close()
        b.close()

def run(n, steps, p):
    initial = initial_grid(n)
    a = shared_memory.SharedMemory(create=True, size=n)
    b = shared_memory.SharedMemory(create=True, size=n)
    a.buf[:] = initial
    b.buf[:] = bytes(n)
    barrier = mp.Barrier(p)
    procs = []
    try:
        base, rem = divmod(n, p)
        start = 0
        for _ in range(p):
            size = base + (1 if _ < rem else 0)
            proc = mp.Process(target=shm_worker,
                args=(a.name, b.name, n, steps, start, start + size, barrier))
            proc.start()
            procs.append(proc)
            start += size
        for proc in procs:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"worker {proc.pid} exited with {proc.exitcode}")
        final_buf = a.buf if steps % 2 == 0 else b.buf
        digest = sha(final_buf)
        del final_buf
        return digest
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join()
        a.close(); b.close()
        a.unlink(); b.unlink()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    common.add_common_args(ap, default_target=300.0, default_trials=3)
    ap.add_argument("--steps", type=int, default=500)
    args = ap.parse_args()
    root, log = common.prepare(args, "task3")
    n = args.size or (2048 if args.quick else 32768)
    steps = min(args.steps, 20) if args.quick else args.steps
    print(f"[task3] grid={n} steps={steps} workers={args.workers}", flush=True)
    for p in args.workers:
        for trial in range(1, args.trials + 1):
            st = common.telemetry_start()
            digest = run(n, steps, p)
            telem = common.telemetry_end(st)
            elapsed = telem["wall_ns"] / 1e9
            common.write_trial(log, "task3", "shared_memory", p, trial,
                elapsed, n * steps, digest,
                {"grid_size": n, "steps": steps, "telemetry": telem})
    if args.commit:
        common.git_commit(root, "Task 3: shared-memory stencil telemetry")

if __name__ == "__main__":
    main()
