#!/usr/bin/env python3
"""Task 2: memory bandwidth / cache contention under weak scaling (p*M1 footprint)."""
import math, resource, sys
from array import array
from common import *

MASK = (1 << 64) - 1
MULT, INC = 6364136223846793005, 1442695040888963407
PASSES = 40


def pick_stride(m, k):
    """Odd stride coprime with m, different per pass, in [0.2m, 0.8m]."""
    frac = 0.2 + 0.6 * ((k * 0.6180339887498949) % 1.0)
    s = max(1, int(m * frac)) | 1
    while math.gcd(s, m) != 1:
        s += 2
    return s if s < m else 1


def rss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def membw_kernel(worker_id, m, passes=PASSES):
    seed = worker_seed(worker_id)
    a = array("Q", [seed & MASK]) * m           # private buffer, M1 elements (8*M1 bytes)
    for k in range(passes):                     # multi-pass pseudo-random stride RMW
        stride = pick_stride(m, k + 7 * worker_id + 1)
        i = (seed + k) % m
        for _ in range(m):
            a[i] = (a[i] * MULT + INC + i) & MASK
            i += stride
            if i >= m:
                i -= m
    chk = 0
    for v in a[:: max(1, m // 1024)]:
        chk ^= v
    return chk, rss_bytes()


def reduce_mem(parts):
    return {"checksum": hash(tuple(p[0] for p in parts)) & MASK,
            "rss_max": max(p[1] for p in parts), "rss_sum": sum(p[1] for p in parts)}


def main():
    ap = common_parser(__doc__, trials=2, target=150, lo=135, hi=165)
    args = ap.parse_args()
    ps = parse_ps(args.ps)
    lp = logpath("task2.jsonl")
    open(lp, "w").close()
    m1 = get_n1(2, args, lp, lambda m: timed(membw_kernel, 0, m), 200000)
    print(f"M1={m1} elements = {8*m1/2**20:.0f} MiB per worker (must exceed per-core L2)")

    def trial(p, tr, g):
        timing, res = run_pool_trial(p, membw_kernel, [(w, m1) for w in range(p)], reduce_mem)
        return {"M1": m1, "M_total": p * m1, "footprint_bytes": p * 8 * m1,
                "peak_rss_max_bytes": res["rss_max"], "peak_rss_sum_bytes": res["rss_sum"],
                "checksum": res["checksum"], **timing}

    run_weak_scaling(2, lp, ps, args.trials, trial)


if __name__ == "__main__":
    main()
