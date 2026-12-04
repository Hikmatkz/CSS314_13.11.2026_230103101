#!/usr/bin/env python3
"""Task 1: calibration + embarrassingly parallel Monte Carlo path-integral weak scaling."""
import math, random
from common import *

STEPS, DT = 64, 0.05


def mc_kernel(worker_id, n_paths):
    """Anharmonic-oscillator path integral: Brownian paths weighted by exp(-int V dt)."""
    rng = random.Random(worker_seed(worker_id))
    gauss, exp, sd = rng.gauss, math.exp, math.sqrt(DT)
    s = s2 = 0.0
    for _ in range(n_paths):
        x = action = 0.0
        for _ in range(STEPS):
            x += sd * gauss(0.0, 1.0)
            x2 = x * x
            action += (0.5 * x2 + 0.1 * x2 * x2) * DT
        w = exp(-action)
        s += w
        s2 += w * w
    return s, s2, n_paths


def reduce_mc(parts):
    s = sum(p[0] for p in parts); s2 = sum(p[1] for p in parts); n = sum(p[2] for p in parts)
    mean = s / n
    return {"mean": mean, "stderr": math.sqrt(max(s2 / n - mean * mean, 0.0) / n)}


def main():
    ap = common_parser(__doc__, trials=3, target=195, lo=180, hi=210)
    args = ap.parse_args()
    ps = parse_ps(args.ps)
    lp = logpath("task1.jsonl")
    open(lp, "w").close()
    n1 = get_n1(1, args, lp, lambda n: timed(mc_kernel, 0, n), 20000)

    def trial(p, tr, g):
        timing, res = run_pool_trial(p, mc_kernel, [(w, n1) for w in range(p)], reduce_mc)
        return {"N1": n1, "N": p * n1, "estimate": res["mean"], "stderr": res["stderr"], **timing}

    run_weak_scaling(1, lp, ps, args.trials, trial)


if __name__ == "__main__":
    main()
