#!/usr/bin/env python3
"""Task 3: parallel collision-tuple extraction + centralized serial merge (expanding alpha_p)."""
import hashlib
from array import array
from common import *

ROUNDS = 250  # hash-chain length per candidate (makes extraction expensive vs. the parent's merge)


def collision_kernel(worker_id, k):
    """Return k filtered tuples (key32, worker, nonce). 32-bit keys => real cross-worker collisions."""
    sha = hashlib.sha256
    seed = worker_seed(worker_id).to_bytes(8, "big")
    out, nonce = [], 0
    while len(out) < k:
        h = sha(seed + nonce.to_bytes(8, "big")).digest()
        for _ in range(ROUNDS):
            h = sha(h).digest()
        if h[4] & 3 == 0:  # local filter: keep ~25%
            out.append((int.from_bytes(h[:4], "big"), worker_id, nonce))
        nonce += 1
    return out


def serial_reduce(parts):
    """Single-process: flatten, dedup/group by key, cross-correlate workers, deterministic sort."""
    flat = [t for part in parts for t in part]
    groups = {}
    for t in flat:
        groups.setdefault(t[0], []).append(t)
    collisions = [v for v in groups.values() if len(v) > 1]
    cross = sum(1 for v in collisions if len({t[1] for t in v}) > 1)
    merged = sorted(flat)  # Timsort (merge sort), total order on (key, worker, nonce)
    digest = hashlib.sha256(array("Q", [t[0] for t in merged]).tobytes()).hexdigest()
    return {"n_candidates": len(flat), "n_unique_keys": len(groups),
            "n_collision_groups": len(collisions), "n_cross_worker": cross, "digest": digest}


def main():
    ap = common_parser(__doc__, trials=2, target=150, lo=135, hi=165)
    args = ap.parse_args()
    ps = parse_ps(args.ps)
    lp = logpath("task3.jsonl")
    open(lp, "w").close()
    k1 = get_n1(3, args, lp, lambda k: timed(collision_kernel, 0, k), 500)

    def trial(p, tr, g):
        timing, res = run_pool_trial(p, collision_kernel, [(w, k1) for w in range(p)], serial_reduce)
        return {"K1": k1, **res, **timing}

    run_weak_scaling(3, lp, ps, args.trials, trial)


if __name__ == "__main__":
    main()
