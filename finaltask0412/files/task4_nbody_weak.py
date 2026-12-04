#!/usr/bin/env python3
"""Task 4: iso-work N-body weak scaling, N(p)=round(sqrt(p)*N1), Pool.map IPC vs SharedMemory."""
import hashlib, math, random, sys, time
from array import array
from multiprocessing import Barrier, Pool, Process
from multiprocessing.shared_memory import SharedMemory
from common import *

STEPS, DT, EPS2 = 25, 0.01, 1e-2
BARRIER_TIMEOUT = 1800
_cache = {}


def init_state(n):
    """Deterministic initial state (SoA layout: x[0:n], y[n:2n], z[2n:3n])."""
    if n not in _cache:
        rng = random.Random(1234567 + n)
        pos = array("d", [rng.uniform(-1.0, 1.0) for _ in range(3 * n)])
        vel = array("d", [rng.uniform(-0.05, 0.05) for _ in range(3 * n)])
        mass = [rng.uniform(0.5, 1.5) for _ in range(n)]
        _cache[n] = (pos, vel, mass)
    pos, vel, mass = _cache[n]
    return array("d", pos), array("d", vel), mass


def accel_slice(pos, n, lo, hi, mass):
    """Accelerations for particles lo..hi, summing over j=0..n-1 in fixed order (partition-independent)."""
    xs, ys, zs = list(pos[0:n]), list(pos[n:2 * n]), list(pos[2 * n:3 * n])
    sqrt = math.sqrt
    out = array("d")
    for i in range(lo, hi):
        xi, yi, zi = xs[i], ys[i], zs[i]
        ax = ay = az = 0.0
        for xj, yj, zj, mj in zip(xs, ys, zs, mass):
            dx = xj - xi; dy = yj - yi; dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            inv = mj / (r2 * sqrt(r2))
            ax += dx * inv; ay += dy * inv; az += dz * inv
        out.extend((ax, ay, az))
    return out


def apply_update(pos, vel, acc, n, lo, hi):
    """Symplectic Euler on slice lo..hi. Identical arithmetic in both variants."""
    for k, i in enumerate(range(lo, hi)):
        b = 3 * k
        for c, off in ((0, 0), (1, n), (2, 2 * n)):
            v = vel[off + i] + acc[b + c] * DT
            vel[off + i] = v
            pos[off + i] += v * DT


def slices(n, p):
    q, r = divmod(n, p)
    out, lo = [], 0
    for w in range(p):
        hi = lo + q + (1 if w < r else 0)
        out.append((lo, hi))
        lo = hi
    return out


# ---------------------------------------------------------------- variant A: Pool.map IPC
def _prime(n):
    time.sleep(0.05)
    init_state(n)
    return 0


def _accel_job(pos, n, lo, hi):
    return accel_slice(pos, n, lo, hi, init_state(n)[2])


def run_ipc(p, n):
    t0 = time.perf_counter()
    pos, vel, _ = init_state(n)
    sl = slices(n, p)
    pool = Pool(p)
    try:
        pool.map(_prime, [n] * p, chunksize=1)
        t1 = time.perf_counter()
        for _ in range(STEPS):  # full coordinate array pickled to every worker, every step
            accs = pool.starmap(_accel_job, [(pos, n, lo, hi) for lo, hi in sl], chunksize=1)
            for (lo, hi), acc in zip(sl, accs):
                apply_update(pos, vel, acc, n, lo, hi)
        t_par = time.perf_counter() - t1
        t2 = time.perf_counter()
        digest = hashlib.sha256(pos.tobytes()).hexdigest()
        t_red = time.perf_counter() - t2
    finally:
        pool.close(); pool.join()
    total = time.perf_counter() - t0
    return {"T_setup": total - t_par - t_red, "T_parallel": t_par, "T_reduce": t_red,
            "T_p": total, "hash": digest}


# ---------------------------------------------------------------- variant B: SharedMemory + Barrier
def _shm_worker(name, n, lo, hi, bar, start):
    shm = SharedMemory(name=name)
    pos = shm.buf[:24 * n].cast("d")
    try:
        _, vel, mass = init_state(n)
        start.wait(BARRIER_TIMEOUT)
        for _ in range(STEPS):
            acc = accel_slice(pos, n, lo, hi, mass)  # read phase
            bar.wait(BARRIER_TIMEOUT)                # everyone finished reading positions
            apply_update(pos, vel, acc, n, lo, hi)   # write phase: own slice only
            bar.wait(BARRIER_TIMEOUT)                # everyone finished writing
    finally:
        pos.release()
        shm.close()


def run_shm(p, n):
    t0 = time.perf_counter()
    pos0, _, _ = init_state(n)
    shm = SharedMemory(create=True, size=24 * n)
    view = shm.buf[:24 * n].cast("d")
    procs = []
    try:
        view[:] = pos0
        bar, start = Barrier(p), Barrier(p + 1)
        for lo, hi in slices(n, p):
            pr = Process(target=_shm_worker, args=(shm.name, n, lo, hi, bar, start))
            pr.start(); procs.append(pr)
        start.wait(BARRIER_TIMEOUT)  # all workers attached and primed
        t1 = time.perf_counter()
        for pr in procs:
            pr.join()
        t_par = time.perf_counter() - t1
        if any(pr.exitcode != 0 for pr in procs):
            raise RuntimeError("a SharedMemory worker failed")
        t2 = time.perf_counter()
        digest = hashlib.sha256(bytes(shm.buf[:24 * n])).hexdigest()
        t_red = time.perf_counter() - t2
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
        view.release()
        shm.close()
        shm.unlink()
    total = time.perf_counter() - t0
    return {"T_setup": total - t_par - t_red, "T_parallel": t_par, "T_reduce": t_red,
            "T_p": total, "hash": digest}


def measure_25_steps(n):
    """Single-process estimate of T1 for 25 steps (1 real step x 25)."""
    pos, vel, mass = init_state(n)
    t = time.perf_counter()
    acc = accel_slice(pos, n, 0, n, mass)
    apply_update(pos, vel, acc, n, 0, n)
    return (time.perf_counter() - t) * STEPS


def main():
    ap = common_parser(__doc__, trials=1, target=160, lo=150, hi=170)
    args = ap.parse_args()
    ps = parse_ps(args.ps)
    lp = logpath("task4.jsonl")
    open(lp, "w").close()
    # extrapolated calibration times are not real wall time, so they don't count toward runtime
    n1 = get_n1(4, args, lp, measure_25_steps, 300, exponent=2.0, count_runtime=False)

    def trial(p, tr, variant):
        n = int(round(math.sqrt(p) * n1))
        res = (run_ipc if variant == "ipc" else run_shm)(p, n)
        return {"N1": n1, "N": n, "steps": STEPS, **res}

    recs = run_weak_scaling(4, lp, ps, args.trials, trial, groups=("ipc", "shm"))
    bad = [p for p in ps if len({r["hash"] for r in recs if r["p"] == p}) != 1]
    if bad:
        raise SystemExit(f"HASH MISMATCH between ipc and shm at p={bad}")
    print("Hashes identical between ipc and shm for all p.")


if __name__ == "__main__":
    main()
