# SECTION 0: LOCAL OPENMP ENVIRONMENT & DETERMINISTIC SEED HARNESS
import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"   # Force native OpenMP runtime (libgomp / iomp)
# Lets set_num_threads(8) work even on machines with <8 logical cores (must precede numba import)
os.environ.setdefault("NUMBA_NUM_THREADS", str(max(8, os.cpu_count() or 1)))

import time, hashlib, json, math
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Kanalbekov Kuanysh"   # <-- Enter your full name
STUDENT_ID   = 230103101                # <-- Enter your numeric Student ID

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID!"
assert (os.cpu_count() or 1) >= 4, "Local multi-core CPU (>=4 logical cores) required; no Colab!"

# Trigger OpenMP layer initialization and verify backend
@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc

_ = _omp_probe()
assert nb.threading_layer() == "omp", f"Expected 'omp' layer, got {nb.threading_layer()}"

rng = np.random.default_rng(STUDENT_ID)

# Student-specific OpenMP parameters
N_T1        = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1     = 48 + (STUDENT_ID % 17)
ITERS_T2    = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE  = 8 + (STUDENT_ID % 5) * 8          # >= 8 int64 slots (>= 64 bytes cache-line isolation)
ROWS_T3     = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD    = 37 + (STUDENT_ID % 19)
GRID_H      = 384 + (STUDENT_ID % 4) * 32
GRID_W      = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR   = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1     = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1  = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

print(f"Backend: {nb.threading_layer()} | Logical Cores: {os.cpu_count()} | Student: {STUDENT_ID}")

THREAD_COUNTS = (1, 2, 4, 8)
TELEMETRY = {}


def bench(fn, *args, reps=3):
    """Best-of-`reps` wall clock (after one warm-up call). Returns (seconds, last_result)."""
    fn(*args)
    best, res = float("inf"), None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best, res


# =====================================================================================
# TASK 1: RACE-CONDITION FORENSICS & THREAD-PRIVATE HISTOGRAM REDUCTION
# =====================================================================================
# TASK 1 STARTER: UNSAFE CONCURRENT ACCUMULATION
@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1                 # Data race across OpenMP threads
        w_sums[b] += weights[i]      # Non-associative floating-point race
    return hist, w_sums


# Fixed number of work blocks: independent of the thread count, so the floating-point
# summation order (and therefore every bit of the result) never depends on how many
# threads run.  Integer counts / worker_hits use the thread-private rows (tid).
T1_BLOCKS = 64


@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins, nblk):
    n = indices.shape[0]
    max_threads = get_num_threads()
    h_priv = np.zeros((max_threads, num_bins), dtype=np.int64)    # thread-private rows
    w_blk = np.zeros((nblk, num_bins), dtype=np.float64)          # block-private rows
    hits = np.zeros((max_threads, 8), dtype=np.int64)             # padded per-thread counter
    for blk in prange(nblk):
        tid = get_thread_id()
        lo = (blk * n) // nblk
        hi = ((blk + 1) * n) // nblk
        for i in range(lo, hi):                 # sequential, fixed order inside a block
            b = indices[i]
            h_priv[tid, b] += 1                 # exclusive row -> no race
            w_blk[blk, b] += weights[i]         # exclusive row -> no race
        hits[tid, 0] += hi - lo                 # worker_hits[tid]
    # Deterministic reductions in fixed order
    hist = np.zeros(num_bins, dtype=np.int64)
    for t in range(max_threads):                # rows 0 .. max_threads-1
        for b in range(num_bins):
            hist[b] += h_priv[t, b]
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for k in range(nblk):                       # blocks 0 .. nblk-1
        for b in range(num_bins):
            w_sums[b] += w_blk[k, b]
    worker_hits = np.zeros(max_threads, dtype=np.int64)
    for t in range(max_threads):
        worker_hits[t] = hits[t, 0]
    return hist, w_sums, worker_hits


print("\n--- TASK 1 ---")
# Single-threaded reference (no race possible with 1 thread) + independent check
set_num_threads(1)
ref_hist, ref_wsums = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
assert np.array_equal(ref_hist, np.bincount(data_t1, minlength=BINS_T1)), "reference mismatch"

set_num_threads(8)
buggy_hist_omp(data_t1, weights_t1, BINS_T1)  # warm-up
lost_counts, max_hist_disc, max_w_disc = [], [], []
for run in range(10):
    h, w = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    lost_counts.append(int(N_T1 - np.sum(h)))
    max_hist_disc.append(int(np.max(np.abs(h - ref_hist))))
    max_w_disc.append(float(np.max(np.abs(w - ref_wsums))))
    print(f"run {run+1:2d}: lost={lost_counts[-1]:>8d}  max|hist-ref|={max_hist_disc[-1]:>8d}  "
          f"max|wsums-ref|={max_w_disc[-1]:.4f}")
print(f"Total lost counts over 10 runs: {sum(lost_counts)} | "
      f"max hist discrepancy: {max(max_hist_disc)} | max w_sums discrepancy: {max(max_w_disc):.4f}")
TELEMETRY["t1_lost_total"] = sum(lost_counts)

safe_results = {}
for nt in THREAD_COUNTS:
    set_num_threads(nt)
    t, (h, w, wh) = bench(safe_hist_omp, data_t1, weights_t1, BINS_T1, T1_BLOCKS)
    safe_results[nt] = (h, w, wh)
    assert int(wh.sum()) == N_T1, "worker_hits must account for every element"
    assert np.array_equal(h, ref_hist), f"safe hist wrong at {nt} threads"
    print(f"safe_hist_omp @ {nt} threads: {t*1e3:8.2f} ms | active workers: "
          f"{int(np.count_nonzero(wh))} | worker_hits={wh.tolist()}")
base_h, base_w, _ = safe_results[1]
for nt in THREAD_COUNTS[1:]:
    h, w, _wh = safe_results[nt]
    assert np.array_equal(h, base_h) and w.tobytes() == base_w.tobytes(), \
        f"safe_hist_omp not bit-identical at {nt} threads"
assert np.count_nonzero(safe_results[8][2]) > 1, "multi-thread participation not shown"
print("safe_hist_omp: bit-identical across 1, 2, 4, 8 threads  [OK]")

set_num_threads(8)
hist_t1, wsums_t1, _ = safe_hist_omp(data_t1, weights_t1, BINS_T1, T1_BLOCKS)

DIAGNOSIS_T1 = (
    "Floating-point addition is not associative: (a + b) + c can differ from a + (b + c) because "
    "every partial sum is rounded to 53 bits, so the final value depends on the order of the adds. "
    "Even if the integer increments were made atomic, the OpenMP runtime would still let threads "
    "reach a bin in a timing-dependent order, so w_sums[b] would change from run to run in its "
    "last bits. The fix removes shared writes: each worker accumulates into private storage in a "
    "fixed order, and the partial results are merged in a fixed order (row 0, 1, 2, ...), which "
    "fixes the rounding sequence. Making the partition independent of the thread count (fixed "
    "blocks) additionally makes the result bit-identical for 1, 2, 4 and 8 threads."
)

# =====================================================================================
# TASK 2: CACHE-LINE FALSE SHARING
# =====================================================================================
# TASK 2 BASELINE: CONTIGUOUS CACHE-LINE CONTENTION
@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)   # Writes directly to shared cache line on every iteration!
    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad):
    n_threads = get_num_threads()
    state = np.zeros((n_threads, pad), dtype=np.int64)   # pad*8 >= 64 bytes between workers
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid, 0] ^= (x >> 17)   # store stays INSIDE the loop, on a private cache line
    return state


print("\n--- TASK 2 ---")
assert PAD_STRIDE * 8 >= 64
t2_unpad, t2_pad = {}, {}
for nt in THREAD_COUNTS:
    set_num_threads(nt)
    tu, su = bench(unpadded_state_omp, ITERS_T2, STUDENT_ID)
    tp, sp = bench(padded_state_omp, ITERS_T2, STUDENT_ID, PAD_STRIDE)
    assert np.array_equal(su, sp[:, 0]), f"padded != unpadded at {nt} threads"
    t2_unpad[nt], t2_pad[nt] = tu, tp
    print(f"{nt} threads: unpadded {tu:7.3f}s | padded {tp:7.3f}s | speedup {tu/tp:5.2f}x")
speedup_t2 = t2_unpad[8] / t2_pad[8]
print(f"Padding speedup @ 8 threads: {speedup_t2:.2f}x")
TELEMETRY["t2_speedup_8"] = speedup_t2

set_num_threads(8)
state_t2 = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)[:, 0].copy()

DIAGNOSIS_T2 = (
    "In the unpadded kernel, state[tid] for all eight workers lives inside one or two 64-byte "
    "cache lines. Under the MESI protocol a core must hold a line in the Modified/Exclusive state "
    "before it can write; when thread A writes, every other core's copy is moved to Invalid, so "
    "thread B's next store misses, pulls the line across the interconnect, and invalidates A in "
    "turn. The threads never touch the same variable (false sharing), yet the line ping-pongs "
    "on every iteration and wall time stalls or degrades as threads are added. Padding each slot "
    f"to PAD_STRIDE={PAD_STRIDE} int64 values ({PAD_STRIDE*8} bytes) gives each worker a private "
    "line that stays in Modified state in its own L1, giving a measured "
    f"speedup of {speedup_t2:.2f}x at 8 threads with identical results."
)

# =====================================================================================
# TASK 3: IRREGULAR WORKLOAD SKEW
# =====================================================================================
work_units = np.array([40 + ((r * 7919 + STUDENT_ID) % SKEW_MOD) ** 2 for r in range(ROWS_T3)],
                      dtype=np.int64)


@njit
def row_score(r, units):
    """Heavy trig-polynomial kernel: sum of sin*cos + sqrt(|x|+1) over `units` steps."""
    acc = 0.0
    x0 = (r + 1) * 1.0e-3
    for k in range(units):
        x = x0 + k * 1.0e-4
        acc += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
    return acc


@njit(parallel=True)
def static_skew_omp(units_arr):
    n = units_arr.shape[0]
    out = np.zeros(n, dtype=np.float64)
    ops = np.zeros((get_num_threads(), 8), dtype=np.int64)    # padded counters
    for r in prange(n):                                       # default static contiguous blocks
        tid = get_thread_id()
        out[r] = row_score(r, units_arr[r])
        ops[tid, 0] += units_arr[r]
    return out, ops[:, 0].copy()


SKEW_CHUNK = 16


@njit(parallel=True)
def balanced_skew_omp(units_arr, chunk):
    # Numba exposes no CPU atomics, so the chunk "cursor" is a deterministic stride-interleaved
    # (cyclic) claim order: worker w owns chunks w, w+T, w+2T, ... of `chunk` rows each.
    n = units_arr.shape[0]
    nt = get_num_threads()
    nchunks = (n + chunk - 1) // chunk
    rounds = (nchunks + nt - 1) // nt
    out = np.zeros(n, dtype=np.float64)
    ops = np.zeros((nt, 8), dtype=np.int64)
    for w in prange(nt):
        for j in range(rounds):
            c = w + j * nt              # new value each round; w is never overwritten
            if c < nchunks:
                lo = c * chunk
                hi = min(lo + chunk, n)
                for r in range(lo, hi):
                    out[r] = row_score(r, units_arr[r])
                    ops[w, 0] += units_arr[r]
    return out, ops[:, 0].copy()


def imbalance(ops):
    active = ops[ops > 0]
    return float(active.max() / active.min())


print("\n--- TASK 3 ---")
t3 = {}
for nt in THREAD_COUNTS:
    set_num_threads(nt)
    ts, (o_s, ops_s) = bench(static_skew_omp, work_units)
    tb, (o_b, ops_b) = bench(balanced_skew_omp, work_units, SKEW_CHUNK)
    t3[nt] = (ts, tb, imbalance(ops_s), imbalance(ops_b))
    print(f"{nt} threads: static {ts:7.3f}s (LIR {t3[nt][2]:.3f}x) | "
          f"balanced {tb:7.3f}s (LIR {t3[nt][3]:.3f}x)")

set_num_threads(8)
out_static, ops_static = static_skew_omp(work_units)
out_t3, ops_bal = balanced_skew_omp(work_units, SKEW_CHUNK)
lir_static, lir_bal = imbalance(ops_static), imbalance(ops_bal)
max_diff_t3 = float(np.max(np.abs(out_static - out_t3)))
print(f"max|static-balanced| = {max_diff_t3:.3e} | LIR static {lir_static:.3f}x | LIR balanced {lir_bal:.3f}x")
assert np.max(np.abs(out_static - out_t3)) < 1e-11
assert lir_bal < 1.15, f"Load imbalance ratio too high: {lir_bal:.3f}"
TELEMETRY["t3_lir_balanced"] = lir_bal

DIAGNOSIS_T3 = (
    "Numba's default prange splits the row range into one contiguous block per thread with an "
    "implicit barrier at the end, so if the heavy rows cluster in one block that thread becomes a "
    "straggler while the others idle. balanced_skew_omp instead cuts the rows into chunks of 16 "
    "and deals them out in an interleaved (cyclic) order: worker w processes chunks w, w+T, w+2T "
    "and so on, so every worker samples heavy and light rows evenly. Numba has no CPU atomics, so "
    "a shared fetch-and-add cursor is replaced by this deterministic stride-interleaved claim "
    f"order. The result matches the static kernel (max diff {max_diff_t3:.1e}) and the measured "
    f"load imbalance ratio at 8 threads is {lir_bal:.3f}x, below the 1.15x limit."
)

# =====================================================================================
# TASK 4: PARALLEL RED-BLACK SOR
# =====================================================================================
def make_grid():
    U = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    U[0, :] = 100.0
    U[-1, :] = -50.0
    U[:, 0] = 25.0 * np.sin(np.linspace(0, np.pi, GRID_H))
    U[:, -1] = 75.0 * np.cos(np.linspace(0, np.pi / 2, GRID_H))
    return U


@njit(parallel=True)
def sor_red_black_step(U, omega, color, maxd):
    """One half-sweep. color=0 -> Red cells ((r+c)%2==0), color=1 -> Black cells.
    maxd is a padded (threads, 8) array: each worker only writes its own row (no races)."""
    H, W = U.shape
    for r in prange(1, H - 1):                       # implicit barrier at the end of prange
        tid = get_thread_id()
        c0 = 1 if ((r + 1) % 2) == color else 2      # first interior c with (r+c)%2 == color
        local = maxd[tid, 0]
        for c in range(c0, W - 1, 2):
            new = (1.0 - omega) * U[r, c] + 0.25 * omega * (
                U[r - 1, c] + U[r + 1, c] + U[r, c - 1] + U[r, c + 1])
            d = abs(new - U[r, c])
            if d > local:
                local = d
            U[r, c] = new
        maxd[tid, 0] = local


@njit
def solve_pde_omp(U0, omega, sweeps):
    U = U0.copy()
    maxd = np.zeros((get_num_threads(), 8), dtype=np.float64)
    history = np.zeros(sweeps, dtype=np.float64)
    for it in range(sweeps):
        maxd[:, 0] = 0.0
        sor_red_black_step(U, omega, 0, maxd)        # Red sweep
        sor_red_black_step(U, omega, 1, maxd)        # Black sweep (uses updated Red values)
        m = 0.0
        for t in range(maxd.shape[0]):
            if maxd[t, 0] > m:
                m = maxd[t, 0]
        history[it] = m                              # max_delta of this full iteration
    return U, history


print("\n--- TASK 4 ---")
SWEEPS = 600
U_init = make_grid()
set_num_threads(1)
grid_ref, hist_ref = solve_pde_omp(U_init, OMEGA_SOR, SWEEPS)
t4 = {}
for nt in THREAD_COUNTS:
    set_num_threads(nt)
    t, (g, hh) = bench(solve_pde_omp, U_init, OMEGA_SOR, SWEEPS)
    max_abs_diff = float(np.max(np.abs(g - grid_ref)))
    assert max_abs_diff < 1e-9, f"SOR disagrees with 1-thread run at {nt} threads: {max_abs_diff}"
    t4[nt] = t
    print(f"{nt} threads: {t:7.3f}s | speedup vs 1 thread {t4[1]/t:5.2f}x | "
          f"max_abs_diff {max_abs_diff:.2e} | final max_delta {hh[-1]:.3e}")

set_num_threads(8)
grid_t4, _ = solve_pde_omp(U_init, OMEGA_SOR, SWEEPS)
TELEMETRY["t4_speedup_8"] = t4[1] / t4[8]

# =====================================================================================
# FINAL SECTION: DETERMINISTIC VERIFICATION & TELEMETRY BUNDLE
# =====================================================================================
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())

for idx, diag in enumerate([DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3], start=1):
    assert isinstance(diag, str) and len(diag.strip()) >= 80, f"Complete DIAGNOSIS_T{idx}!"

checksum_blob = (
    f"{STUDENT_ID}|"
    f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
    f"{int(np.bitwise_xor.reduce(state_t2))}|"
    f"{float(np.sum(out_t3)):.6f}|"
    f"{float(np.sum(grid_t4)):.6f}"
)
lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()

bundle = {
    "instructor": "Instructor - Sufyan bin Uzayr",
    "student_name": STUDENT_NAME,
    "student_id": STUDENT_ID,
    "omp_layer": nb.threading_layer(),
    "cpu_cores": os.cpu_count(),
    "verification_digest": lab_digest,
}
print("=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
print(json.dumps(bundle, indent=2))