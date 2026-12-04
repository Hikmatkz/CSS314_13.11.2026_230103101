"""Shared helpers for the Gustafson weak-scaling lab (Linux/macOS, Python 3.9+)."""
import argparse, getpass, hashlib, json, os, statistics, time
from concurrent.futures import ProcessPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.environ.get("GUSTAFSON_LOGDIR", os.path.join(HERE, "logs"))
os.makedirs(LOGDIR, exist_ok=True)


def logpath(name):
    return os.path.join(LOGDIR, name)


def worker_seed(worker_id):
    """Deterministic per-worker seed from machine identity."""
    try:
        user = os.getlogin()
    except OSError:
        user = getpass.getuser()
    ident = f"{os.uname().nodename}:{user}:{worker_id}"
    return int(hashlib.sha256(ident.encode()).hexdigest(), 16) % (2**63)


def log(path, rec):
    rec = dict(rec)
    rec.setdefault("ts", time.time())
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def timed(fn, *a):
    t = time.perf_counter()
    fn(*a)
    return time.perf_counter() - t


# ---------------------------------------------------------------- CLI
def common_parser(desc, trials, target, lo, hi):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--ps", default="1,2,4,8", help="worker counts (must include 1)")
    ap.add_argument("--trials", type=int, default=trials)
    ap.add_argument("--target", type=float, default=target, help="calibration target T1 (s)")
    ap.add_argument("--lo", type=float, default=lo)
    ap.add_argument("--hi", type=float, default=hi)
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--n1", type=int, default=None, help="skip calibration, use this size")
    return ap


def parse_ps(s):
    ps = sorted({int(x) for x in s.split(",")})
    if ps[0] != 1:
        raise SystemExit("--ps must include 1 (needed for the T1 baseline)")
    cores = os.cpu_count() or 1
    if ps[-1] > cores:
        print(f"WARNING: p={ps[-1]} exceeds {cores} logical CPUs; results will be oversubscribed")
    return ps


# ---------------------------------------------------------------- calibration
def calibrate(measure, n0, target, lo, hi, exponent=1.0, probe=None, max_verify=4):
    """Find size n with measure(n) in [lo, hi]. measure(n) -> seconds (single worker)."""
    probe = probe or min(10.0, target / 4)
    hist = []

    def run(n):
        t = measure(n)
        hist.append({"n": n, "t": t, "ts": time.time()})
        print(f"  [calibrate] n={n} -> {t:.2f}s", flush=True)
        return t

    n = n0
    t = run(n)
    for _ in range(8):  # phase 1: grow until probe is long enough to be trusted
        if t >= probe * 0.5:
            break
        n = max(n + 1, int(n * (probe / max(t, 1e-3)) ** (1 / exponent)))
        t = run(n)
    for _ in range(max_verify):  # phase 2: aim at target and verify at full size
        n = max(1, int(n * (target / t) ** (1 / exponent)))
        t = run(n)
        if lo <= t <= hi:
            return n, t, hist
    print(f"WARNING: calibration ended at {t:.1f}s, outside [{lo}, {hi}]")
    return n, t, hist


def get_n1(task, args, lpath, measure, n0, exponent=1.0, count_runtime=True):
    """Cached calibration. Real calibration runs are re-logged so they count toward runtime."""
    if args.n1:
        return args.n1
    cpath = logpath(f"calibration_task{task}.json")
    c = None
    if os.path.exists(cpath) and not args.recalibrate:
        c = json.load(open(cpath))
        if c.get("target") != args.target:
            c = None
        else:
            print(f"Using cached calibration N1={c['n1']}")
    if c is None:
        print(f"Calibrating task {task} (target {args.target}s) ...")
        n, t, hist = calibrate(measure, n0, args.target, args.lo, args.hi, exponent)
        c = {"n1": n, "T1_cal": t, "target": args.target,
             "history": hist if count_runtime else []}
        json.dump(c, open(cpath, "w"), indent=1)
    for h in c["history"]:
        log(lpath, {"task": task, "phase": "calibration", "p": 1, "n": h["n"],
                    "T_p": h["t"], "ts": h["ts"]})
    return c["n1"]


# ---------------------------------------------------------------- pool trial
def _warm(_):
    time.sleep(0.05)  # forces every worker process to spawn
    return os.getpid()


def run_pool_trial(p, fn, args_list, reduce_fn):
    """One ProcessPoolExecutor trial.
    T_parallel = submit -> all futures done; T_reduce = result collection + parent reduction;
    T_setup = everything else (pool start/warm-up/teardown). T_p = total wall time."""
    t_start = time.perf_counter()
    ex = ProcessPoolExecutor(max_workers=p)
    list(ex.map(_warm, range(p)))
    t1 = time.perf_counter()
    futs = [ex.submit(fn, *a) for a in args_list]
    wait(futs)
    t_par = time.perf_counter() - t1
    t2 = time.perf_counter()
    parts = [f.result() for f in futs]
    result = reduce_fn(parts)
    t_red = time.perf_counter() - t2
    ex.shutdown(wait=True)
    t_total = time.perf_counter() - t_start
    timing = {"T_setup": t_total - t_par - t_red, "T_parallel": t_par,
              "T_reduce": t_red, "T_p": t_total}
    return timing, result


# ---------------------------------------------------------------- driver
def run_weak_scaling(task, lpath, ps, trials, trial_fn, groups=(None,)):
    """Runs trials for each p (and group), computes metrics vs the p=1 mean, logs JSONL."""
    t1 = {}
    allrecs = []
    for p in ps:
        for g in groups:
            recs = []
            for tr in range(trials):
                rec = trial_fn(p, tr, g)
                rec.update(task=task, phase="trial", p=p, trial=tr, W_ratio=p)
                if g:
                    rec["variant"] = g
                recs.append(rec)
                print(f"[task{task}] p={p} {g or ''} trial={tr} T_p={rec['T_p']:.2f}s", flush=True)
            if p == 1:
                t1[g] = statistics.mean(r["T_p"] for r in recs)
            for r in recs:
                r["alpha_p"] = (r["T_setup"] + r["T_reduce"]) / r["T_p"]
                r["E_weak"] = t1[g] / r["T_p"]
                r["S_scaled"] = p * r["E_weak"]
                log(lpath, r)
            allrecs += recs
    return allrecs
