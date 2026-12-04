#!/usr/bin/env python3
"""Validate logs, check Task 4 hashes, gate cumulative runtime >= 5700 s, print ASCII summary."""
import json, math, os, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.environ.get("GUSTAFSON_LOGDIR", os.path.join(HERE, "logs"))
FILES = {1: "task1.jsonl", 2: "task2.jsonl", 3: "task3.jsonl", 4: "task4.jsonl"}
EXPECT = {1: 3, 2: 2, 3: 2, 4: 1}   # minimum trials per (variant, p)
PS = [1, 2, 4, 8]
BASE = ["task", "p", "trial", "T_setup", "T_parallel", "T_reduce", "T_p", "alpha_p", "E_weak", "S_scaled"]
EXTRA = {1: ["N"], 2: ["peak_rss_max_bytes"], 3: ["n_candidates"], 4: ["variant", "hash"]}
MIN_RUNTIME = float(os.environ.get("MIN_RUNTIME", 5700))
fails = []


def fail(m): fails.append(m); print("FAIL:", m)
def ok(m): print("PASS:", m)


def load(task):
    path = os.path.join(LOGDIR, FILES[task])
    if not os.path.exists(path):
        fail(f"{FILES[task]} missing"); return []
    recs = []
    for i, line in enumerate(open(path), 1):
        if line.strip():
            try: recs.append(json.loads(line))
            except json.JSONDecodeError: fail(f"{FILES[task]} line {i}: invalid JSON")
    return recs


def good(v): return isinstance(v, (int, float)) and math.isfinite(v)


def table(title, rows):
    hdr = ["p", "W(p)/W1", "T_p (s)", "alpha_p", "E_weak", "S_scaled", "S_gustafson"]
    body = [[str(r[0]), f"{r[1]:.1f}", f"{r[2]:.2f}", f"{r[3]:.4f}", f"{r[4]:.4f}", f"{r[5]:.3f}", f"{r[6]:.3f}"]
            for r in rows]
    w = [max(len(h), *(len(b[i]) for b in body)) for i, h in enumerate(hdr)]
    sep = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    fmt = lambda c: "| " + " | ".join(x.rjust(w[i]) for i, x in enumerate(c)) + " |"
    print(f"\n{title}\n{sep}\n{fmt(hdr)}\n{sep}")
    for b in body: print(fmt(b))
    print(sep)


def mean(xs): return sum(xs) / len(xs)


def main():
    total, tables = 0.0, []
    for task in FILES:
        recs = load(task)
        if not recs: continue
        trials = [r for r in recs if r.get("phase") == "trial"]
        bad = 0
        for r in trials:
            for k in BASE + EXTRA[task]:
                if k not in r: bad += 1; fail(f"task{task}: missing '{k}'"); break
                if k not in ("variant", "hash") and not good(r[k]): bad += 1; fail(f"task{task}: non-finite '{k}'"); break
        if not bad: ok(f"task{task}: {len(trials)} trial records valid")
        total += sum(r["T_p"] for r in recs if good(r.get("T_p")))
        groups = defaultdict(list)
        for r in trials: groups[(r.get("variant"), r["p"])].append(r)
        for v in (["ipc", "shm"] if task == 4 else [None]):
            rows = []
            for p in PS:
                g = groups.get((v, p), [])
                if len(g) < EXPECT[task]: fail(f"task{task} {v or ''} p={p}: {len(g)} trials < {EXPECT[task]}")
                if g:
                    a = mean([r["alpha_p"] for r in g])
                    rows.append((p, p, mean([r["T_p"] for r in g]), a, mean([r["E_weak"] for r in g]),
                                 mean([r["S_scaled"] for r in g]), p - a * (p - 1)))
            tables.append((f"Task {task}" + (f" [{v}]" if v else ""), rows))
        if task == 4:
            for p in PS:
                hs = defaultdict(set)
                for r in trials:
                    if r["p"] == p: hs[r["variant"]].add(r["hash"])
                if set(hs) != {"ipc", "shm"} or len(set().union(*hs.values())) != 1:
                    fail(f"task4 p={p}: ipc/shm hashes differ or missing")
                else: ok(f"task4 p={p}: ipc == shm hash {next(iter(hs['ipc']))[:16]}...")
    (ok if total >= MIN_RUNTIME else fail)(
        f"cumulative recorded execution {total:.1f}s ({total/60:.1f} min), required >= {MIN_RUNTIME:.0f}s")
    try:
        ts = sorted(int(x) for x in subprocess.check_output(
            ["git", "log", "--format=%ct"], cwd=HERE, stderr=subprocess.DEVNULL).split())
        span = (ts[-1] - ts[0]) / 60 if ts else 0
        print(f"INFO: {len(ts)} commits so far, span {span:.1f} min (final submission needs >= 6 commits, >= 95 min)")
    except Exception:
        print("INFO: git history not available")
    for title, rows in tables: table(title, rows)
    print("\nALL CHECKS PASSED" if not fails else f"\n{len(fails)} CHECK(S) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
