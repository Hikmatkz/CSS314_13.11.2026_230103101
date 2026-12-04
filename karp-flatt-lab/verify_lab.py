#!/usr/bin/env python3
"""Verify JSONL benchmark records, output parity, elapsed time and print Karp-Flatt table."""
import json
from pathlib import Path
import sys
import common

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
FILES = ("task1.jsonl", "task2.jsonl", "task3.jsonl", "task4.jsonl")
MIN_SECONDS = 7000.0

def read_records():
    all_records = []
    for name in FILES:
        path = LOGS / name
        if not path.exists():
            raise SystemExit(f"Missing log: {path}")
        records = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON in {name}:{line_no}: {exc}")
        if not records:
            raise SystemExit(f"Empty log: {name}")
        all_records.extend(records)
    return all_records

def check_hashes(records):
    failures = []
    # Task 1 compares each executor mode against its p=1 baseline.
    for task in ("task1", "task2", "task3", "task4"):
        subset = [r for r in records if r["task"] == task]
        groups = {}
        for r in subset:
            key = r["mode"]
            groups.setdefault(key, {}).setdefault(r["trial"], []).append(r)
        for mode, trials in groups.items():
            for trial, rows in trials.items():
                baseline = [r for r in rows if r["p"] == 1]
                if not baseline:
                    # Task 4 intentionally has no p=1 run; skip baseline comparison.
                    if task == "task4":
                        continue
                    failures.append(f"{task}/{mode}/trial{trial}: missing p=1 baseline")
                    continue
                base_hash = baseline[0]["output_sha256"]
                for r in rows:
                    if r["output_sha256"] != base_hash:
                        failures.append(f"{task}/{mode}/trial{trial}/p{r['p']}: hash mismatch")
    # Task 2 and Task 3 are expected to implement identical stencil semantics.
    t2 = {(r["p"], r["trial"]): r["output_sha256"] for r in records if r["task"] == "task2"}
    t3 = {(r["p"], r["trial"]): r["output_sha256"] for r in records if r["task"] == "task3"}
    for key in sorted(set(t2) & set(t3)):
        if t2[key] != t3[key]:
            failures.append(f"Task2/Task3 stencil parity mismatch at p={key[0]} trial={key[1]}")
    return failures

def main():
    records = read_records()
    failures = check_hashes(records)
    total = sum(r["wall_seconds"] for r in records)
    print("=" * 104)
    print("KARP-FLATT EMPIRICAL SCALABILITY SUMMARY")
    print("=" * 104)
    print(f"{'task/mode':<24} {'p':>3} {'T1(s)':>11} {'Tp(s)':>11} {'S(p)':>9} {'E(p)':>9} {'e(p)':>10}")
    print("-" * 104)
    for task in ("task1", "task2", "task3", "task4"):
        subset = [r for r in records if r["task"] == task]
        # For task 1, modes are separate; for other tasks each mode is a regime.
        modes = sorted({r["mode"] for r in subset})
        for mode in modes:
            group = [r for r in subset if r["mode"] == mode]
            p1 = [r["wall_seconds"] for r in group if r["p"] == 1]
            if not p1:
                continue
            t1 = sum(p1) / len(p1)
            for p in sorted({r["p"] for r in group}):
                vals = [r["wall_seconds"] for r in group if r["p"] == p]
                tp = sum(vals) / len(vals)
                speedup = t1 / tp
                efficiency = speedup / p
                e = common.karp_flatt(t1, tp, p)
                print(f"{task+'/'+mode:<24} {p:>3} {t1:>11.3f} {tp:>11.3f} "
                      f"{speedup:>9.3f} {efficiency:>9.3f} {e:>10.4f}")
    print("-" * 104)
    print(f"Recorded benchmark wall time: {total:.1f} seconds ({total/60:.1f} minutes)")
    print(f"Required minimum: {MIN_SECONDS:.1f} seconds")
    if failures:
        print("HASH/PARITY CHECK: FAIL")
        for failure in failures:
            print(" - " + failure)
    else:
        print("HASH/PARITY CHECK: PASS")
    if total < MIN_SECONDS:
        print(f"RUNTIME CHECK: FAIL (short by {MIN_SECONDS-total:.1f} seconds)")
    else:
        print("RUNTIME CHECK: PASS")
    if failures or total < MIN_SECONDS:
        sys.exit(1)
    print("OVERALL: PASS")

if __name__ == "__main__":
    main()
