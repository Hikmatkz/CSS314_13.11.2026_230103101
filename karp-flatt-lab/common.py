#!/usr/bin/env python3
"""Shared standard-library utilities for the Karp-Flatt laboratory (Linux/WSL2)."""
import argparse
import hashlib
import json
import os
import platform
import random
import resource
import socket
import subprocess
import time
from pathlib import Path

P_VALUES = (1, 2, 4, 8)

def add_common_args(parser, default_target=10.0, default_trials=1):
    parser.add_argument("--quick", action="store_true",
                        help="short smoke test; NOT valid for final timing requirements")
    parser.add_argument("--target-seconds", type=float, default=default_target)
    parser.add_argument("--trials", type=int, default=default_trials)
    parser.add_argument("--size", type=int, default=0,
                        help="override calibrated workload size")
    parser.add_argument("--commit", action="store_true",
                        help="commit this task's code and telemetry after completion")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seed", type=str, default="")
    return parser

def prepare(args, task):
    root = Path(__file__).resolve().parent
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    if args.quick:
        args.target_seconds = min(args.target_seconds, 2.0)
        args.trials = 1
        if task == "task1":
            args.workers = [1, 2]
        elif task in ("task2", "task3"):
            args.workers = [1, 2]
    return root, logs / f"{task}.jsonl"

def identity_seed(extra=""):
    host = socket.gethostname()
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or "unknown"
    return hashlib.sha256(f"{host}:{user}:{extra}".encode()).hexdigest()

def worker_seed(worker_id, extra=""):
    return int(hashlib.sha256(f"{identity_seed(extra)}:{worker_id}".encode()).hexdigest()[:16], 16)

def digest_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())

def telemetry_start():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "pid": os.getpid(),
        "start_wall_ns": time.perf_counter_ns(),
        "start_process_ns": time.process_time_ns(),
        "start_user_s": usage.ru_utime,
        "start_system_s": usage.ru_stime,
        "start_maxrss": usage.ru_maxrss,
        "start_nvcsw": usage.ru_nvcsw,
        "start_nivcsw": usage.ru_nivcsw,
    }

def telemetry_end(start):
    usage = resource.getrusage(resource.RUSAGE_SELF)
    end_wall = time.perf_counter_ns()
    end_cpu = time.process_time_ns()
    return {
        "pid": start["pid"],
        "wall_ns": end_wall - start["start_wall_ns"],
        "process_ns": end_cpu - start["start_process_ns"],
        "user_s": usage.ru_utime - start["start_user_s"],
        "system_s": usage.ru_stime - start["start_system_s"],
        "peak_rss": usage.ru_maxrss,
        "voluntary_context_switches_delta": usage.ru_nvcsw - start["start_nvcsw"],
        "involuntary_context_switches_delta": usage.ru_nivcsw - start["start_nivcsw"],
    }

def git_commit(root, message):
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-m", message], cwd=root, check=True)

def calibrate_seconds(run_fn, target_s, initial_size, quick=False):
    """Geometric calibration from measured throughput. Returns a workload size."""
    if quick:
        return max(1, initial_size)
    size = max(1, initial_size)
    for attempt in range(8):
        t0 = time.perf_counter()
        run_fn(size)
        elapsed = max(time.perf_counter() - t0, 0.01)
        ratio = target_s / elapsed
        if 0.90 <= ratio <= 1.10:
            return size
        # Damp the update to reduce overshoot on nonlinear workloads.
        size = max(1, int(size * min(max(ratio, 0.25), 4.0) ** 0.75))
    return size

def write_trial(path, task, mode, p, trial, elapsed, work, output_hash, extra=None):
    record = {
        "task": task, "mode": mode, "p": p, "trial": trial,
        "timestamp_unix": time.time(), "wall_seconds": elapsed,
        "work_units": work, "output_sha256": output_hash,
        "hardware": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
    }
    if extra:
        record.update(extra)
    append_jsonl(path, record)
    print(f"[{task}] mode={mode} p={p} trial={trial} "
          f"Tp={elapsed:.3f}s hash={output_hash[:12]}", flush=True)
    return record

def karp_flatt(t1, tp, p):
    if p <= 1 or t1 <= 0 or tp <= 0:
        return 0.0
    return (p * tp - t1) / (t1 * (p - 1))

def summary_rows(records):
    # Average repeated trials per mode and worker count.
    grouped = {}
    for r in records:
        grouped.setdefault((r.get("mode", "default"), r["p"]), []).append(r["wall_seconds"])
    rows = []
    for mode in sorted({k[0] for k in grouped}):
        if (mode, 1) not in grouped:
            continue
        t1 = sum(grouped[(mode, 1)]) / len(grouped[(mode, 1)])
        for p in sorted(k[1] for k in grouped if k[0] == mode):
            tp = sum(grouped[(mode, p)]) / len(grouped[(mode, p)])
            speedup = t1 / tp
            efficiency = speedup / p
            e = karp_flatt(t1, tp, p)
            rows.append((mode, p, t1, tp, speedup, efficiency, e))
    return rows
