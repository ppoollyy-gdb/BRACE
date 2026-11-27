"""Resumable pilot-to-full campaign for two opt-in greedy candidates.

Each variant has a configurable number of single-thread workers. Existing campaigns are untouched.
Only complete, feasible cases populate final metrics; checkpoints are work state.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from . import portable_baseline_runs as runs

VARIANTS = ("priority_fast", "priority_sparse")
CASES = [(dataset, k, width) for width in (64, 256)
         for k in (0., .2) for dataset in ("swat", "wadi")]
SUMMARY_CACHE = {}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_identity():
    base = Path(__file__).resolve().parents[1]
    paths = (Path(__file__), base/"runners/portable_baseline_runs.py",
             base/"core/energy_greedy_benchmark.py", base/"core/delta_kernel.py",
             base/"baselines/solvers.py")
    return {str(p.relative_to(runs.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def input_identity():
    return {str(path): dict(size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
            for directory in runs.DEFAULT_CASES.values()
            for path in (directory/"dirty.csv", directory/"clean.csv", directory/"constraints.json")}


def tag(dataset, k, width):
    return f"{dataset}_ours_carry_K{k:g}_B{width}"


def selected_variants(root, requested=None):
    """Resume the active plan, not variants cancelled from that plan."""
    path = root/"plan.json"
    variants = tuple(requested if requested is not None else
                     json.loads(path.read_text())["variants"] if path.exists() else VARIANTS)
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= set(VARIANTS):
        raise ValueError("invalid campaign variants")
    return variants


def resource_headroom(root):
    available = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    cpus = len(os.sched_getaffinity(0))
    load = os.getloadavg()[0]
    disk = shutil.disk_usage(root).free
    return dict(available_gib=round(available/2**30, 2), affinity_cpus=cpus,
                load_1m=round(load, 2), disk_free_gib=round(disk/2**30, 2),
                admissible=available >= 64*2**30 and disk >= 20*2**30 and load < cpus-4)


def process_token(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def complete_summary(path, expected_rows):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if (record.get("status") != "complete" or not record.get("feasible")
            or record.get("shape", [None])[0] != expected_rows):
        return None
    return record


def audit_pilot(directory):
    """Reconstruct archived repairs independently of the incremental ledger."""
    records = []
    cases = {dataset: runs._load_case(runs.DEFAULT_CASES[dataset]) for dataset in ("swat", "wadi")}
    for dataset, k, width in CASES:
        task = directory/tag(dataset, k, width)
        case = cases[dataset]
        dirty = pd.read_csv(case["dirty_path"], nrows=1024).to_numpy(dtype=float)
        clean = pd.read_csv(case["clean_path"], nrows=1024).to_numpy(dtype=float)
        problem = runs._make_batch_problem(case, dirty, clean, 0, {}, k)
        with tempfile.TemporaryDirectory(prefix="mtsclean-pilot-audit-") as temporary:
            path = runs.export_committed_repairs(task, Path(temporary)/"repaired.npy")
            repaired = np.load(path).reshape(-1)
        counts = np.bincount(problem.groups, minlength=len(case["templates"]))
        energy = runs._batch_energy(problem, repaired, len(counts))
        checkpoint = json.loads((task/"checkpoint.json").read_text())
        ledger_matches = (np.array_equal(counts, checkpoint["group_count"])
                          and np.allclose(energy, checkpoint["group_energy"], rtol=1e-8, atol=1e-8))
        certified = runs._greedy_candidate_is_valid(problem, repaired, counts*k*k)
        record = dict(dataset=dataset, k=k, window=width, raw_certified=certified,
                      ledger_matches=bool(ledger_matches),
                      ledger_max_energy_difference=float(np.max(abs(energy-checkpoint["group_energy"]))))
        records.append(record)
    save(directory/"archive_audit.json", records)
    return all(r["raw_certified"] and r["ledger_matches"] for r in records)


def run_variant(root, variant, workers, identity, shapes, inputs):
    state_path = root/variant/"state.json"
    for phase in ("pilot", "full"):
        output = root/variant/phase
        output.mkdir(parents=True, exist_ok=True)
        expected = {dataset: 1024 if phase == "pilot" else shape[0] for dataset, shape in shapes.items()}
        missing = [tag(d, k, w) for d, k, w in CASES
                   if complete_summary(output/tag(d, k, w)/"summary.json", expected[d]) is None]
        if missing:
            if source_identity() != identity:
                raise RuntimeError("algorithm source changed; refusing to mix campaign versions")
            if input_identity() != inputs:
                raise RuntimeError("dataset files changed; refusing to mix inputs")
            process_path = output/"process.json"
            previous = json.loads(process_path.read_text()) if process_path.exists() else {}
            active = (previous.get("start_token") is not None
                      and process_token(previous.get("pid", -1)) == previous["start_token"])
            process = None
            if active:
                pid = previous["pid"]  # Reattach after coordinator interruption.
            else:
                while True:
                    resource = resource_headroom(root)
                    if resource["admissible"]:
                        break
                    save(state_path, dict(status="waiting_resources", phase=phase, resource=resource))
                    time.sleep(30)
                command = [sys.executable, "-u", "-m", runs.MODULE,
                           "--methods", "ours_carry", "--datasets", "swat", "wadi",
                           "--k-values", "0", "0.2", "--batch-sizes", "64", "256",
                           "--workers", str(workers), "--merge-previous-window",
                           "--metric-protocol", runs.VISIBLE_METRICS,
                           "--greedy-variant", variant, "--results-dir", str(output)]
                if phase == "pilot":
                    command += ["--row-limit", "1024"]
                env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
                with (output/"campaign.log").open("a") as log:
                    process = subprocess.Popen(command, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                pid = process.pid
                save(process_path, dict(pid=pid, start_token=process_token(pid), command=command,
                                        started_at=time.strftime("%F %T")))
            save(state_path, dict(status="running", phase=phase, pid=pid, updated_at=time.strftime("%F %T")))
            while (process.poll() is None if process is not None
                   else process_token(pid) == previous.get("start_token")):
                time.sleep(10)
            missing = [tag(d, k, w) for d, k, w in CASES
                       if complete_summary(output/tag(d, k, w)/"summary.json", expected[d]) is None]
            if missing:
                result = dict(status="phase_failed", phase=phase, variant=variant,
                              incomplete_cases=missing, log=str(output/"campaign.log"))
                save(state_path, result)
                return result
        if phase == "pilot" and not audit_pilot(output):
            result = dict(status="pilot_archive_audit_failed", variant=variant, phase=phase)
            save(state_path, result)
            return result
    result = dict(status="complete", variant=variant, finished_at=time.strftime("%F %T"))
    save(state_path, result)
    return result


def fallback_statistics(task):
    windows, calls, seconds, early, terminal = set(), 0, 0., 0, 0
    with (task/"batches.jsonl").open() as source:
        for line in source:
            r = json.loads(line)
            if "solver_s" not in r:
                continue
            single = r.get("fallback_diagnostics", {}).get("solver_calls", int(bool(r.get("fallback_called"))))
            merged = r.get("merge_diagnostics", {}).get("solver_calls", 0)
            if single+merged:
                windows.add(r["batch_index"])
            calls += single+merged
            seconds += r.get("fallback_runtime_s", 0)+r.get("merge_solver_s", 0)
            early += bool(r.get("greedy_diagnostics", {}).get("recovery_certified_early"))
            terminal += bool(r.get("terminal_recheck_accepted"))
    return dict(l1_fallback_windows=len(windows), recorded_l1_solver_calls=calls,
                l1_runtime_min=seconds/60, early_certifications=early, terminal_certifications=terminal)


def write_tables(root, shapes, variants=None):
    variants = selected_variants(root, variants)
    states = {}
    for variant in variants:
        path = root/variant/"state.json"
        states[variant] = json.loads(path.read_text()) if path.exists() else dict(status="queued")
    for phase in ("pilot", "full"):
        rows = []
        for variant in variants:
            for dataset, k, width in CASES:
                task = root/variant/phase/tag(dataset, k, width)
                n = 1024 if phase == "pilot" else shapes[dataset][0]
                row = dict(variant=variant, dataset=dataset, k=k, window=width,
                           status="queued", completed_windows=0, total_windows=math.ceil(n/width),
                           progress_pct=0., runtime_min=None, cell_changes=None, movement=None,
                           f1=None, mae=None, feasible=None, l1_fallback_windows=None,
                           l1_fallback_fraction=None, recorded_l1_solver_calls=None,
                           l1_runtime_min=None, early_certifications=None, terminal_certifications=None)
                checkpoint = task/"checkpoint.json"
                if checkpoint.exists():
                    data = json.loads(checkpoint.read_text())
                    row.update(status="running", completed_windows=data["next_batch"],
                               progress_pct=min(100., data["next_batch"]*width/n*100))
                elif (task/"batches.jsonl").exists():
                    row["status"] = "running"
                if (task/"failure.json").exists():
                    row["status"] = "failed"
                summary_path = task/"summary.json"
                summary = complete_summary(summary_path, n)
                if summary is not None:
                    key = str(summary_path), summary_path.stat().st_mtime_ns
                    if key not in SUMMARY_CACHE:
                        SUMMARY_CACHE[key] = fallback_statistics(task)
                    row.update(status="complete", progress_pct=100.,
                               runtime_min=summary["total_runtime_s"]/60,
                               cell_changes=summary["cell_changes"], movement=summary["value_movement"],
                               f1=summary["f1"], mae=summary["mae"], feasible=summary["feasible"],
                               **SUMMARY_CACHE[key])
                    row["l1_fallback_fraction"] = row["l1_fallback_windows"]/row["total_windows"]
                rows.append(row)
        target = root/f"{phase}_results.csv"
        temporary = target.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(target)
    terminal = all(s["status"] in ("complete", "phase_failed", "pilot_archive_audit_failed", "controller_error")
                   for s in states.values())
    overall = ("complete" if all(s["status"] == "complete" for s in states.values()) else
               "finished_with_failures" if terminal else "running")
    save(root/"state.json", dict(status=overall, updated_at=time.strftime("%F %T"), variants=states))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--workers-per-variant", type=int, choices=(1, 2, 3, 4, 5, 6), default=2)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        help="default: resume variants in the existing plan, otherwise both")
    args = parser.parse_args()
    root = args.results_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/"coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        shapes = {d: [int(c["shape"]["rows"]), int(c["shape"]["columns"])]
                  for d in ("swat", "wadi") for c in [runs._load_case(runs.DEFAULT_CASES[d])]}
        identity = source_identity()
        inputs = input_identity()
        variants = selected_variants(root, args.variants)
        plan = dict(variants=list(variants), cases=CASES, shapes=shapes, pilot_rows=1024,
                    options={v: runs._recovery_options(0, v) for v in variants},
                    workers_per_variant=args.workers_per_variant, max_solver_workers=len(variants)*args.workers_per_variant,
                    threads_per_worker=1, greedy_time_limit_s=None, solver_time_limit_s=None,
                    metric_protocol=runs.VISIBLE_METRICS, certification_protocol=runs.CERTIFICATION_PROTOCOL,
                    budget_policy="per-template forward carry; two-window L1 recovery; final global RMS",
                    source_sha256=identity,
                    input_files=inputs,
                    versions={name: version(name) for name in ("numpy", "scipy", "cvxpy", "clarabel", "numba")})
        # JSON-normalize tuple/list fields for strict restart comparison.
        plan = json.loads(json.dumps(plan))
        path = root/"plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("campaign configuration/source changed; use a new result directory")
        save(path, plan)
        save(root/"coordinator.json", dict(pid=os.getpid(), started_at=time.strftime("%F %T")))
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = {pool.submit(run_variant, root, v, args.workers_per_variant, identity, shapes, inputs): v
                       for v in variants}
            while pending:
                done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    variant = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = dict(status="controller_error", variant=variant, error=repr(error))
                        save(root/variant/"state.json", result)
                    print(json.dumps(result), flush=True)
                write_tables(root, shapes, variants)
        save(root/"DONE.json", dict(finished_at=time.strftime("%F %T"),
             variants={v: json.loads((root/v/"state.json").read_text()) for v in variants}))


if __name__ == "__main__":
    main()
