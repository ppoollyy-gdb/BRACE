"""Validate recovery, then run complete MISOCP cases in isolated processes.

Only completed cases or terminal failure diagnoses survive. Checkpoints are
working state of active jobs, never prefix results published as full results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .portable_baseline_runs import _finalize_misocp_failure

MODULE = "repair_design.experiments.runners.portable_baseline_runs"
CASES = [("swat", 0.), ("wadi", 0.), ("swat", .2), ("wadi", .2)]


def save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(path)


def process_token(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def active_saved_process(saved, command):
    pid = saved.get('pid', -1)
    if saved.get('start_token') is None or process_token(pid) != saved['start_token']:
        return False
    try:
        actual = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    except (FileNotFoundError, ProcessLookupError):
        return False
    return saved.get('command') == command and actual == [x.encode() for x in command]


def run_case(root, phase, dataset, k):
    output = root/phase
    output.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset}_misocp_K{k:g}_B16"
    terminal = output/"failures"/f"{tag}.json"
    summary = output/tag/"summary.json"
    if terminal.exists():
        return dict(phase=phase, dataset=dataset, k=k, status="failed", diagnosis=str(terminal))
    if summary.exists():
        saved = json.loads(summary.read_text())
        if saved.get("status") == "complete" and saved.get("feasible"):
            return dict(phase=phase, dataset=dataset, k=k, status="complete", summary=str(summary))
        raise ValueError("unexpected non-complete summary")
    command = [sys.executable, "-u", "-m", MODULE, "--methods", "misocp",
               "--misocp-solver", "SCIP", "--scip-nlp-ordering", "amd",
               "--merge-previous-window", "--datasets", dataset, "--k-values", str(k),
               "--batch-sizes", "16", "--workers", "1", "--preserve-manifest",
               "--results-dir", str(output)]
    if phase == "pilot":
        command += ["--row-limit", "1024" if dataset == "swat" and k == 0 else "128"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    log_path = output/f"{tag}.log"
    fatal_message = None
    process_path = output/f"{tag}.process.json"
    saved = json.loads(process_path.read_text()) if process_path.exists() else {}
    with log_path.open("a") as log:
        process = None
        if active_saved_process(saved, command):
            pid = saved['pid']
        else:
            if process_token(saved.get('pid', -1)) is not None:
                raise RuntimeError('saved case process still alive but identity differs; refusing duplicate')
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            pid = process.pid
            saved = dict(pid=pid, command=command, start_token=process_token(pid),
                         started_at=time.strftime("%F %T"))
            save(process_path, saved)
        while True:
            try:
                if process is not None:
                    code = process.wait(timeout=10)
                    break
                if process_token(pid) != saved['start_token']:
                    code = None  # A reattached process is not our child; summary certifies success.
                    break
                time.sleep(10)
                raise subprocess.TimeoutExpired(command, 10)
            except subprocess.TimeoutExpired:
                with log_path.open("rb") as source:
                    source.seek(max(0, log_path.stat().st_size-8192))
                    tail = source.read().decode(errors="replace")
                if any(marker in tail for marker in (
                    "malloc.c:", "invalid pointer", "double free", "corrupted size", "Segmentation fault")):
                    fatal_message = tail[-2000:]
                    os.killpg(pid, signal.SIGKILL)
                    code = process.wait(timeout=10) if process is not None else -9
                    break
    if summary.exists():
        result = json.loads(summary.read_text())
        if result.get("status") == "complete" and result.get("feasible"):
            return dict(phase=phase, dataset=dataset, k=k, status="complete", summary=str(summary))
    # A native abort can kill a worker without running its Python finally.
    # Also terminate any orphaned descendants before deleting their work files.
    try:
        if process_token(pid) == saved['start_token']:
            os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    failure = dict(status="failed", phase=phase, dataset=dataset, k=k, exit_code=code,
                   reason="no fully certified complete result; see case log",
                   finished_at=time.strftime("%F %T"))
    if fatal_message:
        failure["native_error_tail"] = fatal_message
    if (output/tag).exists():
        failure = _finalize_misocp_failure(output/tag, failure)
    if not terminal.exists():
        terminal.parent.mkdir(exist_ok=True)
        save(terminal, failure)
    return dict(phase=phase, dataset=dataset, k=k, status="failed", diagnosis=str(terminal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    root = args.results_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = dict(solver="SCIP", nlp_ordering="amd", batch_size=16,
                objective="L0_then_normalized_L1", datasets=["swat", "wadi"],
                k_values=[0., .2], workers=args.workers, solver_threads=1,
                solver_time_limit_s=None, metric_protocol="constraint_visible_v1",
                recovery="two batches; separate original batch/template RMS constraints",
                pilot_rows={"swat_K0": 1024, "other_cases": 128},
                full_data=True, failure_policy="terminal diagnosis only; discard prefix files",
                comparison="existing L1 runs unchanged; same-batch strict L1 pairing is separate")
    plan["versions"] = {name: version(name) for name in ("cvxpy", "pyscipopt")}
    path = root/"plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("cannot mix campaign settings")
    save(path, plan)
    save(root/"coordinator.json", dict(pid=os.getpid(), started_at=time.strftime("%F %T")))
    records = []
    for phase in ("pilot", "full"):
        save(root/"state.json", dict(status="running", phase=phase, cases=records,
             updated_at=time.strftime("%F %T")))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_case, root, phase, dataset, k) for dataset, k in CASES]
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                print(json.dumps(record), flush=True)
                save(root/"state.json", dict(status="running", phase=phase, cases=records,
                     updated_at=time.strftime("%F %T")))
        if phase == "pilot" and any(r["status"] != "complete" for r in records):
            save(root/"state.json", dict(status="pilot_failed_full_not_started", cases=records))
            return
    complete = all(r["status"] == "complete" for r in records if r["phase"] == "full")
    save(root/"state.json", dict(status="complete" if complete else "finished_with_failures", cases=records,
         finished_at=time.strftime("%F %T")))


if __name__ == "__main__":
    main()
