"""Full portable cases on AEP, exchange_rate and PSM train; no legacy reruns.

One fresh process per experiment isolates worker-local dataset/kernel/backend
adapters. The coordinator and checkpoints support tmux disconnects/resumption.
"""
import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from . import portable_baseline_runs as runs
from . import native_misocp_campaign as native_campaign
from . import v4_campaign
from .priority_full_campaign import save, process_token, resource_headroom, source_identity

MODULE = 'repair_design.experiments.runners.additional_datasets_campaign'
ROOT = runs.ROOT/'results/additional_datasets_runs'
CASES = {name: runs.ROOT/'dataset/output'/folder for name, folder in (
    ('aep', 'AEP_all_mixed3_d0p05_s0'),
    ('exchange_rate', 'exchange_rate_all_mixed3_d0p05_s0'),
    ('psm', 'PSM_train_all_mixed3_d0p05_s0'))}
SIZES = {'ours_carry': (64, 256), 'l1_socp': (100, 1000, 10000), 'misocp': (16,)}
THREADS = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', NUMBA_NUM_THREADS='1')


def task_name(dataset, method, k, width):
    return f'{dataset}_{method}_K{k:g}_B{width}'


def sources():
    result = source_identity()
    for path in (Path(__file__), Path(v4_campaign.__file__),
                 Path(v4_campaign.sweep_local_delta.py_func.__code__.co_filename),
                 Path(native_campaign.__file__), Path(native_campaign.native.__file__),
                 Path(native_campaign.snapshot.__code__.co_filename),
                 runs.ROOT/'experiments/baselines/ipopt_amd.opt'):
        result[str(path.relative_to(runs.ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def inputs():
    return {str(p): dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
            for folder in CASES.values() for p in (folder/'clean.csv', folder/'dirty.csv', folder/'constraints.json')}


def make_plan(workers, row_limit=None):
    import pyscipopt
    validation = runs.ROOT/'results/misocp_redesign'
    gate = json.loads((validation/'gate.json').read_text())
    validated = json.loads((validation/'plan.json').read_text())
    if not gate.get('passed') or validated['native_sha256'] != hashlib.sha256(
            Path(native_campaign.native.__file__).read_bytes()).hexdigest():
        raise ValueError('native SCIP implementation differs from validated baseline')
    tasks = [dict(id=task_name(dataset, method, k, width), dataset=dataset, method=method,
                  k=k, width=width) for dataset in CASES for method, widths in SIZES.items()
             for k in (0., .2) for width in widths]
    shapes = {name: [int(runs._load_case(path)['shape'][axis]) for axis in ('rows', 'columns')]
              for name, path in CASES.items()}
    if row_limit is not None:
        shapes = {name: [min(row_limit, shape[0]), shape[1]] for name, shape in shapes.items()}
    return dict(source=sources(), inputs=inputs(), tasks=tasks, shapes=shapes,
                ours=dict(v4_campaign.CONFIG), sizes=SIZES, workers=workers, row_limit=row_limit,
                threads_per_case=1, time_limit_s=None, metric_protocol=runs.VISIBLE_METRICS,
                certification_protocol=runs.CERTIFICATION_PROTOCOL, change_threshold=runs.CHANGE_THRESHOLD,
                l1_budget='per-template independent batches; prior repaired halo fixed',
                ours_budget='per-template forward carry; current/two-window L1 recovery',
                misocp_budget='per-template independent batches; two-batch recovery preserves both budgets',
                misocp_objective='L0 then normalized L1; native SCIP; no time limit',
                scip_python_module=str(Path(pyscipopt.__file__).resolve()),
                versions={name: version(name) for name in ('numpy', 'scipy', 'cvxpy', 'clarabel', 'numba', 'pyscipopt')},
                reporting='only full feasible summaries; manual/event refresh; no periodic narrative updates')


def verify(plan):
    if sources() != plan['source'] or inputs() != plan['inputs']:
        raise ValueError('source/input changed; refusing mixed experiment results')


def complete(path, task, plan):
    if not path.exists():
        return False
    s = json.loads(path.read_text())
    valid = (s.get('status') == 'complete' and s.get('feasible') is True
             and s.get('shape') == plan['shapes'][task['dataset']]
             and s.get('k') == task['k'] and s.get('batch_size') == task['width']
             and s.get('metric_protocol') == runs.VISIBLE_METRICS
             and s.get('certification_protocol') == runs.CERTIFICATION_PROTOCOL)
    if task['method'] == 'ours_carry':
        valid = valid and s.get('method_version') == 'V4' and s.get('weight_floor') == 1e-6
    if task['method'] == 'misocp':
        valid = valid and s.get('native_timing_protocol') == native_campaign.TIMING
    return bool(valid)


def worker(root, ident):
    plan = json.loads((root/'plan.json').read_text())
    verify(plan)
    task = next(t for t in plan['tasks'] if t['id'] == ident)
    directory = root/'full'/ident
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(task, ours=plan['ours'] if task['method'] == 'ours_carry' else None)
        path = directory/'campaign_config.json'
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError('cannot change task configuration on resume')
        save(path, config)
        runs.DEFAULT_CASES.update(CASES)
        try:
            kwargs = dict(row_limit=plan['row_limit'], metric_protocol=runs.VISIBLE_METRICS)
            if task['method'] == 'ours_carry':
                with v4_campaign.use_v4():
                    result = runs.run_one(task['dataset'], 'ours_carry', task['k'], task['width'],
                        root/'full', greedy_variant='priority_fast', merge_previous_window=True, **kwargs)
                if result.get('status') == 'complete' and result.get('feasible'):
                    save(directory/'summary.json', dict(result, **v4_campaign.CONFIG))
            elif task['method'] == 'l1_socp':
                runs.run_one(task['dataset'], 'l1_socp', task['k'], task['width'], root/'full', **kwargs)
            else:
                if plan['row_limit'] is not None:
                    raise ValueError('native MISOCP smoke checks use complete temporary portable cases')
                native_campaign.child(root, task['dataset'], task['k'], task['width'])
            if not complete(directory/'summary.json', task, plan):
                raise RuntimeError('experiment did not produce a full feasible result; inspect failure.json')
        except Exception:
            save(directory/'worker_error.json', dict(error=traceback.format_exc(),
                                                    updated_at=time.strftime('%F %T')))
            raise


def report(root):
    from ..analysis.update_experiment_tables import atomic_write
    import csv
    import io
    plan = json.loads((root/'plan.json').read_text())
    rows = []
    for task in plan['tasks']:
        directory = root/'full'/task['id']
        row = dict(dataset=task['dataset'], k=task['k'], method=task['method'], width=task['width'],
                   status='queued', progress_pct=0., time_min='', cell_changes='', movement='', f1='', mae='')
        cp = directory/'checkpoint.json'
        if cp.exists():
            checkpoint = json.loads(cp.read_text())
            row.update(status='running', progress_pct=100*checkpoint['next_batch']/math.ceil(
                plan['shapes'][task['dataset']][0]/task['width']))
        process = directory/'process.json'
        if process.exists():
            p = json.loads(process.read_text())
            if process_token(p['pid']) == p.get('start_token'):
                row['status'] = 'running'
        if (directory/'worker_error.json').exists() or (directory/'failure.json').exists():
            row['status'] = 'failed'
        if (root/'full/failures'/(task['id']+'.json')).exists():
            row['status'] = 'failed'
        if complete(directory/'summary.json', task, plan):
            summary = json.loads((directory/'summary.json').read_text())
            from ..analysis.raw_movement import cached, compute
            evaluation = cached(directory) or compute((directory,task['dataset']))
            row.update(status='complete', progress_pct=100., time_min=summary['total_runtime_s']/60,
                cell_changes=evaluation['cell_changes_raw'], movement=evaluation['movement_raw'],
                f1=evaluation['f1_plain_raw'], mae=summary['mae_all_cells'])
        rows.append(row)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(root/'results.csv', text.getvalue())
    counts = {state: sum(r['status'] == state for r in rows) for state in ('complete', 'running', 'queued', 'failed')}
    save(root/'progress.json', dict(**counts, total=len(rows), updated_at=time.strftime('%F %T')))
    return rows


def coordinate(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = json.loads(json.dumps(make_plan(workers)))
        path = root/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('frozen campaign plan differs')
        save(path, plan)
        save(root/'coordinator.json', dict(pid=os.getpid(), workers=workers, started_at=time.strftime('%F %T')))
        rows = report(root)
        pending = [t for t, row in zip(plan['tasks'], rows) if row['status'] != 'complete']
        # Launch greedy/L1 first, smaller datasets first; native solvers use spare slots.
        pending.sort(key=lambda t: (t['method'] == 'misocp', plan['shapes'][t['dataset']][0],
                                    t['method'] != 'ours_carry', -t['width'], t['k']))
        active = {}
        for task in list(pending):
            path = root/'full'/task['id']/'process.json'
            if path.exists():
                p = json.loads(path.read_text())
                if process_token(p['pid']) == p.get('start_token'):
                    active[task['id']] = (task, p, None)
                    pending.remove(task)
        while pending or active:
            changed = False
            for ident, (task, saved, child) in list(active.items()):
                ended = child.poll() is not None if child else process_token(saved['pid']) != saved['start_token']
                if ended:
                    del active[ident]
                    directory = root/'full'/ident
                    if not complete(directory/'summary.json', task, plan) and not (directory/'worker_error.json').exists():
                        save(directory/'worker_error.json', dict(error='worker exited without full feasible summary',
                            returncode=child.returncode if child else None, updated_at=time.strftime('%F %T')))
                    print(f"{time.strftime('%F %T')} finished {ident}", flush=True)
                    changed = True
            resource = resource_headroom(root)
            if resource['admissible'] and resource['available_gib'] >= 96 and resource['load_1m'] < resource['affinity_cpus']-6:
                while pending and len(active) < workers:
                    verify(plan)
                    task = pending.pop(0)
                    directory = root/'full'/task['id']
                    directory.mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, '-u', '-m', MODULE, '--results-dir', str(root), '--case', task['id']]
                    with (directory/'worker.log').open('a') as log:
                        child = subprocess.Popen(command, env=dict(os.environ, **THREADS),
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    saved = dict(pid=child.pid, start_token=process_token(child.pid),
                                 started_at=time.strftime('%F %T'), command=command)
                    save(directory/'process.json', saved)
                    active[task['id']] = (task, saved, child)
                    print(f"{time.strftime('%F %T')} started {task['id']} pid={child.pid}", flush=True)
                    changed = True
            if changed:
                report(root)
                from ..analysis.update_experiment_tables import write_reports
                write_reports(runs.ROOT/'results')
            save(root/'state.json', dict(status='running' if active else 'waiting_resources',
                active=list(active), queued=[t['id'] for t in pending], resource=resource,
                workers=workers, updated_at=time.strftime('%F %T')))
            if pending or active:
                time.sleep(10)
        rows = report(root)
        count = sum(r['status'] == 'complete' for r in rows)
        result = dict(status='complete' if count == len(rows) else 'finished_with_failures',
                      completed=count, total=len(rows), finished_at=time.strftime('%F %T'))
        save(root/'DONE.json', result)
        save(root/'state.json', dict(result, active=[], queued=[]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--case')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.case:
        worker(args.results_dir.resolve(), args.case)
    elif args.report:
        report(args.results_dir.resolve())
    else:
        coordinate(args.results_dir.resolve(), args.workers)


if __name__ == '__main__':
    main()
