"""V4 full-data campaign: V2 + 1e-6 score floor + guarded O(k log k) kernel.

No V3 support joint solve. Inputs/budgets/certification and historical results
are unchanged. Worker-local adapters are frozen in plan.json for resumption.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import portable_baseline_runs as runs
from .priority_full_campaign import source_identity,input_identity,save,resource_headroom
from ..core import delta_kernel,energy_greedy_benchmark as core
from ..core.delta_sweep import sweep_local_delta

CASES=[(d,k,w) for w in (64,256) for k in (0.,.2) for d in ('swat','wadi')]
CONFIG=dict(method_version='V4',base_version='V2',weight_floor=1e-6,
    delta_kernel='guarded_sweep_exact_breakpoint_binary_v1',
    support_joint=False,recovery_cap=200,movement_weight=.001,gain_threshold=1e-10)


def v4_weights(energy,budget):
    denominator=np.maximum(budget,CONFIG['weight_floor'])
    ratio=energy/denominator
    return (1.+30.*np.maximum(ratio-1.,0.))/denominator


@contextmanager
def use_v4():
    weights,kernel=core.group_weights,delta_kernel.compiled_local_delta
    core.group_weights=v4_weights
    delta_kernel.compiled_local_delta=sweep_local_delta
    try:
        yield
    finally:
        core.group_weights,delta_kernel.compiled_local_delta=weights,kernel


def execute(task):
    dataset,k,width,root,row_limit=task
    directory=Path(root)/'full'/f'{dataset}_ours_carry_K{k:g}_B{width}'
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'method_config.json'
    if path.exists() and json.loads(path.read_text())!=CONFIG:
        raise ValueError('V4 method configuration changed')
    save(path,CONFIG)
    with use_v4():
        result=runs.run_one(dataset,'ours_carry',k,width,Path(root)/'full',
            row_limit=row_limit,merge_previous_window=True,greedy_variant='priority_fast',
            metric_protocol=runs.VISIBLE_METRICS)
    if result.get('status')=='complete' and result.get('feasible'):
        result=dict(result,**CONFIG)
        save(directory/'summary.json',result)
    return result


def identity(workers,row_limit):
    sources=source_identity()
    sweep=Path(sweep_local_delta.py_func.__code__.co_filename).resolve()
    for path in (Path(__file__).resolve(),sweep):
        sources[str(path.relative_to(runs.ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(json.dumps(dict(source=sources,inputs=input_identity(),
        method=CONFIG,workers=workers,row_limit=row_limit,cases=CASES,
        threads_per_solver=1,metric_protocol=runs.VISIBLE_METRICS,
        certification_protocol=runs.CERTIFICATION_PROTOCOL,change_threshold=runs.CHANGE_THRESHOLD,
        budget='per template forward carry; original current/two-window L1 recovery',
        time_limit_s=None,automatic_report_refresh=False)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--row-limit',type=int)
    args=parser.parse_args()
    root=args.results_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        current=identity(args.workers,args.row_limit)
        plan=root/'plan.json'
        if plan.exists() and json.loads(plan.read_text())!=current:
            raise ValueError('source/input/protocol changed; refusing mixed V4 results')
        save(plan,current)
        resource=resource_headroom(root)
        if not resource['admissible']:
            raise RuntimeError(f'insufficient resources: {resource}')
        completed=[]
        pending=[]
        shapes={d:int(runs._load_case(runs.DEFAULT_CASES[d])['shape']['rows']) for d in ('swat','wadi')}
        save(root/'coordinator.json',dict(pid=os.getpid(),process_group=os.getpgid(0),
            started_at=time.strftime('%F %T'),workers=args.workers))
        for dataset,k,width in CASES:
            path=root/'full'/f'{dataset}_ours_carry_K{k:g}_B{width}'/'summary.json'
            record=json.loads(path.read_text()) if path.exists() else {}
            expected=shapes[dataset]
            if args.row_limit is not None:expected=min(expected,args.row_limit)
            if (record.get('status')=='complete' and record.get('feasible')
                    and record.get('method_version')=='V4' and record.get('shape',[None])[0]==expected):
                completed.append(record)
            else:
                pending.append((dataset,k,width,str(root),args.row_limit))
        errors=[]
        save(root/'state.json',dict(status='running',completed=len(completed),total=8,
            active_or_queued=[list(t[:3]) for t in pending],workers=args.workers,resource=resource,
            updated_at=time.strftime('%F %T')))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(execute,t):t for t in pending}
            for future in as_completed(futures):
                task=futures[future]
                try:
                    record=future.result()
                    if record.get('status')!='complete' or not record.get('feasible'):
                        raise RuntimeError(f"case did not complete: {record.get('status')}")
                    completed.append(record)
                    table=root/'summary.tmp.csv'
                    pd.DataFrame(completed).to_csv(table,index=False)
                    table.replace(root/'summary.csv')
                except Exception as exc:
                    errors.append(dict(case=list(task[:3]),error=repr(exc)))
                    save(root/'errors.json',errors)
                save(root/'state.json',dict(status='running',completed=len(completed),total=8,
                    failed=len(errors),workers=args.workers,updated_at=time.strftime('%F %T')))
        status='complete' if len(completed)==8 and not errors else 'finished_with_errors'
        save(root/'DONE.json',dict(status=status,complete_feasible=len(completed),total=8,errors=errors))
        save(root/'state.json',dict(status=status,completed=len(completed),total=8,
            failed=len(errors),updated_at=time.strftime('%F %T')))


if __name__=='__main__':
    main()
