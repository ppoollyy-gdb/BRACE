"""Isolated old/native baseline comparisons, then a gated continuous pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

from . import portable_baseline_runs as runs
from .priority_full_campaign import save, source_identity, input_identity
from ..baselines import scip_native_candidate as native
from ..baselines import solvers

MODULE = 'repair_design.experiments.runners.misocp_redesign_probe'


def snapshot(problem, path):
    matrix = sparse.csr_matrix(problem.matrix)
    np.savez_compressed(path, original=problem.original, clean=problem.clean,
        matrix_data=matrix.data, matrix_indices=matrix.indices, matrix_indptr=matrix.indptr,
        matrix_shape=matrix.shape, lower=problem.lower, upper=problem.upper,
        groups=problem.groups, variable_lower=problem.variable_lower,
        variable_upper=problem.variable_upper, scale=problem.scale,
        error_mask=problem.error_mask, attribute_edit_cost=problem.attribute_edit_cost,
        k=problem.k_tolerance, n=problem.n, m=problem.m)


def child(args):
    root = args.results_dir
    root.mkdir(parents=True, exist_ok=True)
    solve = native.solve_cell_first_misocp if args.variant == 'native' else solvers.solve_cell_first_misocp
    if args.continuous:
        runs.solve_cell_first_misocp = solve  # Child-only opt-in; no production import is changed.
        original_optimizer = runs._solve_optimizer
        def observed(problem, *a, **kw):
            snapshot(problem, root/'last_model.npz')
            return original_optimizer(problem,*a,**kw)
        runs._solve_optimizer = observed
        result = runs.run_one(args.dataset,'misocp',args.k,16,root/'runs',
                              row_limit=1024,merge_previous_window=True,
                              misocp_solver='SCIP',scip_nlp_ordering='amd')
        save(root/'result.json',dict(successful_complete=result.get('status')=='complete'
             and bool(result.get('feasible')), result=result))
        return
    case = runs._load_case(runs.DEFAULT_CASES[args.dataset])
    start, stop = args.start_row, args.start_row+16
    dirty = runs._read_case_span(case['dirty_path'],start,stop)
    clean = runs._read_case_span(case['clean_path'],start,stop)
    halo = {}
    if start:
        preceding = runs._read_case_span(case['clean_path'],start-2,start)
        halo = {start-2+i:row for i,row in enumerate(preceding)}
    problem = runs._make_batch_problem(case,dirty,clean,start,halo,args.k)
    snapshot(problem,root/'model.npz')
    save(root/'case.json',dict(dataset=args.dataset,k=args.k,start=start,rows=16,
         boundary='clean preceding two rows; NOT the deleted historical MISOCP failure halo',
         variant=args.variant, threads=1))
    def progress(event):
        save(root/'progress.json',dict(event=event,updated_at=time.strftime('%F %T')))
    began = time.perf_counter()
    values,status,details = solve(problem,solver='SCIP',scip_nlp_ordering='amd',progress_callback=progress)
    seconds = time.perf_counter()-began
    feasible = values is not None and native.certify(problem,values)
    success = (feasible and details.get('stage1_status')=='optimal' and details.get('stage2_status')=='optimal')
    result = dict(dataset=args.dataset,k=args.k,start=start,variant=args.variant,
                  status=str(status),runtime_s=seconds,feasible=bool(feasible),
                  successful_complete=bool(success),details=details)
    if success:
        mask = runs._load_visible_error_mask(case)[start:stop]
        count = np.bincount(problem.groups)
        metrics = runs._evaluate_batch(problem,values,np.zeros(len(count)),np.zeros(len(count)),
                                      np.asarray(case['normalization']['scale']),mask)
        result.update(cell_changes=metrics['cell_changes'],movement=metrics['value_movement'],
                      **runs._accuracy_summary(metrics,runs.VISIBLE_METRICS))
        np.save(root/'repaired.npy',values)
    save(root/'result.json',result)


def run_process(root,dataset,k,start,variant,continuous=False):
    folder = root/('continuous' if continuous else 'paired')/f'{dataset}_K{k:g}_R{start}_{variant}'
    folder.mkdir(parents=True,exist_ok=True)
    command = [sys.executable,'-u','-m',MODULE,'--child','--dataset',dataset,'--k',str(k),
               '--start-row',str(start),'--variant',variant,'--results-dir',str(folder)]
    if continuous:
        command.append('--continuous')
    limit = None if continuous else 180
    with (folder/'solver.log').open('a') as log:
        process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(folder/'process.json',dict(pid=process.pid,command=command,diagnostic_limit_s=limit))
        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(process.pid,signal.SIGKILL)
            code = process.wait()
            save(folder/'result.json',dict(status='diagnostic_timeout',successful_complete=False))
    path = folder/'result.json'
    if not path.exists():
        save(path,dict(status='process_failed',exit_code=code,successful_complete=False))
    result = json.loads(path.read_text())
    return dict(dataset=dataset,k=k,start=start,variant=variant,continuous=continuous,
                successful_complete=result.get('successful_complete',False),
                status=result.get('status',result.get('result',{}).get('status')),
                count_optimum=result.get('details',{}).get('count_optimum'),
                result_path=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--child',action='store_true')
    parser.add_argument('--continuous',action='store_true')
    parser.add_argument('--dataset',choices=['swat','wadi'])
    parser.add_argument('--k',type=float)
    parser.add_argument('--start-row',type=int,default=0)
    parser.add_argument('--variant',choices=['old','native'],default='native')
    args = parser.parse_args()
    if args.child:
        child(args)
        return
    root = args.results_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'plan.json').exists():
            raise ValueError('use a fresh diagnostic result directory')
        tasks = [(dataset,k,start,variant) for dataset in ['swat','wadi'] for k in [0.,.2]
                 for start in [0,1000,327408] for variant in ['old','native']]
        save(root/'plan.json',dict(tasks=tasks,workers=4,input_files=input_identity(),
             source_sha256=source_identity(),native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
             comparison='same frozen block and clean halo; not exact replay of deleted failure state',
             gate='all 12 native blocks certified optimal, no cardinality mismatch on successful old pairs',
             next_phase='four native continuous 1024-row pilots; never auto-replace full baseline',
             production_changed=False))
        outcomes = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run_process,root,*task) for task in tasks]
            for future in as_completed(futures):
                outcomes.append(future.result())
                pd.DataFrame(outcomes).to_csv(root/'paired.csv',index=False)
                save(root/'state.json',dict(phase='paired',completed=len(outcomes),total=len(tasks),updated_at=time.strftime('%F %T')))
        new = [r for r in outcomes if r['variant']=='native']
        mismatches = []
        for row in new:
            old = next(r for r in outcomes if (r['dataset'],r['k'],r['start'],r['variant']) ==
                       (row['dataset'],row['k'],row['start'],'old'))
            if old['successful_complete'] and row['successful_complete'] and old['count_optimum']!=row['count_optimum']:
                mismatches.append([row['dataset'],row['k'],row['start'],old['count_optimum'],row['count_optimum']])
        passed = all(r['successful_complete'] for r in new) and not mismatches
        save(root/'gate.json',dict(passed=passed,cardinality_mismatches=mismatches))
        if not passed:
            save(root/'DONE.json',dict(status='paired_gate_not_passed',results=outcomes))
            return
        continuous = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run_process,root,dataset,k,0,'native',True)
                       for dataset in ['swat','wadi'] for k in [0.,.2]]
            for future in as_completed(futures):
                continuous.append(future.result())
                save(root/'state.json',dict(phase='continuous',completed=len(continuous),total=4,results=continuous))
        save(root/'DONE.json',dict(status='validation_finished',results=continuous,
             all_successful=all(r['successful_complete'] for r in continuous),production_changed=False))


if __name__=='__main__':
    main()
