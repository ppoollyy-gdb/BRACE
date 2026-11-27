"""Four full-data native SCIP baselines in independent single-thread processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import portable_baseline_runs as runs
from .misocp_redesign_probe import snapshot
from .misocp_reliable_campaign import active_saved_process, process_token
from .priority_full_campaign import input_identity, save
from ..baselines import scip_native_candidate as native

MODULE = 'repair_design.experiments.runners.native_misocp_campaign'
TIMING = 'native_repro_io_excluded_v1'
CASES = [('swat',0.),('wadi',0.),('swat',.2),('wadi',.2)]


def tag(dataset,k,batch_size=16):
    return f'{dataset}_misocp_K{k:g}_B{batch_size}'


def source_identity():
    paths = [Path(__file__),Path(native.__file__),Path(runs.__file__),
             runs.ROOT/'experiments/baselines/solvers.py',
             runs.ROOT/'experiments/runners/misocp_redesign_probe.py']
    return {str(p.relative_to(runs.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def record_io(record):
    if record.get('native_timing_protocol') == TIMING:
        return 0.
    if record.get('merge_attempted'):
        return (record.get('single_window_diagnostics',{}).get('native_fixture_io_s',0.)
                + record.get('merge_diagnostics',{}).get('native_fixture_io_s',0.))
    return record.get('native_fixture_io_s',0.)


def exclude_repro_io(task,summary):
    """Exclude only measured fixture serialization, preserving all actual solve/retry time."""
    path = task/'batches.jsonl'
    temporary = path.with_suffix('.timing.tmp')
    total = 0.
    with path.open() as source,temporary.open('w') as target:
        for line in source:
            record = json.loads(line)
            if 'solver_s' in record and record.get('native_timing_protocol') != TIMING:
                duration = record_io(record)
                assert 0 <= duration <= record['solver_s']+1e-6
                record['solver_s'] = max(0.,record['solver_s']-duration)
                if record.get('merge_attempted'):
                    record['merge_solver_s'] = max(0.,record.get('merge_solver_s',0.)-
                        record.get('merge_diagnostics',{}).get('native_fixture_io_s',0.))
                record.update(native_timing_protocol=TIMING,native_excluded_fixture_io_s=duration)
                total += duration
            target.write(json.dumps(record)+'\n')
    temporary.replace(path)
    summary = dict(summary)
    summary['runtime_s'] -= total
    summary['total_runtime_s'] -= total
    summary.update(native_timing_protocol=TIMING,native_excluded_fixture_io_s=summary.get('native_excluded_fixture_io_s',0.)+total,
                   native_implementation='normalized_native_indicator_same_model_v1')
    save(task/'summary.json',summary)
    return summary


def child(root,dataset,k,batch_size=16):
    control = root/'cases'/tag(dataset,k,batch_size)
    control.mkdir(parents=True,exist_ok=True)
    original = runs._solve_optimizer
    runs.solve_cell_first_misocp = native.solve_cell_first_misocp
    def observed(problem,*a,**kw):
        began = time.perf_counter()
        snapshot(problem,control/'last_model.npz')
        serialization = time.perf_counter()-began
        result,status,details = original(problem,*a,**kw)
        details['native_fixture_io_s'] = serialization
        return result,status,details
    runs._solve_optimizer = observed
    result = runs.run_one(dataset,'misocp',k,batch_size,root/'full',
                          merge_previous_window=True,misocp_solver='SCIP',scip_nlp_ordering='amd')
    if result.get('status')=='complete' and result.get('feasible'):
        result = exclude_repro_io(root/'full'/tag(dataset,k,batch_size),result)
        (control/'last_model.npz').unlink(missing_ok=True)
    save(control/'result.json',dict(status=result.get('status'),feasible=result.get('feasible',False)))


def completed(path):
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    return r.get('status')=='complete' and r.get('feasible') and r.get('native_timing_protocol')==TIMING


def run_case(root,dataset,k,batch_size=16):
    name = tag(dataset,k,batch_size)
    control = root/'cases'/name
    control.mkdir(parents=True,exist_ok=True)
    task = root/'full'/name
    terminal = root/'full/failures'/f'{name}.json'
    if completed(task/'summary.json'):
        return dict(dataset=dataset,k=k,status='complete')
    if terminal.exists():
        return dict(dataset=dataset,k=k,status='failed',diagnosis=str(terminal))
    command = [sys.executable,'-u','-m',MODULE,'--child','--dataset',dataset,'--k',str(k),
               '--results-dir',str(root)]
    if batch_size != 16:
        command.extend(['--batch-size',str(batch_size)])
    process_path = control/'process.json'
    previous = json.loads(process_path.read_text()) if process_path.exists() else {}
    process = None
    with (control/'solver.log').open('a') as log:
        if active_saved_process(previous,command):
            pid = previous['pid']
        else:
            if process_token(previous.get('pid',-1)) is not None:
                raise RuntimeError('saved native solver process still alive with different identity')
            process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            pid = process.pid
            previous = dict(pid=pid,start_token=process_token(pid),command=command,started_at=time.strftime('%F %T'))
            save(process_path,previous)
        while (process.poll() is None if process is not None else process_token(pid)==previous['start_token']):
            time.sleep(10)
    if completed(task/'summary.json'):
        return dict(dataset=dataset,k=k,status='complete')
    failure = dict(status='failed',reason='native process exited without a complete certified result',
                   exit_code=process.returncode if process is not None else None,
                   reproducible_model=str(control/'last_model.npz'),finished_at=time.strftime('%F %T'))
    if task.exists():
        failure = runs._finalize_misocp_failure(task,failure)
    if not terminal.exists():
        terminal.parent.mkdir(parents=True,exist_ok=True)
        save(terminal,failure)
    return dict(dataset=dataset,k=k,status='failed',diagnosis=str(terminal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--child',action='store_true')
    parser.add_argument('--dataset',choices=['swat','wadi'])
    parser.add_argument('--k',type=float,choices=[0.,.2])
    parser.add_argument('--batch-size',type=int,choices=[16,100],default=16)
    args = parser.parse_args()
    root = args.results_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    if args.child:
        child(root,args.dataset,args.k,args.batch_size)
        return
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        validation_root = runs.ROOT/'results/misocp_redesign'
        validation = json.loads((validation_root/'DONE.json').read_text())
        gate = json.loads((validation_root/'gate.json').read_text())
        validated_plan = json.loads((validation_root/'plan.json').read_text())
        if not validation.get('all_successful') or not gate.get('passed'):
            raise ValueError('native validation gate not passed')
        if validated_plan['native_sha256'] != hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest():
            raise ValueError('native solver changed since successful validation')
        inputs,identity = input_identity(),source_identity()
        plan = dict(cases=CASES,workers=4,solver_threads=1,solver_time_limit_s=None,
                    batch_size=args.batch_size,full_data=True,objective='L0_then_normalized_L1',
                    implementation='normalized_native_indicator_same_model_v1',
                    input_files=inputs,source_sha256=identity,metric_protocol=runs.VISIBLE_METRICS,
                    certification_protocol=runs.CERTIFICATION_PROTOCOL,timing_protocol=TIMING,
                    budget='per original batch/template independent; two-batch recovery preserves both budgets',
                    validation='../misocp_redesign/DONE.json')
        plan = json.loads(json.dumps(plan))
        path = root/'plan.json'
        if path.exists() and json.loads(path.read_text())!=plan:
            raise ValueError('native campaign configuration/source changed; refusing mixed results')
        save(path,plan)
        (root/'full').mkdir(exist_ok=True)
        save(root/'coordinator.json',dict(pid=os.getpid(),started_at=time.strftime('%F %T')))
        results = []
        save(root/'state.json',dict(status='running',workers=4,cases=results,updated_at=time.strftime('%F %T')))
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(run_case,root,dataset,k,args.batch_size):(dataset,k) for dataset,k in CASES}
            for future in as_completed(futures):
                dataset,k = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = dict(dataset=dataset,k=k,status='controller_error',error=repr(error))
                results.append(result)
                save(root/'state.json',dict(status='running',workers=4,cases=results,updated_at=time.strftime('%F %T')))
        status = 'complete' if all(r['status']=='complete' for r in results) else 'finished_with_failures'
        save(root/'state.json',dict(status=status,cases=results,updated_at=time.strftime('%F %T')))
        save(root/'DONE.json',dict(status=status,cases=results))


if __name__=='__main__':
    main()
