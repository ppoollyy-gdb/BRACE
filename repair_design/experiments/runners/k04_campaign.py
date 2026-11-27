"""K=0.4 main experiments and L1 B16/B64 backfill, with frozen inputs/code.

Existing experiments are never restarted. Each task is a fresh single-thread
process; the numerical implementations and budget rules are reused unchanged.
"""
import argparse
from contextlib import ExitStack
import fcntl
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
import warnings
import signal
import shutil
import subprocess
import sys
import time
import traceback

from . import limited_misocp_campaign as mip
from . import v4_campaign as v4

shared=mip.shared
runs=shared.runs
tables=shared.tables
ROOT=runs.ROOT/'results/k04_runs'
MODULE='repair_design.experiments.runners.k04_campaign'
PROTOCOL='k04_and_l1_small_batches_v1'


def tasks(include_ablation=False,ours_k_values=(),ours_window_values=()):
    result=[]
    for ds in shared.CASES:
        for method,widths,ks in (
            ('ours_carry',(64,256),(.4,)),
            ('l1_socp',(16,64), (0.,.2)),
            ('l1_socp',(16,64,100),(.4,)),
            ('misocp',(16,64,100),(.4,))):
            for k in ks:
                for width in widths:
                    result.append(dict(id=f'{ds}_{method}_K{k:g}_B{width}',dataset=ds,
                        method=method,k=k,width=width,backend='scip_big_m' if method=='misocp' else None))
    if include_ablation:
        for k in (.6,.8):
            for method,widths in (('ours_carry',(64,256)),('l1_socp',(16,64,100)),('misocp',(16,64,100))):
                for width in widths:
                    result.append(dict(id=f'aep_{method}_K{k:g}_B{width}',dataset='aep',
                        method=method,k=k,width=width,backend='scip_big_m' if method=='misocp' else None,
                        experiment='ablation'))
        for width in (16,100,512):
            result.append(dict(id=f'aep_ours_carry_K0.2_B{width}',dataset='aep',
                method='ours_carry',k=.2,width=width,backend=None,experiment='ablation'))
        for k in ours_k_values:
            for width in (64,256):
                result.append(dict(id=f'aep_ours_carry_K{k:g}_B{width}',dataset='aep',
                    method='ours_carry',k=k,width=width,backend=None,experiment='ablation'))
        for width in ours_window_values:
            result.append(dict(id=f'aep_ours_carry_K0.2_B{width}',dataset='aep',
                method='ours_carry',k=.2,width=width,backend=None,experiment='ablation'))
    return result


def queue_key(task):
    return (task.get('experiment')=='ablation',task['method']=='misocp',
        tables.ROWS[task['dataset']]*tables.COLUMNS[task['dataset']],
        task['method']!='ours_carry',task['k']!=.4,task['k'],task['width'])


def reserve_gib(task):
    # Admission reserve only; the per-process 24 GiB address-space cap is unchanged.
    return {'misocp':20.,'ours_carry':8.,'l1_socp':2.}[task['method']]


def light_ablation(task):
    return (task.get('experiment')=='ablation' and task.get('dataset')=='aep'
        and task['method'] in ('ours_carry','l1_socp'))


def has_launch_memory(task,active_usage,available_gib):
    # One small AEP ablation may use current headroom while heavy solvers search.
    # Keep at least 96 GiB after its admission reserve; heavy admission is unchanged.
    if light_ablation(task):
        return (not any(light_ablation(t) for t,_ in active_usage)
            and available_gib-reserve_gib(task)>=96.)
    growth=sum(max(0.,reserve_gib(t)-rss) for t,rss in active_usage)
    return available_gib-growth-reserve_gib(task)>=64.


def plan_for(root):
    plan=tables.load(root/'plan.json')
    if plan:return plan
    root.mkdir(parents=True,exist_ok=True)
    plan=shared.create_plan(root,12,'scip_big_m',batch_sizes=[16,64,100])
    # Keep the audited MISOCP protocol; the manifest below also describes Ours/L1.
    plan.update(protocol=mip.PROTOCOL,campaign_protocol=PROTOCOL,tasks=tasks(),
        ours=dict(v4.CONFIG),mip_time_limit_s=None,mip_memory_limit_mb=16384.,
        l1_batch_sizes=[16,64,100],k_values=[.4,0.,.2],l1_two_window_recovery=True,
        publication='complete full-data results only; K0/K0.2 old runs retained; no B1000/B10000 in tables',
        budgets=dict(ours='per-template forward carry; current/two-window L1 recovery',
            l1='independent original batch/template; current/two-window recovery; both original budgets remain separate',
            misocp='independent original batch/template; two-window recovery; fixed-support L1'),
        time_policy='L1-SOCP/MISOCP: 6000-minute cumulative algorithm budget per case; no per-batch cap')
    plan['dependency_versions']['numba']=version('numba')
    extra=[Path(__file__),Path(mip.__file__),Path(v4.__file__),
        Path(v4.sweep_local_delta.py_func.__code__.co_filename),
        Path(v4.delta_kernel.__file__),Path(v4.core.__file__)]
    plan['source'].update({str(p.resolve()):shared.digest(p) for p in extra})
    shared.save(root/'plan.json',plan)
    return plan


def verify(root,plan):
    if (plan.get('campaign_protocol')!=PROTOCOL or plan['tasks']!=tasks(plan.get('include_ablation',False),plan.get('ours_ablation_k_values',()),plan.get('ours_ablation_window_values',()))
        or plan.get('l1_two_window_recovery') is not True
        or plan.get('ours')!=v4.CONFIG or plan.get('protocol')!=mip.PROTOCOL
        or plan.get('mip_time_limit_s') is not None or plan.get('case_time_limit_s')!=6000*60):
        raise ValueError('expanded experiment protocol changed')
    if shared.digest(root/'solver.py')!=plan['solver_sha256']:raise ValueError('frozen MISOCP changed')
    if {name:version(name) for name in (*shared.DEPENDENCIES,'numba')}!=plan['dependency_versions']:
        raise ValueError('solver dependencies changed')
    for name,digest in plan['source'].items():
        if shared.digest(Path(name))!=digest:raise ValueError('source changed: '+name)
    for name,identity in plan['inputs'].items():
        stat=Path(name).stat()
        if dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=identity:
            raise ValueError('input changed: '+name)


def complete(root,task,plan):
    folder=root/'full'/task['id']
    if task['method']=='misocp':return mip.complete(folder,plan)
    s=tables.load(folder/'summary.json')
    valid=(s.get('status')=='complete' and s.get('feasible') is True
        and s.get('shape')==plan['shapes'][task['dataset']] and s.get('k')==task['k']
        and s.get('batch_size')==task['width'] and s.get('campaign_protocol')==PROTOCOL
        and s.get('metric_protocol')==runs.VISIBLE_METRICS
        and s.get('certification_protocol')==runs.CERTIFICATION_PROTOCOL
        and shared.raw_movement.cached(folder) is not None)
    if task['method']=='ours_carry':
        valid=valid and all(s.get(k)==v for k,v in plan['ours'].items())
    else:
        a=tables.load(folder/'independent_audit.json')
        valid=valid and a.get('passed') is True and a.get('summary_sha256')==shared.digest(folder/'summary.json')
    return bool(valid)


def upgrade_l1_checkpoint(root,task):
    """Recover the pre-last-window ledger from an existing repair archive."""
    import numpy as np
    folder=root/'full'/task['id'];path=folder/'checkpoint.json';cp=tables.load(path)
    count=cp.get('next_batch',0)
    if not count or cp.get('rollback_checkpoint') is not None:return False
    width=task['width'];start=(count-1)*width;stop=count*width
    case=runs._load_case(shared.CASES[task['dataset']]);halo={}
    if count>1:
        with np.load(folder/'repair_chunks'/f'{count-2:08d}.npz') as archive:
            values=archive['values'];offset=int(archive['row_start'])
            if offset+len(values)!=start:raise ValueError('preceding archive ends at wrong row')
            halo={offset+i:values[i] for i in range(max(0,len(values)-2),len(values))}
    with np.load(folder/'repair_chunks'/f'{count-1:08d}.npz') as archive:
        if int(archive['row_start'])!=start:raise ValueError('legacy checkpoint already contains an untracked replacement')
        repaired=archive['values'].reshape(-1)
    last=None
    with (folder/'batches.jsonl').open() as stream:
        for line in stream:
            record=json.loads(line)
            if record.get('batch_index')==count-1 and record.get('complete'):last=record
    if last is None:raise ValueError('last committed metric record missing')
    aggregate={k:v-last[k] for k,v in cp['aggregate'].items()}
    problem=runs._make_batch_problem(case,runs._read_case_span(case['dirty_path'],start,stop),
        runs._read_case_span(case['clean_path'],start,stop),start,halo,task['k'])
    energy=np.asarray(cp['group_energy'])-runs._batch_energy(problem,repaired,len(cp['group_energy']))
    counts=np.asarray(cp['group_count'])-np.bincount(problem.groups,minlength=len(cp['group_count']))
    if energy.min(initial=0)<-1e-8 or counts.min(initial=0)<0:raise ValueError('invalid reconstructed ledger')
    cp.update(rollback_checkpoint=runs._window_snapshot(aggregate,np.maximum(energy,0.),counts,halo,start),
        merge_previous_window=True,l1_recovery_enabled_at_batch=count)
    shared.save(path,cp)
    return True


def failure_problem(root,task):
    folder=root/'full'/task['id']
    failure=tables.load(folder/'failure.json');cp=tables.load(folder/'checkpoint.json')
    index=failure['batch_index'];start=failure['row_start'];stop=failure['row_stop']
    if cp.get('next_batch',0)!=index or start!=index*task['width']:
        raise ValueError('failure does not match the committed checkpoint')
    case=runs._load_case(shared.CASES[task['dataset']])
    import numpy as np
    halo={int(k):np.asarray(v) for k,v in cp.get('halo',{}).items()}
    if failure.get('merge_attempted'):
        rollback=cp['rollback_checkpoint'];previous=rollback['row_start']
        halo={int(k):np.asarray(v) for k,v in rollback['halo'].items()}
        problem=runs._make_batch_problem(case,runs._read_case_span(case['dirty_path'],previous,stop),
            runs._read_case_span(case['clean_path'],previous,stop),previous,halo,task['k'])
        return runs._independent_window_problem(problem,case,previous,start)
    return runs._make_batch_problem(case,runs._read_case_span(case['dirty_path'],start,stop),
        runs._read_case_span(case['clean_path'],start,stop),start,halo,task['k'])


def independent_infeasibility(problem):
    """A necessary LP relaxation proves even the external RMS tolerance impossible.

    RMS_g <= K+eps implies every violation_i <= sqrt(N_g)*(K+eps).
    An infeasible affine system with these relaxed bounds is sufficient proof;
    a feasible relaxation makes no claim about the original conic problem.
    """
    import numpy as np
    from scipy import sparse
    from scipy.optimize import linprog
    began=time.perf_counter();p=problem
    base=p.matrix@p.original
    matrix=(sparse.diags(1/p.widths)@p.matrix@sparse.diags(p.scale)).tocsr()
    lower=(p.lower-base)/p.widths;upper=(p.upper-base)/p.widths
    counts=np.bincount(p.groups)
    radius=(p.k_tolerance+shared.misocp_methods.RMS_CERT_TOL)*np.sqrt(counts[p.groups])
    bounds=list(zip((p.variable_lower-p.original)/p.scale,(p.variable_upper-p.original)/p.scale))
    A=sparse.vstack([matrix,-matrix],format='csr')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        result=linprog(np.zeros(len(p.original)),A_ub=A,b_ub=np.r_[upper+radius,-lower+radius],
            bounds=bounds,method='highs',options=dict(threads=1,primal_feasibility_tolerance=1e-8,dual_feasibility_tolerance=1e-8))
        if result.status!=2:return None
        slack=sparse.csr_matrix(-np.ones((A.shape[0],1)))
        minimax=linprog(np.r_[np.zeros(len(p.original)),1.],A_ub=sparse.hstack([A,slack]),
            b_ub=np.r_[upper,-lower],bounds=bounds+[(0,None)],method='highs',options=dict(threads=1))
    return dict(protocol='necessary_rms_relaxation_highs_v1',independently_infeasible=True,
        lp_status=int(result.status),solver_message=result.message,k=p.k_tolerance,
        rms_tolerance=shared.misocp_methods.RMS_CERT_TOL,variables=len(p.original),rows=len(p.lower),
        max_group_count=int(counts.max(initial=0)),
        minimum_max_normalized_violation=float(minimax.fun) if minimax.status==0 else None,
        audit_runtime_s=time.perf_counter()-began)


def mark_infeasible(root,task,plan):
    folder=root/'full'/task['id'];failure=tables.load(folder/'failure.json')
    solver_status=failure.get('merge_status',failure.get('status'))
    if task['method']!='l1_socp' or solver_status not in ('infeasible','infeasible_inaccurate'):
        return False
    problem=failure_problem(root,task);proof=independent_infeasibility(problem)
    if proof is None:return False
    control=root/'cases'/task['id'];control.mkdir(parents=True,exist_ok=True)
    shared.snapshot(problem,control/'infeasible_model.npz')
    proof.update(recovery_span=failure.get('merge_span',[failure['row_start'],failure['row_stop']]),
        model_sha256=shared.digest(control/'infeasible_model.npz'),
        failed_batch=failure['batch_index'],row_start=failure['row_start'],row_stop=failure['row_stop'])
    shared.save(folder/'infeasibility_audit.json',proof)
    cp=tables.load(folder/'checkpoint.json')
    summary=dict(status='infeasible',feasible=False,campaign_protocol=PROTOCOL,
        dataset=task['dataset'],k=task['k'],batch_size=task['width'],shape=plan['shapes'][task['dataset']],
        completed_batches=cp.get('next_batch',0),partial_metrics_discarded=True,
        algorithm_runtime_until_failure_s=shared.RuntimeLedger(folder).elapsed(),
        infeasibility_audit_sha256=shared.digest(folder/'infeasibility_audit.json'),
        finished_at=time.strftime('%F %T'))
    shared.save(folder/'summary.json',summary)
    # Keep committed repairs and rollback state for a later recovery attempt.
    (folder/'report_metrics.json').unlink(missing_ok=True)
    (folder/'worker_error.json').unlink(missing_ok=True)
    shared.save(folder/'done.json',dict(terminal='infeasible',independently_confirmed=True))
    return True


def infeasible_valid(root,task,plan):
    if task['method']!='l1_socp':return False
    folder=root/'full'/task['id'];s=tables.load(folder/'summary.json')
    if s.get('status')!='infeasible':return False
    audit=folder/'infeasibility_audit.json';proof=tables.load(audit)
    model=root/'cases'/task['id']/'infeasible_model.npz'
    return bool(s.get('campaign_protocol')==PROTOCOL and s.get('shape')==plan['shapes'][task['dataset']]
        and s.get('k')==task['k'] and s.get('batch_size')==task['width'] and s.get('feasible') is False
        and s.get('partial_metrics_discarded') is True and proof.get('lp_status')==2
        and proof.get('independently_infeasible') is True and model.exists()
        and proof.get('model_sha256')==shared.digest(model)
        and s.get('infeasibility_audit_sha256')==shared.digest(audit)
        and not any(k in s for k in ('cell_changes','value_movement','f1','mae','mae_all_cells')))


def l1_timeout_valid(folder,plan):
    s=tables.load(folder/'summary.json')
    return (s.get('status')=='timeout' and s.get('campaign_protocol')==PROTOCOL
        and s.get('method')=='l1_socp' and s.get('case_time_limit_s')==plan['case_time_limit_s']
        and s.get('total_runtime_s',0)>=plan['case_time_limit_s']
        and s.get('partial_metrics_discarded') is True)


def mark_l1_timeout(root,task,plan,seconds):
    folder=root/'full'/task['id']
    cp=tables.load(folder/'checkpoint.json')
    summary=dict(status='timeout',campaign_protocol=PROTOCOL,method='l1_socp',
        dataset=task['dataset'],shape=plan['shapes'][task['dataset']],k=task['k'],
        batch_size=task['width'],case_time_limit_s=plan['case_time_limit_s'],
        total_runtime_s=seconds,timeout_reason='case_algorithm_limit',
        completed_batches=cp.get('next_batch',0),partial_metrics_discarded=True,
        finished_at=time.strftime('%F %T'))
    for p in folder.iterdir():
        if p.name in ('worker.log','process.json','worker.lock'):continue
        if p.is_dir():shutil.rmtree(p)
        else:p.unlink()
    shared.save(folder/'summary.json',summary)
    shared.save(folder/'done.json',dict(terminal='timeout',quality_metrics_reported=False))


def terminal(root,task,plan):
    return complete(root,task,plan) or infeasible_valid(root,task,plan) or (task['method']=='misocp' and mip.timeout_valid(root/'full'/task['id'],plan)) or (task['method']=='l1_socp' and l1_timeout_valid(root/'full'/task['id'],plan))


def worker(root,task):
    plan=plan_for(root);verify(root,plan)
    if task['method']=='misocp':
        # Process-local orchestration adapter: the same frozen numerical solver,
        # certificates, recovery, timing ledger and timeout handling as old runs.
        previous=(mip.plan_for,mip.verify,runs._solve_optimizer)
        try:
            mip.plan_for=plan_for;mip.verify=verify
            mip.worker(root,task,enforce_limits=True)
        finally:
            mip.plan_for,mip.verify,runs._solve_optimizer=previous
        return
    _,hard=resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS,(min(hard,plan['memory_limit_bytes']) if hard!=resource.RLIM_INFINITY else plan['memory_limit_bytes'],hard))
    folder=root/'full'/task['id'];folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runs.DEFAULT_CASES.update(shared.CASES)
        try:
            if task['method']=='l1_socp':upgrade_l1_checkpoint(root,task)
            with ExitStack() as readers:
                kwargs=dict(resume=True,metric_protocol=runs.VISIBLE_METRICS,recovery_sweeps=0,
                    row_limit=None,misocp_solver='SCIP',scip_nlp_ordering='default',readers=readers)
                if task['method']=='ours_carry':
                    with v4.use_v4():
                        result=runs._run_one(task['dataset'],task['method'],task['k'],task['width'],root/'full',
                            merge_previous_window=True,greedy_variant='priority_fast',**kwargs)
                    result.update(plan['ours'])
                else:
                    result=runs._run_one(task['dataset'],task['method'],task['k'],task['width'],root/'full',
                        merge_previous_window=True,greedy_variant='baseline',**kwargs)
            if result.get('status')!='complete' or not result.get('feasible'):
                if mark_infeasible(root,task,plan):return
                raise RuntimeError('full repair did not complete: '+str(result.get('status')))
            result['campaign_protocol']=PROTOCOL
            if task['method']=='l1_socp':result['l1_recovery_policy']='two-window; independent original batch/template budgets'
            shared.save(folder/'summary.json',result)
            shared.raw_movement.compute((folder,task['dataset']))
            if task['method']=='l1_socp':shared.audit(folder,task['dataset'])
            if not complete(root,task,plan):raise RuntimeError('completed result failed publication gate')
            shared.save(folder/'done.json',dict(terminal='complete',finished_at=time.strftime('%F %T')))
        except Exception:
            shared.save(folder/'worker_error.json',dict(error=traceback.format_exc(),updated_at=time.strftime('%F %T')))
            raise


def record(root,task,plan):
    name={'ours_carry':'Ours','l1_socp':'L1-SOCP','misocp':'MISOCP'}[task['method']]
    folder=root/'full'/task['id'];row=tables.record(folder,task['dataset'],task['k'],name,task['width'])
    if row['status']=='不可行' and not infeasible_valid(root,task,plan):
        row.update(status='结果需核查',time_min='',cell_changes='',movement='',f1='',mae='')
    if row['status']=='完成' and not complete(root,task,plan):
        row.update(status='审计中',time_min='',cell_changes='',movement='',f1='',mae='',feasible='')
    return row


def report(root,plan):
    rows=[record(root,t,plan) for t in plan['tasks']]
    lines=['| 数据集 | K | 方法 | 窗口大小/batchsize | 状态 | 进度 | 时间(min) | Cell | Movement | F1 | MAE |',
        '|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        pct='' if row['progress_pct']=='' else f"{row['progress_pct']:.1f}%"
        lines.append('| '+' | '.join([row['dataset'],f"{row['k']:g}",row['method'],str(row['window_or_batch']),row['status'],pct,*tables.metrics(row)])+' |')
    tables.atomic_write(root/'PROGRESS.md','\n'.join(lines)+'\n')


def coordinate(root,workers):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=plan_for(root);verify(root,plan)
        shared.save(root/'coordinator.json',dict(pid=os.getpid(),workers=workers,started_at=time.strftime('%F %T')))
        active={};pending=[]
        for t in plan['tasks']:
            if terminal(root,t,plan):continue
            if t['method']=='misocp' and mip.recover_case_limit_exit(root,t,plan):continue
            folder=root/'full'/t['id']
            if (folder/'worker_error.json').exists():
                if mark_infeasible(root,t,plan):continue
                raise RuntimeError('unresolved error: '+t['id'])
            p=tables.load(folder/'process.json')
            if p and shared.process_token(p['pid'])==p['start_token']:
                active[t['id']]=(t,p,None,shared.RuntimeLedger(folder))
            else:pending.append(t)
        pending.sort(key=queue_key)
        report(root,plan)
        while active or pending:
            changed=False
            for key,(t,p,child,ledger) in list(active.items()):
                alive=child.poll() is None if child else shared.process_token(p['pid'])==p['start_token']
                folder=root/'full'/key
                if alive:
                    if t['method'] in ('misocp','l1_socp') and ledger.elapsed()>=plan['case_time_limit_s']:
                        if shared.process_token(p['pid'])==p['start_token']:os.kill(p['pid'],signal.SIGTERM)
                        shared.save(folder/'limit_stop_requested.json',dict(seconds=ledger.elapsed()))
                    continue
                if (folder/'limit_stop_requested.json').exists():
                    if t['method']=='l1_socp':mark_l1_timeout(root,t,plan,ledger.elapsed())
                    else:mip.mark_timeout(root,t,plan,ledger.elapsed(),'case_algorithm_limit')
                if t['method']=='misocp':mip.recover_case_limit_exit(root,t,plan)
                if not terminal(root,t,plan) and not mark_infeasible(root,t,plan):
                    raise RuntimeError('worker needs diagnosis: '+key)
                del active[key];changed=True;print(time.strftime('%F %T'),'terminal',key,flush=True)
            resources=shared.resource_headroom(root)
            while pending and len(active)<workers and resources['admissible'] and resources['available_gib']>=96:
                usage=[(v[0],shared.process_rss_gib(v[1]['pid'])) for v in active.values()]
                if not has_launch_memory(pending[0],usage,resources['available_gib']):break
                verify(root,plan);t=pending.pop(0);folder=root/'full'/t['id'];folder.mkdir(parents=True,exist_ok=True)
                args=[sys.executable,'-u','-m',MODULE,'--results-dir',str(root),'--case',t['id']]
                with (folder/'worker.log').open('a') as log:
                    child=subprocess.Popen(args,env=dict(os.environ,**shared.THREADS),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                saved=dict(pid=child.pid,start_token=shared.process_token(child.pid),command=args,started_at=time.strftime('%F %T'))
                shared.save(folder/'process.json',saved)
                active[t['id']]=(t,saved,child,shared.RuntimeLedger(folder));changed=True
                print(time.strftime('%F %T'),'started',t['id'],child.pid,flush=True)
                resources=shared.resource_headroom(root)
            if changed:report(root,plan)
            shared.save(root/'state.json',dict(status='running',active=list(active),queued=[t['id'] for t in pending],
                completed=sum(complete(root,t,plan) for t in plan['tasks']),
                infeasible=sum(infeasible_valid(root,t,plan) for t in plan['tasks']),total=len(plan['tasks']),
                resources=resources,updated_at=time.strftime('%F %T')))
            if active or pending:time.sleep(60)
        report(root,plan);tables.write_reports(root.parent)
        shared.save(root/'DONE.json',dict(total=len(plan['tasks']),finished_at=time.strftime('%F %T')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=ROOT);parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--case');parser.add_argument('--report',action='store_true');args=parser.parse_args()
    root=args.results_dir.resolve();root.mkdir(parents=True,exist_ok=True);plan=plan_for(root)
    if args.case:worker(root,next(t for t in plan['tasks'] if t['id']==args.case))
    elif args.report:report(root,plan)
    else:coordinate(root,args.workers)


if __name__=='__main__':main()
