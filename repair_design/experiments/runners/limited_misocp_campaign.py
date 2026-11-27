"""One uniform limited MISOCP policy; feasible incumbents do not need L0 proofs."""
import argparse
from contextlib import ExitStack
import csv
import fcntl
import io
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

from . import audited_misocp_campaign as shared

ROOT=shared.runs.ROOT/'results/misocp_limited_runs'
MODULE='repair_design.experiments.runners.limited_misocp_campaign'
PROTOCOL='direct_misocp_full_v2'
MIP_LIMIT_S=None


def plan_for(root):
    plan=shared.tables.load(root/'plan.json')
    if plan:return plan
    plan=shared.create_plan(root,12,'scip_big_m',batch_sizes=[16,64,100])
    plan.update(protocol=PROTOCOL,mip_time_limit_s=MIP_LIMIT_S,
        mip_memory_limit_mb=16384.,policy='Direct RMS MISOCP; no per-batch time cap; remaining case budget only; no external seed, bound propagation, support cuts, or K=0 linearization; fixed-support L1',
        publication='all planned cases terminal; complete cases independently audited; timeout cases have no quality metrics')
    plan['source'][str(Path(__file__))]=shared.digest(Path(__file__))
    shared.save(root/'plan.json',plan)
    return plan


def verify(root,plan):
    shared.verify(root,plan)
    if plan['protocol']!=PROTOCOL or plan['mip_time_limit_s']!=MIP_LIMIT_S or plan.get('batch_sizes')!=[16,64,100]:
        raise ValueError('inconsistent limited MISOCP policy')


def complete(folder,plan):
    s=shared.tables.load(folder/'summary.json');a=shared.tables.load(folder/'independent_audit.json')
    t=next((t for t in plan['tasks'] if t['id']==folder.name),None)
    return bool(t and s.get('status')=='complete' and s.get('feasible') is True
        and s.get('shape')==plan['shapes'][t['dataset']] and s.get('k')==t['k'] and s.get('batch_size')==t['width']
        and s.get('misocp_protocol')==PROTOCOL and s.get('solver_sha256')==plan['solver_sha256']
        and s.get('all_committed_feasible') is True and s.get('lexicographic_optimal_reported') is False
        and s.get('total_runtime_s',math.inf)<=plan['case_time_limit_s']
        and a.get('protocol')==shared.AUDIT_PROTOCOL and a.get('passed') is True
        and a.get('summary_sha256')==shared.digest(folder/'summary.json')
        and shared.raw_movement.cached(folder) is not None)


def timeout_valid(folder,plan):
    s=shared.tables.load(folder/'summary.json')
    t=next((t for t in plan['tasks'] if t['id']==folder.name),None)
    return bool(t and s.get('status')=='timeout' and s.get('misocp_protocol')==PROTOCOL
        and s.get('solver_sha256')==plan['solver_sha256'] and s.get('shape')==plan['shapes'][t['dataset']]
        and s.get('k')==t['k'] and s.get('batch_size')==t['width'] and s.get('partial_metrics_discarded') is True
        and s.get('timeout_reason') in ('case_algorithm_limit','no_feasible_incumbent_at_solver_limit')
        and not any(key in s for key in ('cell_changes','value_movement','f1','mae')))


def terminal(folder,plan):
    return complete(folder,plan) or timeout_valid(folder,plan)


def mark_timeout(root,task,plan,seconds,reason):
    folder=root/'full'/task['id'];folder.mkdir(parents=True,exist_ok=True)
    cp=shared.tables.load(folder/'checkpoint.json')
    summary=dict(status='timeout',misocp_protocol=PROTOCOL,backend=plan['backend'],
        solver_sha256=plan['solver_sha256'],dataset=task['dataset'],shape=plan['shapes'][task['dataset']],
        k=task['k'],batch_size=task['width'],total_runtime_s=seconds,timeout_reason=reason,
        completed_batches=cp.get('next_batch',0),partial_metrics_discarded=True,
        mip_time_limit_s=plan['mip_time_limit_s'],case_time_limit_s=plan['case_time_limit_s'],
        finished_at=time.strftime('%F %T'))
    for p in folder.iterdir():
        if p.name in ('worker.log','process.json','worker.lock'):continue
        if p.is_dir():shutil.rmtree(p)
        else:p.unlink()
    shared.save(folder/'summary.json',summary)
    shared.save(folder/'done.json',dict(terminal='timeout',quality_metrics_reported=False))


def limit_exit(record):
    if isinstance(record,dict):
        if record.get('stage1_status') in ('timelimit','memlimit') or record.get('status') in ('case_time_limit','two_window_case_time_limit'):return True
        return any(limit_exit(v) for v in record.values())
    if isinstance(record,list):return any(limit_exit(v) for v in record)
    return False


def recover_case_limit_exit(root,task,plan):
    """Recognize the known wrapper exit from workers started before this fix."""
    folder=root/'full'/task['id']
    error=shared.tables.load(folder/'worker_error.json')
    failure=shared.tables.load(folder/'failure.json')
    if ('non-limit unsuccessful exit requires diagnosis: two_window_case_time_limit' not in error.get('error','')
        or failure.get('status')!='two_window_case_time_limit'):return False
    saved=shared.tables.load(folder/'process.json')
    if saved and shared.process_token(saved['pid'])==saved['start_token']:return False
    elapsed=shared.RuntimeLedger(folder).elapsed()
    if elapsed<plan['case_time_limit_s']:return False
    shared.save(root/'cases'/task['id']/'limit_diagnosis.json',dict(failure=failure,wrapper_error=error))
    mark_timeout(root,task,plan,elapsed,'case_algorithm_limit')
    return True


def worker(root,task,enforce_limits=False):
    plan=plan_for(root);verify(root,plan);solver=shared.load_solver(root,plan)
    if enforce_limits:
        _,hard=resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS,(min(hard,plan['memory_limit_bytes']) if hard!=resource.RLIM_INFINITY else plan['memory_limit_bytes'],hard))
    folder=root/'full'/task['id'];folder.mkdir(parents=True,exist_ok=True)
    control=root/'cases'/task['id'];control.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=shared.RuntimeLedger(folder);shared.runs.DEFAULT_CASES.update(shared.CASES)
        def optimize(problem,method,backend,ordering,progress=None):
            if method!='misocp':raise ValueError('limited MISOCP adapter only')
            start=time.perf_counter();shared.snapshot(problem,control/'last_model.npz');serialization=time.perf_counter()-start
            remaining=plan['case_time_limit_s']-max(0.,ledger.elapsed()-serialization)
            if remaining<=0:return None,'case_time_limit',dict(native_fixture_io_s=serialization)
            values,status,details=solver.solve_limited(problem,time_limit=remaining,
                memory_limit_mb=plan['mip_memory_limit_mb'],progress=progress)
            details.update(native_fixture_io_s=serialization,lexicographic_optimal_reported=False)
            if values is not None:
                details['externally_feasible']=solver.certificate(problem,values)['feasible']
                if not details['externally_feasible']:raise RuntimeError('uncertified limited MISOCP incumbent')
            return values,status,details
        shared.runs._solve_optimizer=optimize
        try:
            with ExitStack() as readers:
                result=shared.runs._run_one(task['dataset'],'misocp',task['k'],task['width'],root/'full',
                    resume=True,merge_previous_window=True,metric_protocol=shared.runs.VISIBLE_METRICS,
                    recovery_sweeps=0,row_limit=None,greedy_variant='baseline',misocp_solver=plan['backend'],
                    scip_nlp_ordering='amd',readers=readers)
            if result.get('status')!='complete' or not result.get('feasible'):
                if limit_exit(result):
                    shared.save(control/'limit_diagnosis.json',result)
                    mark_timeout(root,task,plan,ledger.elapsed(),'case_algorithm_limit' if ledger.elapsed()>=plan['case_time_limit_s'] else 'no_feasible_incumbent_at_solver_limit')
                    return
                raise RuntimeError('non-limit unsuccessful exit requires diagnosis: '+str(result.get('status')))
            result=shared.legacy.exclude_repro_io(folder,result)
            records=[json.loads(line) for line in (folder/'batches.jsonl').read_text().splitlines()]
            committed=[r for r in records if r.get('complete')]
            if len(committed)!=result['batch_count'] or not all(r.get('externally_feasible') for r in committed):
                raise ValueError('missing committed feasible blocks')
            gaps=[r.get('incumbent_gap') for r in committed if isinstance(r.get('incumbent_gap'),(int,float))]
            result.update(misocp_protocol=PROTOCOL,solver_sha256=plan['solver_sha256'],backend=plan['backend'],
                all_committed_feasible=True,all_committed_l0_proven=all(r.get('l0_optimal_proven') for r in committed),
                l0_proven_batches=sum(bool(r.get('l0_optimal_proven')) for r in committed),
                limited_feasible_batches=sum(not r.get('l0_optimal_proven') for r in committed),
                maximum_incumbent_gap=max(gaps) if gaps else (0. if all(r.get('l0_optimal_proven') for r in committed) else None),lexicographic_optimal_reported=False,
                mip_time_limit_s=plan['mip_time_limit_s'],case_time_limit_s=plan['case_time_limit_s'],
                stage2_support_policy='fixed_stage1_support',solver_threads=1,
                optimality_scope='Only blocks with l0_optimal_proven are certified L0 optimal; other incumbents are feasible only',
                metric_support_protocol=shared.raw_movement.SUPPORT_PROTOCOL)
            if result['total_runtime_s']>plan['case_time_limit_s']:
                mark_timeout(root,task,plan,result['total_runtime_s'],'case_algorithm_limit');return
            shared.save(folder/'summary.json',result);shared.raw_movement.compute((folder,task['dataset']))
            shared.audit(folder,task['dataset'])
            if not complete(folder,plan):raise ValueError('limited MISOCP full-data audit rejected result')
            (control/'last_model.npz').unlink(missing_ok=True)
            shared.save(folder/'done.json',dict(terminal='complete',independent_audit_passed=True))
        except Exception:
            shared.save(folder/'worker_error.json',dict(error=traceback.format_exc(),updated_at=time.strftime('%F %T')))
            raise


def report(root,plan):
    rows=[];lines=['# Limited MISOCP','',f'更新：{time.strftime("%F %T")}','',
        '| 数据集 | K | batch | 状态 | 进度 | 时间(min) | Cell | Movement | F1 | MAE |','|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for t in plan['tasks']:
        folder=root/'full'/t['id'];row=shared.tables.record(folder,t['dataset'],t['k'],'MISOCP',t['width'])
        if row['status']=='完成' and not complete(folder,plan):row.update(status='审计中',time_min='',cell_changes='',movement='',f1='',mae='')
        rows.append(row);pct='' if row['progress_pct']=='' else f"{row['progress_pct']:.1f}%"
        lines.append('| '+' | '.join([t['dataset'],f"{t['k']:g}",str(t['width']),row['status'],pct,*shared.tables.metrics(row)])+' |')
    shared.tables.atomic_write(root/'PROGRESS.md','\n'.join(lines)+'\n')
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=shared.tables.FIELDS);writer.writeheader();writer.writerows(rows)
    shared.tables.atomic_write(root/'results.csv',stream.getvalue());return rows


def publish(root,plan):
    verify(root,plan)
    if not all(terminal(root/'full'/t['id'],plan) for t in plan['tasks']):return False
    entries=[]
    for t in plan['tasks']:
        folder=root/'full'/t['id'];entries.append(dict(dataset=t['dataset'],k=t['k'],batch_size=t['width'],
            directory=str(folder.relative_to(shared.runs.ROOT/'results')),summary_sha256=shared.digest(folder/'summary.json'),
            audit_sha256=shared.digest(folder/'independent_audit.json') if complete(folder,plan) else None))
    manifest=dict(protocol=PROTOCOL,backend=plan['backend'],solver_sha256=plan['solver_sha256'],entries=entries,
        inputs=plan['inputs'],case_time_limit_s=plan['case_time_limit_s'],mip_time_limit_s=plan['mip_time_limit_s'],
        published_at=time.strftime('%F %T'),stage2='fixed_support',l0_proven=False,
        all_batch_sizes=plan.get('all_batch_sizes',False),batch_sizes=plan.get('batch_sizes'))
    shared.save(root/'READY.json',manifest);shared.save(shared.runs.ROOT/'results/misocp_publication.json',manifest)
    shared.tables.write_reports(shared.runs.ROOT/'results')
    shared.save(root/'DONE.json',dict(total=len(plan['tasks']),published=True,finished_at=time.strftime('%F %T')));return True


def coordinate(root,workers):
    root.mkdir(exist_ok=True,parents=True)
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plan=plan_for(root);verify(root,plan)
        shared.save(root/'coordinator.json',dict(pid=os.getpid(),started_at=time.strftime('%F %T')))
        active={};pending=[]
        for t in plan['tasks']:
            folder=root/'full'/t['id']
            if terminal(folder,plan) or recover_case_limit_exit(root,t,plan):continue
            if (folder/'worker_error.json').exists():raise RuntimeError('unresolved error: '+t['id'])
            saved=shared.tables.load(folder/'process.json')
            if saved and shared.process_token(saved['pid'])==saved['start_token']:
                active[t['id']]=(t,saved,None,shared.RuntimeLedger(folder))
            else:pending.append(t)
        pending.sort(key=lambda t:(shared.tables.ROWS[t['dataset']]*shared.tables.COLUMNS[t['dataset']],t['width'],t['k']))
        report(root,plan)
        while active or pending:
            changed=False
            for key,(task,saved,child,ledger) in list(active.items()):
                alive=child.poll() is None if child else shared.process_token(saved['pid'])==saved['start_token']
                if alive:
                    if ledger.elapsed()>=plan['case_time_limit_s']:
                        if shared.process_token(saved['pid'])==saved['start_token']:os.kill(saved['pid'],signal.SIGTERM)
                        shared.save(root/'full'/key/'limit_stop_requested.json',dict(seconds=ledger.elapsed()))
                    continue
                folder=root/'full'/key
                if (folder/'limit_stop_requested.json').exists():mark_timeout(root,task,plan,ledger.elapsed(),'case_algorithm_limit')
                recover_case_limit_exit(root,task,plan)
                if not terminal(folder,plan):raise RuntimeError('worker exited without valid terminal outcome: '+key)
                del active[key];changed=True;print(time.strftime('%F %T'),'terminal',key,flush=True)
            resources=shared.resource_headroom(root)
            while pending and len(active)<workers and resources['admissible']:
                rss=sum(shared.process_rss_gib(v[1]['pid']) for v in active.values())
                if resources['available_gib']+rss-(len(active)+1)*plan['memory_limit_bytes']/2**30<64:break
                t=pending.pop(0);verify(root,plan);folder=root/'full'/t['id'];folder.mkdir(exist_ok=True,parents=True)
                command=[sys.executable,'-u','-m',MODULE,'--results-dir',str(root),'--case',t['id']]
                with (folder/'worker.log').open('a') as log:child=subprocess.Popen(command,env=dict(os.environ,**shared.THREADS),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                saved=dict(pid=child.pid,start_token=shared.process_token(child.pid),command=command,started_at=time.strftime('%F %T'))
                shared.save(folder/'process.json',saved);active[t['id']]=(t,saved,child,shared.RuntimeLedger(folder));changed=True
                print(time.strftime('%F %T'),'started',t['id'],'pid',child.pid,flush=True);resources=shared.resource_headroom(root)
            if changed:report(root,plan)
            shared.save(root/'state.json',dict(status='running',active=list(active),queued=[t['id'] for t in pending],resources=resources,updated_at=time.strftime('%F %T')))
            if active or pending:time.sleep(60)
        report(root,plan)
        if not publish(root,plan):raise RuntimeError('terminal publication gate not satisfied')
        shared.save(root/'state.json',dict(status='published',active=[],queued=[]))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=12);parser.add_argument('--case');parser.add_argument('--report',action='store_true')
    args=parser.parse_args();root=args.results_dir.resolve();root.mkdir(exist_ok=True,parents=True);plan=plan_for(root)
    if args.case:worker(root,next(t for t in plan['tasks'] if t['id']==args.case),enforce_limits=True)
    elif args.report:report(root,plan)
    else:coordinate(root,args.workers)


if __name__=='__main__':main()
