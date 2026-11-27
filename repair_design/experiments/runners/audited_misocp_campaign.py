"""Frozen, resumable full-data MISOCP campaign with independent publication gates."""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import signal
import resource
from datetime import datetime

from . import portable_baseline_runs as runs
from . import additional_datasets_campaign as additional
from . import native_misocp_campaign as legacy
from .misocp_redesign_probe import snapshot
from .priority_full_campaign import save,process_token,resource_headroom
from ..baselines import misocp_methods
from ..analysis import raw_movement,update_experiment_tables as tables
from ..analysis.audit_misocp_repairs import audit,digest,PROTOCOL as AUDIT_PROTOCOL

ROOT=runs.ROOT/'results/misocp_audited_runs'
MODULE='repair_design.experiments.runners.audited_misocp_campaign'
CASES={**runs.DEFAULT_CASES,**additional.CASES}
THREADS=additional.THREADS
PROTOCOL='audited_full_misocp_v1'
CASE_LIMIT_S=6000*60
MEMORY_LIMIT_BYTES=24*2**30
DEPENDENCIES=('numpy','scipy','cvxpy','clarabel','highspy','pyscipopt')
BACKENDS=('highs','highs_persistent','scip_indicator','scip_big_m')


class RuntimeLedger:
    """Incremental algorithm-time accounting, excluding archive/CSV/evaluation I/O."""
    def __init__(self,folder):
        self.folder=folder;self.inode=None;self.offset=0;self.total=0.;self.pending=None

    def elapsed(self):
        path=self.folder/'batches.jsonl'
        if path.exists():
            stat=path.stat()
            if stat.st_ino!=self.inode or stat.st_size<self.offset:
                self.inode=stat.st_ino;self.offset=0;self.total=0.;self.pending=None
            with path.open() as stream:
                stream.seek(self.offset)
                while True:
                    start=stream.tell();line=stream.readline()
                    if not line or not line.endswith('\n'):
                        self.offset=start;break
                    record=json.loads(line)
                    if 'solver_s' in record:
                        self.total+=record['solver_s']+record.get('setup_s',0.)-legacy.record_io(record)
                        self.pending=None
                    elif record.get('status')=='running':self.pending=record
            self.offset=min(self.offset,path.stat().st_size)
        interrupted=tables.load(self.folder/'interrupted_attempts.json') or []
        total=self.total+sum(r['solver_s']+r.get('setup_s',0.) for r in interrupted)
        if self.pending:
            began=datetime.strptime(self.pending['started_at'],'%Y-%m-%d %H:%M:%S').timestamp()
            total+=max(0,time.time()-began)+self.pending.get('setup_s',0.)
        return total


def tasks(backend='highs_persistent',*,all_batch_sizes=False,batch_sizes=None):
    return [dict(id=legacy.tag(ds,k,w),dataset=ds,k=k,width=w,backend=backend)
            for ds in CASES for k in (0.,.2) for w in (batch_sizes if batch_sizes is not None else ((16,100) if all_batch_sizes or ds in ('swat','wadi') else (16,)))]


def source_files():
    return [Path(__file__),Path(runs.__file__),Path(legacy.exclude_repro_io.__code__.co_filename),
            runs.ROOT/'experiments/baselines/solvers.py',Path(audit.__code__.co_filename),Path(raw_movement.__file__)]


def create_plan(root,workers,backend='highs_persistent',*,all_batch_sizes=False,batch_sizes=None):
    frozen=root/'solver.py'
    if not frozen.exists():
        shutil.copyfile(misocp_methods.__file__,frozen)
        shutil.copyfile(Path(misocp_methods.__file__).with_name('ipopt_amd.opt'),root/'ipopt_amd.opt')
    return dict(protocol=PROTOCOL,tasks=tasks(backend,all_batch_sizes=all_batch_sizes,batch_sizes=batch_sizes),batch_sizes=batch_sizes,all_batch_sizes=all_batch_sizes,backend=backend,workers=workers,solver_sha256=digest(frozen),
        frozen_solver=str(frozen),stage2='fixed_stage1_support; retain certified L0 incumbent on numerical failure',
        source={str(p):digest(p) for p in source_files()},
        inputs={str(p):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
                for folder in CASES.values() for p in (folder/'dirty.csv',folder/'clean.csv',folder/'constraints.json')},
        shapes={ds:[tables.ROWS[ds],tables.COLUMNS[ds]] for ds in CASES},
        threads_per_solver=1,time_limit_s=None,case_time_limit_s=CASE_LIMIT_S,change_threshold_absolute=1e-6,
        memory_limit_bytes=MEMORY_LIMIT_BYTES,
        dependency_versions={name:version(name) for name in DEPENDENCIES},
        rms_tolerance=1e-5,domain_tolerance=1e-6,budget='independent original batch/template; two-window recovery',
        numerical_policy='project exact inactive cells; certify raw RMS/domain after each phase',
        publication='all 14 complete, every committed solve L0 proven, independent archive/metric/batch/global audit')


def verify(root,plan):
    if plan.get('backend') not in BACKENDS or plan['tasks']!=tasks(plan['backend'],all_batch_sizes=plan.get('all_batch_sizes',False),batch_sizes=plan.get('batch_sizes')):
        raise ValueError('all experiments must use one identical backend policy')
    if digest(root/'solver.py')!=plan['solver_sha256']:raise ValueError('frozen solver modified')
    if {name:version(name) for name in DEPENDENCIES}!=plan['dependency_versions']:
        raise ValueError('frozen solver dependencies changed')
    for name,value in plan['source'].items():
        if digest(Path(name))!=value:raise ValueError('shared source modified: '+name)
    for name,value in plan['inputs'].items():
        stat=Path(name).stat()
        if dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=value:raise ValueError('frozen input modified: '+name)


def load_solver(root,plan):
    name='repair_design.experiments.baselines._audited_'+plan['solver_sha256'][:12]
    spec=importlib.util.spec_from_file_location(name,root/'solver.py')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def complete(folder,plan):
    summary=tables.load(folder/'summary.json');check=tables.load(folder/'independent_audit.json')
    task=next((t for t in plan['tasks'] if t['id']==folder.name),None)
    if task is None:return False
    return bool(summary.get('status')=='complete' and summary.get('feasible') is True
        and summary.get('shape')==plan['shapes'][task['dataset']]
        and summary.get('k')==task['k'] and summary.get('batch_size')==task['width']
        and summary.get('backend')==plan['backend']
        and summary.get('total_runtime_s',float('inf'))<=plan['case_time_limit_s']
        and summary.get('misocp_protocol')==PROTOCOL and summary.get('solver_sha256')==plan['solver_sha256']
        and summary.get('all_committed_l0_proven') is True and summary.get('lexicographic_optimal_reported') is False
        and check.get('protocol')==AUDIT_PROTOCOL and check.get('passed') is True
        and check.get('summary_sha256')==digest(folder/'summary.json')
        and raw_movement.cached(folder) is not None)


def worker(root,task,enforce_limits=False):
    plan=tables.load(root/'plan.json');verify(root,plan);solver=load_solver(root,plan)
    if enforce_limits:
        _,hard=resource.getrlimit(resource.RLIMIT_AS)
        soft=plan['memory_limit_bytes'] if hard==resource.RLIM_INFINITY else min(hard,plan['memory_limit_bytes'])
        resource.setrlimit(resource.RLIMIT_AS,(soft,hard))
    folder=root/'full'/task['id'];folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(folder/'audited_config.json',dict(protocol=PROTOCOL,solver_sha256=plan['solver_sha256'],task=task))
        runs.DEFAULT_CASES.update(CASES)
        control=root/'cases'/task['id'];control.mkdir(parents=True,exist_ok=True)
        budget=RuntimeLedger(folder)
        def optimize(problem,method,backend,ordering,progress=None):
            if method!='misocp':raise ValueError('MISOCP adapter only')
            start=time.perf_counter();snapshot(problem,control/'last_model.npz');serialization=time.perf_counter()-start
            remaining=plan['case_time_limit_s']-max(0,budget.elapsed()-serialization)
            if remaining<=0:
                save(control/'budget_exceeded.json',dict(limit_s=plan['case_time_limit_s'],elapsed_s=budget.elapsed(),updated_at=time.strftime('%F %T')))
                return None,'case_time_limit',dict(l0_optimal_proven=False,native_fixture_io_s=serialization)
            values,status,details=solver.solve(problem,backend=task['backend'],progress=progress,time_limit=remaining)
            details.update(native_fixture_io_s=serialization,lexicographic_optimal_reported=False)
            if values is None:return None,status,details
            check=solver.certificate(problem,values);details['externally_feasible']=check['feasible']
            if not check['feasible']:return None,'raw_certification_failed',details
            if not details.get('l0_optimal_proven'):return None,'l0_optimality_not_proven',details
            return values,status,details
        runs._solve_optimizer=optimize
        try:
            result=runs.run_one(task['dataset'],'misocp',task['k'],task['width'],root/'full',
                merge_previous_window=True,misocp_solver=task['backend'],scip_nlp_ordering='default')
            if result.get('status')!='complete' or not result.get('feasible'):
                raise RuntimeError('incomplete/nonfeasible solve; official results not published')
            result=legacy.exclude_repro_io(folder,result)
            records=[json.loads(line) for line in (folder/'batches.jsonl').read_text().splitlines()]
            committed=[r for r in records if r.get('complete') is True]
            if len(committed)!=result['batch_count'] or not all(r.get('l0_optimal_proven') for r in committed):
                raise ValueError('missing committed integer optimality certificates')
            result.update(misocp_protocol=PROTOCOL,solver_sha256=plan['solver_sha256'],
                backend=task['backend'],native_implementation=solver.VERSION,
                case_time_limit_s=plan['case_time_limit_s'],
                memory_limit_bytes=plan['memory_limit_bytes'],solver_threads=1,
                lexicographic_optimal_reported=False,all_committed_l0_proven=True,
                stage2_support_policy='fixed_stage1_support',
                stage2_incumbent_retained_batches=sum(r.get('stage2_status','').startswith('incumbent_retained') for r in committed),
                optimality_scope='L0 conditional on preceding halo per solved block; fixed-support L1 only',
                metric_support_protocol=raw_movement.SUPPORT_PROTOCOL)
            save(folder/'summary.json',result)
            raw_movement.compute((folder,task['dataset']))
            audit(folder,task['dataset'])
            if not complete(folder,plan):raise ValueError('full completion gate rejected result')
            (control/'last_model.npz').unlink(missing_ok=True)
            save(folder/'done.json',dict(completed_at=time.strftime('%F %T'),independent_audit_passed=True))
        except Exception:
            save(folder/'worker_error.json',dict(error=traceback.format_exc(),updated_at=time.strftime('%F %T')))
            raise


def report(root,plan):
    lines=['# MISOCP全量审计运行','',f'更新：{time.strftime("%F %T")}','',
        '| 数据集 | K | batch | 状态 | 进度 | 时间(min) | Cell | Movement | F1 | MAE |',
        '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    rows=[]
    for task in plan['tasks']:
        folder=root/'full'/task['id'];row=tables.record(folder,task['dataset'],task['k'],'MISOCP',task['width'])
        if complete(folder,plan):row['status']='完成'
        elif (folder/'summary.json').exists() and row['status']=='完成':
            row.update(status='审计中',time_min='',cell_changes='',movement='',f1='',mae='')
        if (folder/'done.json').exists() and not complete(folder,plan):row['status']='审计不一致'
        rows.append(row);values=tables.metrics(row)
        pct='' if row['progress_pct']=='' else f"{row['progress_pct']:.1f}%"
        lines.append('| '+' | '.join([task['dataset'],f"{task['k']:g}",str(task['width']),row['status'],pct,*values])+' |')
    tables.atomic_write(root/'PROGRESS.md','\n'.join(lines)+'\n')
    output=io.StringIO();writer=csv.DictWriter(output,fieldnames=tables.FIELDS);writer.writeheader();writer.writerows(rows)
    tables.atomic_write(root/'results.csv',output.getvalue())
    return rows


def publish(root,plan):
    verify(root,plan)
    if not all(complete(root/'full'/t['id'],plan) for t in plan['tasks']):return False
    entries=[]
    for task in plan['tasks']:
        folder=root/'full'/task['id']
        entries.append(dict(dataset=task['dataset'],k=task['k'],batch_size=task['width'],
            directory=str(folder.relative_to(runs.ROOT/'results')),
            summary_sha256=digest(folder/'summary.json'),audit_sha256=digest(folder/'independent_audit.json')))
    manifest=dict(protocol=PROTOCOL,solver_sha256=plan['solver_sha256'],backend=plan['backend'],entries=entries,inputs=plan['inputs'],case_time_limit_s=plan['case_time_limit_s'],
                  published_at=time.strftime('%F %T'),stage2='fixed_support',l0_proven=True)
    save(root/'READY.json',manifest)
    # Publication is an all-or-nothing manifest, consumed by the report generator.
    save(runs.ROOT/'results/misocp_publication.json',manifest)
    tables.write_reports(runs.ROOT/'results')
    save(root/'DONE.json',dict(completed=14,total=14,published=True,finished_at=time.strftime('%F %T')))
    return True


def coordinate(root,workers,backend='highs_persistent'):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        existing=tables.load(root/'plan.json')
        plan=existing or create_plan(root,workers,backend)
        if plan['workers']!=workers or plan['backend']!=backend:raise ValueError('worker/backend configuration changed')
        save(root/'plan.json',plan);verify(root,plan)
        save(root/'coordinator.json',dict(pid=os.getpid(),started_at=time.strftime('%F %T')))
        active={};pending=[];ledgers={}
        for task in plan['tasks']:
            folder=root/'full'/task['id']
            if complete(folder,plan) or (folder/'worker_error.json').exists() or (root/'full/failures'/(task['id']+'.json')).exists():continue
            saved=tables.load(folder/'process.json')
            if saved and process_token(saved['pid'])==saved['start_token']:
                active[task['id']]=(task,saved,None);ledgers[task['id']]=RuntimeLedger(folder)
            else:pending.append(task)
        pending.sort(key=lambda t:(tables.ROWS[t['dataset']]*tables.COLUMNS[t['dataset']],t['width'],t['k']))
        report(root,plan)
        while pending or active:
            changed=False
            for name,(task,saved,child) in list(active.items()):
                alive=child.poll() is None if child else process_token(saved['pid'])==saved['start_token']
                if alive:
                    elapsed=ledgers[name].elapsed()
                    if elapsed<plan['case_time_limit_s']:continue
                    save(root/'cases'/name/'budget_exceeded.json',dict(limit_s=plan['case_time_limit_s'],elapsed_s=elapsed,updated_at=time.strftime('%F %T')))
                    if process_token(saved['pid'])==saved['start_token']:os.kill(saved['pid'],signal.SIGTERM)
                    print(time.strftime('%F %T'),'6000-minute case limit',name,flush=True)
                    continue
                del active[name];changed=True
                folder=root/'full'/name
                if not complete(folder,plan) and not (folder/'worker_error.json').exists():
                    save(folder/'worker_error.json',dict(error='worker exited without audited full result',updated_at=time.strftime('%F %T')))
                print(time.strftime('%F %T'),'finished',name,'passed=',complete(folder,plan),flush=True)
            resources=resource_headroom(root)
            slots=min(workers,max(0,int((resources['available_gib']-96)//16))) if resources['admissible'] else 0
            if resources['load_1m']>=resources['affinity_cpus']-6:slots=0
            while pending and len(active)<slots:
                verify(root,plan);task=pending.pop(0);folder=root/'full'/task['id'];folder.mkdir(parents=True,exist_ok=True)
                command=[sys.executable,'-u','-m',MODULE,'--results-dir',str(root),'--case',task['id']]
                with (folder/'worker.log').open('a') as log:
                    child=subprocess.Popen(command,env=dict(os.environ,**THREADS),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                saved=dict(pid=child.pid,start_token=process_token(child.pid),command=command,started_at=time.strftime('%F %T'))
                save(folder/'process.json',saved);active[task['id']]=(task,saved,child);changed=True
                ledgers[task['id']]=RuntimeLedger(folder)
                print(time.strftime('%F %T'),'started',task['id'],'pid=',child.pid,flush=True)
            if changed:report(root,plan)
            save(root/'state.json',dict(status='running',active=list(active),queued=[t['id'] for t in pending],
                resources=resources,updated_at=time.strftime('%F %T')))
            if pending or active:time.sleep(10)
        rows=report(root,plan);published=publish(root,plan)
        save(root/'state.json',dict(status='published' if published else 'needs_diagnosis',active=[],queued=[],
            completed=sum(complete(root/'full'/t['id'],plan) for t in plan['tasks']),updated_at=time.strftime('%F %T')))


def portfolio_report(root,plans):
    lines=['# MISOCP统一方案比较','',f'更新：{time.strftime("%F %T")}','',
           '| 统一方案 | 已审计完成/14 | 运行 | 未开始 | 失败 | 完整组算法分钟 |',
           '|---|---:|---:|---:|---:|---:|']
    for backend,plan in plans.items():
        folder=root/'candidates'/backend;rows=report(folder,plan)
        finished=sum(complete(folder/'full'/t['id'],plan) for t in plan['tasks'])
        running=sum(r['status'] in ('进行中','准备/运行中','审计中') for r in rows)
        queued=sum(r['status']=='排队' for r in rows)
        failed=sum(r['status'] in ('失败已终止','异常待核查','审计不一致') for r in rows)
        duration=sum(r['time_min'] for r in rows if r['status']=='完成')
        lines.append(f'| {backend} | {finished} | {running} | {queued} | {failed} | {duration:.2f} |')
    tables.atomic_write(root/'PROGRESS.md','\n'.join(lines)+'\n')


def process_rss_gib(pid):
    try:
        resident=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])
        return resident*os.sysconf('SC_PAGE_SIZE')/2**30
    except (FileNotFoundError,ProcessLookupError):return 0.


def stop_portfolio_worker(folder,saved,reason):
    if (folder/'stopped.json').exists():
        if process_token(saved['pid'])==saved['start_token']:os.kill(saved['pid'],signal.SIGTERM)
        return
    checkpoint=tables.load(folder/'checkpoint.json');elapsed=RuntimeLedger(folder).elapsed()
    summary=tables.load(folder/'summary.json');width=int(folder.name.rsplit('_B',1)[1])
    ds=folder.name.split('_misocp_',1)[0]
    save(folder/'stopped.json',dict(reason=reason,completed_batches=checkpoint.get('next_batch',0),
         total_batches=math.ceil(tables.ROWS[ds]/width),recorded_algorithm_lower_bound_s=elapsed,
         elapsed_wall_s=max(0,time.time()-datetime.strptime(saved['started_at'],'%F %T').timestamp()),
         stopped_at=time.strftime('%F %T')))
    if process_token(saved['pid'])==saved['start_token']:os.kill(saved['pid'],signal.SIGTERM)


def portfolio(root,workers):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'portfolio.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plans={}
        for backend in BACKENDS:
            folder=root/'candidates'/backend;folder.mkdir(parents=True,exist_ok=True)
            plan=tables.load(folder/'plan.json') or create_plan(folder,1,backend)
            save(folder/'plan.json',plan);verify(folder,plan);plans[backend]=plan
        save(root/'portfolio_plan.json',dict(backends=list(BACKENDS),workers=workers,
            memory_limit_bytes=MEMORY_LIMIT_BYTES,case_time_limit_s=CASE_LIMIT_S,
            selection='one complete audited 14-case backend; lowest total algorithm time among eligible whole candidates'))
        save(root/'portfolio_coordinator.json',dict(pid=os.getpid(),started_at=time.strftime('%F %T')))
        pending=[];active={};rejected=set()
        for backend,plan in plans.items():
            folder=root/'candidates'/backend
            if (folder/'REJECTED.json').exists():rejected.add(backend);continue
            for task in plan['tasks']:
                directory=folder/'full'/task['id']
                if complete(directory,plan):continue
                if (directory/'worker_error.json').exists() or (folder/'full/failures'/(task['id']+'.json')).exists():
                    rejected.add(backend);break
                saved=tables.load(directory/'process.json')
                key=backend+'/'+task['id']
                if saved and process_token(saved['pid'])==saved['start_token']:
                    active[key]=(backend,task,saved,None,RuntimeLedger(directory))
                else:pending.append((backend,task))
        pending=[item for item in pending if item[0] not in rejected]
        pending.sort(key=lambda item:(tables.ROWS[item[1]['dataset']]*tables.COLUMNS[item[1]['dataset']],
                                      item[1]['width'],item[1]['k'],list(BACKENDS).index(item[0])))
        portfolio_report(root,plans)
        while True:
            changed=False
            for key,(backend,task,saved,child,ledger) in list(active.items()):
                folder=root/'candidates'/backend;directory=folder/'full'/task['id']
                alive=child.poll() is None if child else process_token(saved['pid'])==saved['start_token']
                if alive:
                    elapsed=ledger.elapsed()
                    if elapsed>=CASE_LIMIT_S:
                        save(folder/'cases'/task['id']/'budget_exceeded.json',dict(limit_s=CASE_LIMIT_S,elapsed_s=elapsed))
                        stop_portfolio_worker(directory,saved,'6000-minute complete-case algorithm limit')
                        rejected.add(backend);changed=True
                    continue
                del active[key];changed=True
                if not complete(directory,plans[backend]):
                    rejected.add(backend)
                    if not (directory/'worker_error.json').exists():save(directory/'worker_error.json',dict(error='worker exited without audited full result'))
                print(time.strftime('%F %T'),'finished',key,'passed=',complete(directory,plans[backend]),flush=True)
            for backend in rejected:
                path=root/'candidates'/backend/'REJECTED.json'
                if not path.exists():save(path,dict(reason='a required complete case failed or exceeded resources',updated_at=time.strftime('%F %T')))
            pending=[item for item in pending if item[0] not in rejected]
            for key,(backend,task,saved,child,ledger) in list(active.items()):
                if backend in rejected:
                    stop_portfolio_worker(root/'candidates'/backend/'full'/task['id'],saved,'uniform candidate rejected')
            eligible=[b for b,p in plans.items() if b not in rejected and all(complete(root/'candidates'/b/'full'/t['id'],p) for t in p['tasks'])]
            if eligible:
                chosen=min(eligible,key=lambda b:sum(tables.load(root/'candidates'/b/'full'/t['id']/'summary.json')['total_runtime_s'] for t in plans[b]['tasks']))
                if publish(root/'candidates'/chosen,plans[chosen]):
                    for key,(backend,task,saved,child,ledger) in active.items():
                        stop_portfolio_worker(root/'candidates'/backend/'full'/task['id'],saved,'another uniform 14-case candidate published')
                    portfolio_report(root,plans)
                    save(root/'DONE.json',dict(chosen_backend=chosen,completed=14,total=14,published=True,finished_at=time.strftime('%F %T')))
                    save(root/'portfolio_state.json',dict(status='published',chosen_backend=chosen,active=[],queued=[]))
                    return
            resources=resource_headroom(root)
            while pending and len(active)<workers and resources['admissible']:
                rss=sum(process_rss_gib(saved['pid']) for _,_,saved,_,_ in active.values())
                reserved=(len(active)+1)*MEMORY_LIMIT_BYTES/2**30
                if resources['available_gib']+rss-reserved<64 or resources['load_1m']>=resources['affinity_cpus']-6:break
                index=next((i for i,(b,t) in enumerate(pending) if sum(a[0]==b for a in active.values())<2),None)
                if index is None:break
                backend,task=pending.pop(index);folder=root/'candidates'/backend;verify(folder,plans[backend])
                directory=folder/'full'/task['id'];directory.mkdir(parents=True,exist_ok=True)
                command=[sys.executable,'-u','-m',MODULE,'--results-dir',str(folder),'--case',task['id']]
                with (directory/'worker.log').open('a') as log:
                    child=subprocess.Popen(command,env=dict(os.environ,**THREADS),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                saved=dict(pid=child.pid,start_token=process_token(child.pid),command=command,started_at=time.strftime('%F %T'))
                save(directory/'process.json',saved);key=backend+'/'+task['id']
                active[key]=(backend,task,saved,child,RuntimeLedger(directory));changed=True
                print(time.strftime('%F %T'),'started',key,'pid=',child.pid,flush=True)
                resources=resource_headroom(root)
            if changed:portfolio_report(root,plans)
            save(root/'portfolio_state.json',dict(status='running',active=list(active),queued=[b+'/'+t['id'] for b,t in pending],
                rejected=sorted(rejected),resources=resources,updated_at=time.strftime('%F %T')))
            if not pending and not active:break
            time.sleep(10)
        portfolio_report(root,plans)
        save(root/'portfolio_state.json',dict(status='needs_diagnosis',active=[],queued=[],rejected=sorted(rejected),updated_at=time.strftime('%F %T')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=6);parser.add_argument('--case');parser.add_argument('--report',action='store_true')
    parser.add_argument('--backend',choices=BACKENDS,default='highs_persistent')
    parser.add_argument('--portfolio',action='store_true')
    parser.add_argument('--validate-first',action='store_true')
    args=parser.parse_args();root=args.results_dir.resolve()
    if args.case:
        task=next(t for t in tables.load(root/'plan.json')['tasks'] if t['id']==args.case);worker(root,task,enforce_limits=True)
    elif args.portfolio:
        if args.validate_first:
            root.mkdir(parents=True,exist_ok=True)
            checks=[
                    'repair_design.experiments.analysis.test_audited_misocp_campaign.AuditedCampaignTests.test_short_real_data_pipeline',
                    'repair_design.experiments.analysis.test_audited_misocp_campaign.AuditedCampaignTests.test_all_full_size_master_initializations',
                    'repair_design.experiments.analysis.test_audited_misocp_campaign.AuditedCampaignTests.test_portfolio_selects_one_whole_completed_backend_on_resume',
                    'repair_design.experiments.analysis.test_audited_misocp_campaign.AuditedCampaignTests.test_portfolio_does_not_publish_thirteen_complete_cases',
                    'repair_design.experiments.analysis.test_audited_misocp_campaign.AuditedCampaignTests.test_algorithm_budget_counts_each_record_once_and_excludes_archive_io',
                    'repair_design.experiments.analysis.test_misocp_methods',
                    'repair_design.experiments.analysis.test_audit_misocp_repairs',
                    'repair_design.experiments.analysis.test_experiment_tables',
                    'repair_design.experiments.analysis.test_raw_movement']
            with (root/'preflight.log').open('w') as log:
                result=subprocess.run([sys.executable,'-u','-m','unittest',*checks],stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                save(root/'PREFLIGHT_FAILED.json',dict(returncode=result.returncode,updated_at=time.strftime('%F %T')))
                raise RuntimeError('preflight failed; no full experiment launched')
            save(root/'PREFLIGHT_PASSED.json',dict(source_sha256=digest(Path(misocp_methods.__file__)),checks=checks,checked_at=time.strftime('%F %T')))
        portfolio(root,args.workers)
    elif args.report:report(root,tables.load(root/'plan.json'))
    else:coordinate(root,args.workers,args.backend)


if __name__=='__main__':main()
