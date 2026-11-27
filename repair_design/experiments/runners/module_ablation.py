"""Independent default-off module ablations; report only to results/ablation.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import v4_campaign as v4
from ..analysis import raw_movement

runs = v4.runs
ROOT = runs.ROOT/'results/module_ablation'
SWITCHES = ('without_joint_selection', 'without_readjustment', 'without_budget_carryover')
VARIANTS = {'Full': {}, 'wo_joint_selection': {SWITCHES[0]: True},
            'wo_readjustment': {SWITCHES[1]: True}, 'wo_budget_carryover': {SWITCHES[2]: True},
            'frozen_selection': {'freeze_candidate_evaluations': True}}
MARKER = '## 算法模块消融'
LABELS = dict(Full='Full', wo_joint_selection='w/o Joint Selection',
              wo_readjustment='w/o Readjustment', wo_budget_carryover='w/o Budget Carryover',
              frozen_selection='w/o Candidate Refresh')


def audit_windows(directory, case, independent=False):
    """Recompute all owned instances and raw metrics from the committed archive."""
    summary=json.loads((directory/'summary.json').read_text())
    k=summary['k']; width=summary['window_size']
    output=directory/'audit_repaired.npy'
    runs.export_committed_repairs(directory,output)
    x=np.load(output);output.unlink();n,_=x.shape
    group_rms=[];window_rms=[]
    for template in case['templates']:
        lag=max(int(term['lag']) for term in template['terms'])
        activity=np.full(n-lag,float(template.get('constant',0.)))
        for term in template['terms']:
            shift=int(term['lag'])
            activity+=float(term['coefficient'])*x[lag-shift:n-shift,int(term['column_index'])]
        violation=np.maximum(np.maximum(template['lower']-activity,activity-template['upper']),0.)
        energy=(violation/(template['upper']-template['lower']))**2
        group_rms.append(float(np.sqrt(energy.mean())))
        owner=np.arange(lag,n)//width
        sums=np.bincount(owner,weights=energy);counts=np.bincount(owner)
        window_rms.append(float(np.sqrt(np.max(sums/counts))))
    bounds=case['evaluation']['variable_bounds_original_units']
    domain_error=max(float(np.max(np.asarray(bounds['lower'])-x)),
                     float(np.max(x-np.asarray(bounds['upper']))),0.)
    dirty=pd.read_csv(case['dirty_path'],nrows=n).to_numpy(dtype=float)
    clean=pd.read_csv(case['clean_path'],nrows=n).to_numpy(dtype=float)
    changed=np.abs(x-dirty)>1e-6;truth=np.abs(dirty-clean)>1e-9
    tp=int(np.count_nonzero(changed&truth));fp=int(np.count_nonzero(changed&~truth))
    fn=int(np.count_nonzero(~changed&truth));denom=2*tp+fp+fn
    metric=dict(cell_changes_raw=int(changed.sum()),movement_raw=float(np.abs(x-dirty).sum()),
                f1_plain_raw=2*tp/denom if denom else 1.,mae=float(np.abs(x-clean).mean()))
    passed=max(group_rms)<=k+runs.RMS_CERT_TOL and domain_error<=1e-6
    if independent:passed=passed and max(window_rms)<=k+runs.RMS_CERT_TOL
    return dict(passed=bool(passed),max_global_rms=max(group_rms),
                max_independent_window_rms=max(window_rms),template_rms=group_rms,
                domain_violation=domain_error,metrics=metric)


def execute(task):
    # Keep the initial AEP four-case interface and directories reusable.
    if len(task)==3:
        name,flags,root=task;dataset,k,width,limit='aep',.2,256,None
    else:
        name,flags,root,dataset,k,width,limit=task[:7]
    root=Path(root)/name;root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').exists():return json.loads((root/'result.json').read_text())
    source=Path(task[7]) if len(task)>7 else runs.ROOT/'dataset/output'/raw_movement.FOLDERS[dataset]
    case=runs._load_case(source);runs.DEFAULT_CASES[dataset]=source
    context=json.loads((source/'constraints.json').read_text()).get('ablation_context',{}) if len(task)>7 else {}
    config=dict(variant=name,switches={key:bool(flags.get(key,False)) for key in SWITCHES},
                dataset=dataset,k=k,window=width,density=context.get('density',.05),
                seed=context.get('seed',0),corruption=context.get('pattern','mixed3'),
                method=v4.CONFIG,threads=1,change_threshold_absolute=1e-6,
                inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (source/'dirty.csv',source/'clean.csv',source/'constraints.json')})
    if flags.get('freeze_candidate_evaluations'):
        config['switches']['freeze_candidate_evaluations']=True
    if context:config['context']=context
    if limit is not None:config['row_limit']=limit
    identity=root/'config.json'
    if identity.exists() and json.loads(identity.read_text())!=config:
        raise ValueError('Ablation configuration changed; use a new result directory')
    identity.write_text(json.dumps(config,indent=2)+'\n')
    with v4.use_v4():
        summary=runs.run_one(dataset,'ours_carry',k,width,root,row_limit=limit,
            merge_previous_window=True,greedy_variant='priority_fast',**flags)
    directory=root/f'{dataset}_ours_carry_K{k:g}_B{width}'
    if summary.get('status')!='complete':
        raise RuntimeError(f'{root}: {summary.get("status")}')
    audit=audit_windows(directory,case,flags.get('without_budget_carryover',False))
    windows=[json.loads(line) for line in (directory/'batches.jsonl').read_text().splitlines()]
    windows=[r for r in windows if 'solver_s' in r]
    fallback_windows=sum(bool(r.get('fallback_called') or r.get('merge_attempted')) for r in windows)
    calls=sum(r.get('fallback_diagnostics',{}).get('solver_calls',1)
              for r in windows if r.get('fallback_called'))
    calls+=sum(r.get('merge_diagnostics',{}).get('solver_calls',1)
               for r in windows if r.get('merge_attempted'))
    result=dict(variant=name,**audit['metrics'],dataset=dataset,k=k,window=width,shape=summary['shape'],
        total_runtime_s=summary['total_runtime_s'],windows=len(windows),
        greedy_success_windows=len(windows)-fallback_windows,
        greedy_success_rate=(len(windows)-fallback_windows)/len(windows),
        fallback_windows=fallback_windows,fallback_calls=calls,
        fallback_runtime_s=sum(r.get('fallback_runtime_s',0.)+r.get('merge_solver_s',0.) for r in windows),
        audit=audit,context=context,recovery_sweeps=sum(r.get('greedy_diagnostics',{}).get('recovery_sweeps',0) for r in windows))
    if flags.get('freeze_candidate_evaluations'):
        result['frozen_candidate_evaluations']=sum(r.get('greedy_diagnostics',{}).get('frozen_candidate_evaluations',0) for r in windows)
        result['frozen_max_evaluations_per_cell']=max(r.get('greedy_diagnostics',{}).get('frozen_max_evaluations_per_cell',0) for r in windows)
        result['coordinate_evaluations']=sum(r.get('greedy_diagnostics',{}).get('coordinate_evaluations',0) for r in windows)
    if name=='Full' and dataset=='aep' and k==.2 and width==256 and limit is None and not context:
        old=runs.ROOT/'results/additional_datasets_runs/full/aep_ours_carry_K0.2_B256'
        identical=True
        for path in (directory/'repair_chunks').glob('*.npz'):
            with np.load(path) as new,np.load(old/'repair_chunks'/path.name) as prior:
                identical &= np.array_equal(new['values'],prior['values'])
        result['identical_to_frozen_full_archive']=bool(identical)
    if not audit['passed']:raise RuntimeError(f'{root}: independent budget audit failed')
    temporary=root/'result.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n')
    temporary.replace(root/'result.json')
    return result


def joint_tasks(root):
    tasks=[]
    for dataset,limit in (('aep',None),('exchange_rate',None),('psm',8192)):
        for k in (0.,.2,.4):
            for width in (64,256):
                if dataset=='aep' and k==.2 and width==256:continue  # Reuse the first pair.
                folder=root/'joint_selection'/f'{dataset}_K{k:g}_W{width}'
                for name in ('Full','wo_joint_selection'):
                    tasks.append((name,VARIANTS[name],folder,dataset,k,width,limit))
    return tasks


def _load_pair(folder, comparator='wo_joint_selection'):
    paths=[folder/name/'result.json' for name in ('Full',comparator)]
    return [json.loads(p.read_text()) for p in paths] if all(p.exists() for p in paths) else None


def _summary_lines(groups):
    lines=['| 验证范围 | 完成 | Full Cell胜/平/负 | Cell变化中位数 | Movement变化中位数 | 时间比中位数 | 贪心成功率Full/消融 | 预算 |',
           '|---|---:|---|---:|---:|---:|---:|---|']
    for name,(pairs,planned) in groups.items():
        if not pairs:
            lines.append(f'| {name} | 0/{planned} | — | — | — | — | — | 待完成 |');continue
        less=sum(a['cell_changes_raw']<b['cell_changes_raw'] for a,b in pairs)
        equal=sum(a['cell_changes_raw']==b['cell_changes_raw'] for a,b in pairs)
        def change(key):
            values=[100*(a[key]-b[key])/b[key] if abs(b[key])>1e-6 else 0. for a,b in pairs]
            return float(np.median(values))
        ratio=float(np.median([a['total_runtime_s']/b['total_runtime_s'] for a,b in pairs]))
        rates=[sum(pair[i]['greedy_success_windows'] for pair in pairs)/sum(pair[i]['windows'] for pair in pairs) for i in (0,1)]
        passed=all(r['audit']['passed'] for pair in pairs for r in pair)
        lines.append(f"| {name} | {len(pairs)}/{planned} | {less}/{equal}/{len(pairs)-less-equal} | {change('cell_changes_raw'):+.2f}% | {change('movement_raw'):+.2f}% | {ratio:.2f} | {rates[0]:.1%} / {rates[1]:.1%} | {'均通过' if passed else '未通过'} |")
    return lines


def paper_rows(root, paper_only=False):
    plan=raw_movement.tables.load(root/'paper_sets.json')
    if not plan:
        plan=dict(settings=[dict(dataset='aep',label='AEP',shape=[19735,28],folder=str(root.resolve()))])
    names=[('Full','Full'),('frozen_selection','w/o Joint Selection'),
           ('wo_readjustment','w/o Readjustment'),('wo_budget_carryover','w/o Budget Carryover')]
    rows=[]
    for setting in plan['settings']:
        if paper_only and not setting.get('include_in_paper',True):continue
        folder=Path(setting['folder'])
        for variant,label in names:
            p=folder/variant/'result.json'
            base=dict(dataset=setting['dataset'],dataset_label=setting['label'],shape=setting['shape'],label=label,variant=variant)
            if not p.exists():
                rows.append(dict(base,status='pending'));continue
            r=json.loads(p.read_text())
            assert r['shape']==setting['shape'],(setting,variant,'shape mismatch')
            cfg=json.loads((folder/variant/'config.json').read_text())
            assert cfg['k']==.2 and cfg['window']==256
            assert r['audit']['passed']
            mae=r.get('mae',r.get('audit',{}).get('metrics',{}).get('mae'))
            if mae is None:mae=json.loads(next((folder/variant).glob('*/summary.json')).read_text())['mae_all_cells']
            rows.append(dict(r,**base,status='complete',mae=mae,source_directory=str(folder/variant)))
    return rows


def ablation_section(root):
    """Compact main ablations and grouped validation; no individual-case grids."""
    lines=[MARKER,'','### 模块消融：K=0.2，W=256','',
        '| 数据集 | Variant | Edits↓ | Movement↓ | Time/min↓ | Fallback次数↓ | F1↑ | MAE↓ |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    previous=None
    for r in paper_rows(root):
        shape=r['shape'];dataset=f"{r['dataset_label']}（{shape[0]:,}×{shape[1]}）" if r['dataset']!=previous else ''
        previous=r['dataset']
        if r['status']!='complete':values=['—']*6
        else:
            values=[f"{r['cell_changes_raw']:,}",f"{r['movement_raw']:,.2f}",f"{r['total_runtime_s']/60:.2f}",str(r['fallback_calls']),f"{r['f1_plain_raw']:.4f}",f"{r['mae']:.6f}"]
        lines.append('| '+' | '.join([dataset,r['label'],*values])+' |')
    lines += ['', 'Joint Selection消融采用候选评估冻结，保留实时重调；不等同于前期代理first-valid实验。Fallback为SOCP调用次数，零次写0，缺失结果写—。SWaT/WADI为固定首1024行片段，Full也采用该片段，不能与主表全量数字混用。','']
    frozen_plan=raw_movement.tables.load(root/'frozen_plan.json')
    if frozen_plan:
        groups={}
        for setting in frozen_plan['settings']:
            entry=groups.setdefault(setting['group'],[[],0]);entry[1]+=1
            pair=_load_pair(Path(setting['folder']),'frozen_selection')
            if pair:entry[0].append(pair)
        lines+=['','### 冻结候选评估：Full / w/o Candidate Refresh','',
            '每窗以初始状态和初始权重评估候选，gain/delta至多计算一次；计算可延迟到首次遇到该候选。实时约束、候选池、shortlist、重调频率与回退均保留，Lazy上界也使用同一快照。','']
        lines+=_summary_lines(groups)
    # Keep prior proxy experiments as a short exploratory record, not the primary ablation.
    proxy={name:[[],0] for name in ('aep','exchange_rate','psm','swat','wadi')}
    for dataset in ('aep','exchange_rate','psm'):
        for k in (0.,.2,.4):
            for w in (64,256):
                folder=root if dataset=='aep' and k==.2 and w==256 else root/'joint_selection'/f'{dataset}_K{k:g}_W{w}'
                proxy[dataset][1]+=1;pair=_load_pair(folder)
                if pair:proxy[dataset][0].append(pair)
    for setting in raw_movement.tables.load(root/'extended_plan.json').get('settings',[]):
        entry=proxy[setting['dataset']];entry[1]+=1
        pair=_load_pair(root/'extended_joint'/setting['id'])
        if pair:entry[0].append(pair)
    lines+=['','### 前期代理排序探索（first-valid；不是冻结评估）','']
    lines+=_summary_lines(proxy)
    lines+=['','负变化及时间比<1有利于Full。统计为设置内配对比较，不是独立重复计时。PSM仅前8192行；SWaT/WADI为开头和中部各1024行，不能外推为全量结果。','',
        '原始逐组数值、输入哈希和日志只保存在module_ablation的JSON及修复档案中，不展开到本文档。新AEP注错沿用冻结模板、尺度及跨案例统一变量域。关闭Carryover会收紧局部可行域。','']
    return '\n'.join(lines)


def report(root):
    path=root.parent/'ablation.md'
    prior=path.read_text() if path.exists() else '# 消融实验\n'
    prior=prior.split(MARKER)[0].rstrip().replace('# 参数敏感性：AEP', '# 消融与参数敏感性实验', 1)
    raw_movement.tables.atomic_write(path,prior+'\n\n'+ablation_section(root)+'\n')
    legacy=root/'RESULTS.md'
    if legacy.exists():legacy.unlink()

def prepare_extended(root):
    """Predeclare all settings; reinject only, never refit frozen templates."""
    from copy import deepcopy
    from ...dataset.util.reference_constraint_protocol import inject_errors
    plan_path=root/'extended_plan.json'
    if plan_path.exists():return json.loads(plan_path.read_text())
    inputs=root/'inputs';inputs.mkdir(exist_ok=True)
    settings=[]
    source=runs.ROOT/'dataset/output'/raw_movement.FOLDERS['aep']
    base=runs._extract_case_sections(source/'constraints.json')
    clean_frame=pd.read_csv(source/'clean.csv');clean=clean_frame.to_numpy(float)
    scale=np.asarray(base['normalization']['scale']);loc=np.asarray(base['normalization']['location'])
    z=(clean-loc)/scale
    recipes=[('mixed3',seed,density) for seed in range(1,6) for density in (.05,.20)]
    recipes += [(pattern,seed,.05) for pattern in ('noise','replacement','segment') for seed in (1,2)]
    documents=[]
    lower=np.asarray(base['evaluation_conventions']['variable_bounds_original_units']['lower'])
    upper=np.asarray(base['evaluation_conventions']['variable_bounds_original_units']['upper'])
    for pattern,seed,density in recipes:
        tag=f'aep_{pattern}_d{density:g}_s{seed}';folder=inputs/tag;folder.mkdir(exist_ok=True)
        dirty_z,mask,_=inject_errors(z,seed,density,pattern,replacement_reference=z)
        dirty=dirty_z*scale+loc
        lower=np.minimum(lower,dirty.min(0)-scale);upper=np.maximum(upper,dirty.max(0)+scale)
        pd.DataFrame(dirty,columns=clean_frame.columns).to_csv(folder/'dirty.csv',index=False,float_format='%.17g')
        if not (folder/'clean.csv').exists():(folder/'clean.csv').symlink_to((source/'clean.csv').resolve())
        context=dict(dataset='aep',pattern=pattern,seed=seed,density=density,scope='full',
                     injected_cells=int(mask.sum()),frozen_constraints=str(source/'constraints.json'))
        doc=deepcopy(base);doc['ablation_context']=context;documents.append((folder,doc))
        group=f'AEP mixed3 {density:.0%}，seed1–5' if pattern=='mixed3' else f'AEP {pattern} 5%，seed1–2'
        for w in (64,256):
            settings.append(dict(id=f'{tag}_W{w}',group=group,dataset='aep',k=.2,window=w,
                source=str(folder.resolve()),label=f'AEP {pattern} {density:.0%} s{seed} K0.2 W{w}'))
    for folder,doc in documents:
        doc['evaluation_conventions']['variable_bounds_original_units']=dict(lower=lower.tolist(),upper=upper.tolist())
        (folder/'constraints.json').write_text(json.dumps(doc,indent=2)+'\n')
    for dataset,total in (('swat',495000),('wadi',1209601)):
        source=runs.ROOT/'dataset/output'/raw_movement.FOLDERS[dataset]
        base=runs._extract_case_sections(source/'constraints.json')
        for start in (0,(total//2//256)*256):
            tag=f'{dataset}_r{start}_n1024';folder=inputs/tag;folder.mkdir(exist_ok=True)
            for name in ('dirty','clean'):
                frame=pd.read_csv(source/f'{name}.csv',skiprows=range(1,start+1),nrows=1024)
                frame.to_csv(folder/f'{name}.csv',index=False,float_format='%.17g')
            doc=deepcopy(base);doc['shape']['rows']=1024
            for template in doc['constraint_templates']:template['applies_to_rows']['stop_exclusive']=1024
            doc['ablation_context']=dict(dataset=dataset,seed=0,density=.05,pattern='mixed3',
                scope='fixed_slice',row_start=start,rows=1024,frozen_constraints=str(source/'constraints.json'))
            (folder/'constraints.json').write_text(json.dumps(doc,indent=2)+'\n')
            for k in (0.,.2):
                for w in (64,256):
                    settings.append(dict(id=f'{tag}_K{k:g}_W{w}',group=f'{dataset.upper()} 两段各1024行，seed0',
                        dataset=dataset,k=k,window=w,source=str(folder.resolve()),
                        label=f'{dataset.upper()} r{start} K{k:g} W{w}'))
    assert len(settings)==48
    plan=dict(settings=settings,protocol='joint_selection_robustness_v1',paired_settings=48,
              created_at=time.strftime('%F %T'),planned_before_results=True)
    plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    return plan


def extended_tasks(root):
    plan=prepare_extended(root)
    return [(name,VARIANTS[name],root/'extended_joint'/setting['id'],setting['dataset'],
             setting['k'],setting['window'],None,setting['source'])
            for setting in plan['settings'] for name in ('Full','wo_joint_selection')]

def frozen_tasks(root):
    settings=[]
    for k in (.2,0.,.4):
        for w in (256,64):
            folder=root if k==.2 and w==256 else root/'joint_selection'/f'aep_K{k:g}_W{w}'
            settings.append(dict(group=f'AEP初测，W{w}',folder=str(folder.resolve()),dataset='aep',k=k,window=w,limit=None))
    plan=raw_movement.tables.load(root/'extended_plan.json')
    for old in plan['settings']:
        if old['dataset']=='aep':
            context=json.loads((Path(old['source'])/'constraints.json').read_text())['ablation_context']
            if context['pattern']!='mixed3' or context['seed'] not in (1,2):continue
            group=f"AEP mixed3 {context['density']:.0%}，seed1–2，W{old['window']}"
        else:
            if old['k']!=.2:continue
            group=f"{old['dataset'].upper()}两段1024行，K0.2"
        settings.append(dict(group=group,folder=str((root/'extended_joint'/old['id']).resolve()),
            dataset=old['dataset'],k=old['k'],window=old['window'],limit=None,source=old['source']))
    for dataset,limit in (('exchange_rate',None),('psm',8192)):
        for k in (0.,.2):
            settings.append(dict(group=f'{dataset}初测，W256',folder=str((root/'joint_selection'/f'{dataset}_K{k:g}_W256').resolve()),
                dataset=dataset,k=k,window=256,limit=limit))
    assert len(settings)==26
    saved=dict(settings=settings,paired_settings=26,protocol='frozen_candidate_snapshot_v1',
        definition='Initial-window expressions/values/weights for candidate gains/deltas, lazy first-touch calculation once per cell; readjustment and candidate pools remain live.')
    p=root/'frozen_plan.json'
    if p.exists():
        assert json.loads(p.read_text())['settings']==settings
    else:p.write_text(json.dumps(saved,indent=2)+'\n')
    tasks=[]
    for setting in settings:
        task=('frozen_selection',VARIANTS['frozen_selection'],Path(setting['folder']),setting['dataset'],setting['k'],setting['window'],setting['limit'])
        if 'source' in setting:task=(*task,setting['source'])
        tasks.append(task)
    return tasks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=2,choices=(1,2,3,4))
    parser.add_argument('--joint-grid',action='store_true')
    parser.add_argument('--extended-joint',action='store_true')
    parser.add_argument('--frozen-study',action='store_true')
    parser.add_argument('--pilot-only',action='store_true')
    parser.add_argument('--variants',nargs='+',choices=tuple(VARIANTS),default=list(VARIANTS))
    for flag in SWITCHES:parser.add_argument('--'+flag.replace('_','-'),action='store_true')
    args=parser.parse_args();root=args.results_dir;root.mkdir(parents=True,exist_ok=True)
    flags={key:getattr(args,key) for key in SWITCHES}
    if args.frozen_study:
        tasks=frozen_tasks(root)
        if args.pilot_only:tasks=tasks[:2]
    elif args.extended_joint:
        tasks=extended_tasks(root)
    elif args.joint_grid:
        tasks=joint_tasks(root)
    elif any(flags.values()):
        tasks=[('custom_'+'_'.join(str(int(flags[k])) for k in SWITCHES),flags,root)]
    else:tasks=[(name,VARIANTS[name],root) for name in args.variants]
    if args.joint_grid:
        plan=dict(tasks=[dict(variant=t[0],dataset=t[3],k=t[4],window=t[5],row_limit=t[6]) for t in tasks],
                  workers=args.workers,paired_settings=18,reused_pairs=1)
        (root/'joint_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    report(root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(execute,t):t for t in tasks}
        for future in as_completed(futures):
            task=futures[future]
            try:
                r=future.result()
                print(time.strftime('%F %T'),str(task[2]),r['variant'],'complete',flush=True)
            except Exception as e:
                print(time.strftime('%F %T'),'ERROR',str(task),repr(e),flush=True)
                raise
            finally:report(root)
    report(root)


if __name__=='__main__':main()
