"""Refresh the single Ours/baseline report; only full feasible runs get metrics."""
import argparse
import csv
import io
import hashlib
import json
import math
from pathlib import Path
import re
import time

DEFAULT_ROOT = Path(__file__).resolve().parents[2]/'results'
ROWS = {'swat':495000,'wadi':1209601,'aep':19735,'exchange_rate':7588,'psm':132481}
COLUMNS = {'swat':51,'wadi':123,'aep':28,'exchange_rate':8,'psm':25}
LEGACY_DATASETS = ('swat','wadi')
DATASET_PAPERS = {
    'swat': ('SWaT', 'Mathur & Tippenhauer, CySWater 2016', 'SWaT: a water treatment testbed for research and training on ICS security', 'https://tippenhauer.de/publication/mathur-16-swat/'),
    'wadi': ('WADI', 'Ahmed et al., CySWATER 2017', 'WADI: a water distribution testbed for research in the design of secure cyber physical systems', 'https://doi.org/10.1145/3055366.3055375'),
    'aep': ('AEP', 'Candanedo et al., Energy and Buildings 2017', 'Data driven prediction models of energy use of appliances in a low-energy house', 'https://doi.org/10.1016/j.enbuild.2017.01.083'),
    'exchange_rate': ('exchange_rate', 'Lai et al., SIGIR 2018', 'Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks', 'https://arxiv.org/abs/1703.07015'),
    'psm': ('PSM_train', 'Abdulaal et al., KDD 2021', 'Practical Approach to Asynchronous Multivariate Time Series Anomaly Detection and Localization', 'https://doi.org/10.1145/3447548.3467174'),
}
FIELDS = ['dataset','k','method','window_or_batch','status','progress_pct',
          'time_min','cell_changes','movement','f1','mae','feasible',
          'elapsed_wall_min','recorded_algorithm_lower_bound_min',
          'l0_proven_batches','limited_feasible_batches','mip_gap_max']


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def record(directory,dataset,k,method,size):
    row=dict.fromkeys(FIELDS,'')
    row.update(dataset=dataset,k=k,method=method,window_or_batch=size,status='排队')
    if load(directory.parent/'failures'/f'{directory.name}.json'):
        row['status']='失败已终止'
        return row
    stopped=load(directory/'stopped.json')
    if stopped:
        row.update(status='已停止',progress_pct=100*stopped['completed_batches']/stopped['total_batches'],
            elapsed_wall_min=stopped['elapsed_wall_s']/60,
            recorded_algorithm_lower_bound_min=stopped['recorded_algorithm_lower_bound_s']/60)
        return row
    summary=load(directory/'summary.json')
    if summary:
        if method=='L1-SOCP' and (summary.get('status')=='timeout' or (summary.get('status')=='complete' and summary.get('total_runtime_s',0)>6000*60)):
            row.update(status='超时',time_min=6000.,progress_pct=100*summary.get('completed_batches',0)/math.ceil(ROWS[dataset]/size))
            return row
        if summary.get('status')=='infeasible' and summary.get('campaign_protocol')=='k04_and_l1_small_batches_v1':
            row.update(status='不可行',progress_pct=100*summary.get('completed_batches',0)/math.ceil(ROWS[dataset]/size),feasible=False)
            return row
        if summary.get('status')=='timeout' and summary.get('misocp_protocol') in ('limited_misocp_full_v1','direct_misocp_full_v1','direct_misocp_full_v2'):
            row.update(status='超时',time_min=summary['total_runtime_s']/60,
                progress_pct=100*summary.get('completed_batches',0)/math.ceil(ROWS[dataset]/size))
            return row
        valid=(summary.get('status')=='complete' and summary.get('feasible') is True
            and summary.get('shape')==[ROWS[dataset],COLUMNS[dataset]]
            and summary.get('metric_protocol')=='constraint_visible_v1'
            and summary.get('certification_protocol')=='rms_1e-5_v1')
        if method=='Ours':
            valid=valid and summary.get('method_version')=='V4' and summary.get('weight_floor')==1e-6
        if method=='MISOCP（原生SCIP）':
            valid=valid and summary.get('native_timing_protocol')=='native_repro_io_excluded_v1'
        row['status']='完成' if valid else '结果需核查'
        if valid:
            from .raw_movement import cached
            report=cached(directory)
            all_mae=summary.get('mae_all_cells','')
            if all_mae=='':
                aggregate=load(directory/'checkpoint.json').get('aggregate',{})
                if aggregate.get('n_values')==ROWS[dataset]*COLUMNS[dataset]:
                    all_mae=aggregate['mae_sum']/aggregate['n_values']
            row.update(progress_pct=100,time_min=summary['total_runtime_s']/60,
                cell_changes=report['cell_changes_raw'] if report else '',movement=report['movement_raw'] if report else '',
                f1=report['f1_plain_raw'] if report else '',mae=all_mae,feasible=True)
            if method=='MISOCP':
                row.update(l0_proven_batches=summary.get('l0_proven_batches',''),
                    limited_feasible_batches=summary.get('limited_feasible_batches',''),
                    mip_gap_max=summary.get('maximum_incumbent_gap',''))
        return row
    checkpoint=load(directory/'checkpoint.json')
    if checkpoint:
        row.update(status='进行中',progress_pct=100*checkpoint['next_batch']/math.ceil(ROWS[dataset]/size))
    elif any((directory/f).exists() for f in ('preparation.json','batches.jsonl','campaign_config.json')):
        row['status']='准备/运行中'
    if (directory/'failure.json').exists() or (directory/'worker_error.json').exists():
        row['status']='异常待核查'
    return row


def published_misocp(root):
    manifest=load(root/'misocp_publication.json')
    if not manifest:return None
    limited=manifest.get('protocol') in ('limited_misocp_full_v1','direct_misocp_full_v1','direct_misocp_full_v2')
    expected_mip_limit=None if manifest.get('protocol')=='direct_misocp_full_v2' else 60.
    if manifest.get('protocol') in ('direct_misocp_full_v1','direct_misocp_full_v2') and manifest.get('batch_sizes')!=[16,64,100]:
        raise ValueError('direct MISOCP publication requires batch sizes 16, 64, 100')
    if not limited and manifest.get('protocol')!='audited_full_misocp_v1':raise ValueError('unknown MISOCP publication protocol')
    if limited and (manifest.get('backend')!='scip_big_m' or ('mip_time_limit_s' not in manifest or manifest['mip_time_limit_s']!=expected_mip_limit)):
        raise ValueError('limited MISOCP does not use the uniform solver policy')
    if manifest.get('case_time_limit_s')!=6000*60:raise ValueError('MISOCP publication uses different case budget')
    if manifest.get('backend') not in ('highs','highs_persistent','scip_indicator','scip_big_m'):
        raise ValueError('MISOCP publication lacks one uniform backend')
    if len(manifest.get('inputs',{}))!=15:raise ValueError('MISOCP publication lacks frozen inputs')
    expected={(ds,k,w) for ds in ROWS for k in (0.,.2)
              for w in (manifest['batch_sizes'] if manifest.get('batch_sizes') is not None else ((16,100) if manifest.get('all_batch_sizes',False) or ds in LEGACY_DATASETS else (16,)))}
    entries=manifest.get('entries',[])
    if len(entries)!=len(expected):raise ValueError('MISOCP publication is incomplete')
    for name,identity in manifest.get('inputs',{}).items():
        stat=Path(name).stat()
        if dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=identity:
            raise ValueError('published MISOCP input changed: '+name)
    result={}
    for entry in entries:
        key=(entry['dataset'],entry['k'],entry['batch_size'])
        if key not in expected or key in result:raise ValueError('unexpected/duplicate MISOCP publication row')
        folder=(root/entry['directory']).resolve()
        if not folder.is_relative_to(root.resolve()):raise ValueError('MISOCP result outside results directory')
        if hashlib.sha256((folder.parent.parent/'solver.py').read_bytes()).hexdigest()!=manifest['solver_sha256']:
            raise ValueError('published MISOCP solver modified')
        if hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest()!=entry['summary_sha256']:
            raise ValueError('published MISOCP summary modified')
        summary=load(folder/'summary.json');ds,k,width=key;shape=[ROWS[ds],COLUMNS[ds]]
        if limited and summary.get('status')=='timeout':
            valid=(summary.get('misocp_protocol')==manifest['protocol'] and summary.get('backend')==manifest['backend']
                and summary.get('solver_sha256')==manifest['solver_sha256'] and summary.get('shape')==shape
                and 'mip_time_limit_s' in summary and summary['mip_time_limit_s']==expected_mip_limit
                and summary.get('k')==k and summary.get('batch_size')==width
                and summary.get('partial_metrics_discarded') is True and entry.get('audit_sha256') is None
                and summary.get('timeout_reason') in ('case_algorithm_limit','no_feasible_incumbent_at_solver_limit')
                and math.isfinite(summary.get('total_runtime_s',math.inf)) and summary['total_runtime_s']>=0
                and not any(key in summary for key in ('cell_changes','value_movement','f1','mae')))
            if not valid:raise ValueError('invalid MISOCP timeout record')
            result[key]=folder
            continue
        for name,hash_key in [('summary.json','summary_sha256'),('independent_audit.json','audit_sha256')]:
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=entry[hash_key]:
                raise ValueError('published MISOCP artifact modified: '+str(folder/name))
        summary=load(folder/'summary.json');audit=load(folder/'independent_audit.json')
        ds,k,width=key;shape=[ROWS[ds],COLUMNS[ds]]
        valid=(summary.get('status')=='complete' and summary.get('feasible') is True
            and summary.get('shape')==shape and summary.get('k')==k and summary.get('batch_size')==width
            and summary.get('misocp_protocol')==manifest['protocol']
            and summary.get('solver_sha256')==manifest['solver_sha256']
            and summary.get('backend')==manifest['backend']
            and summary.get('total_runtime_s',math.inf)<=manifest['case_time_limit_s']
            and (summary.get('all_committed_feasible') is True and 'mip_time_limit_s' in summary and summary['mip_time_limit_s']==expected_mip_limit
                 if limited else summary.get('all_committed_l0_proven') is True)
            and summary.get('lexicographic_optimal_reported') is False
            and audit.get('protocol')=='independent_raw_full_and_batch_rms_v1'
            and audit.get('passed') is True and audit.get('metrics_consistent') is True
            and audit.get('summary_sha256')==entry['summary_sha256']
            and audit.get('full_shape')==shape and audit.get('complete_rows')==shape[0]
            and audit.get('complete_batches')==math.ceil(shape[0]/width)
            and audit.get('max_global_rms',math.inf)<=k+1e-5
            and audit.get('max_batch_rms',math.inf)<=k+1e-5
            and audit.get('domain_violation',math.inf)<=1e-6)
        from .raw_movement import cached
        if not valid or cached(folder) is None:raise ValueError('MISOCP publication gate failed: '+str(key))
        result[key]=folder
    return result


def current_misocp_rows(root):
    """Show one current policy, withholding quality metrics until full audit."""
    directory=root/'misocp_limited_runs'
    plan=load(directory/'plan.json')
    if not plan:return None
    from ..runners import limited_misocp_campaign as campaign
    campaign.verify(directory,plan)
    if (plan.get('backend')!='scip_big_m' or plan.get('case_time_limit_s')!=6000*60
            or plan.get('shapes')!={ds:[n,COLUMNS[ds]] for ds,n in ROWS.items()}):
        raise ValueError('current MISOCP does not match the experiment protocol')
    result={}
    for task in plan['tasks']:
        key=(task['dataset'],task['k'],task['width']);folder=directory/'full'/task['id']
        if (folder/'worker_error.json').exists():
            raise ValueError('current MISOCP error needs diagnosis: '+task['id'])
        if campaign.complete(folder,plan) or campaign.timeout_valid(folder,plan):
            row=record(folder,task['dataset'],task['k'],'MISOCP',task['width'])
        else:
            row=dict.fromkeys(FIELDS,'')
            row.update(dataset=task['dataset'],k=task['k'],method='MISOCP',
                window_or_batch=task['width'],status='进行中')
            checkpoint=load(folder/'checkpoint.json')
            if 'next_batch' in checkpoint:
                row['progress_pct']=100*checkpoint['next_batch']/math.ceil(ROWS[task['dataset']]/task['width'])
        result[key]=row
    return result


def collect(root):
    rows=[]
    publication=published_misocp(root)
    current=current_misocp_rows(root) if publication is None else None
    extra_root=root/'k04_runs';extra_plan=load(extra_root/'plan.json')
    extra={}
    if extra_plan:
        from ..runners import k04_campaign
        k04_campaign.verify(extra_root,extra_plan)
        extra={(t['dataset'],t['method'],t['k'],t['width']):t for t in extra_plan['tasks']}
    ks=(0.,.2,.4) if extra_plan else (0.,.2)
    for dataset in ROWS:
        legacy=dataset in LEGACY_DATASETS
        for k in ks:
            baseline=root/'portable_baseline_runs' if legacy else root/'additional_datasets_runs/full'
            for size in (16,64,100):
                task=extra.get((dataset,'l1_socp',k,size))
                if task:rows.append(k04_campaign.record(extra_root,task,extra_plan))
                else:rows.append(record(baseline/f'{dataset}_l1_socp_K{k:g}_B{size}',dataset,k,'L1-SOCP',size))
            available=publication if publication is not None else current
            widths=sorted(w for ds,kk,w in available if ds==dataset and kk==k) if available is not None else ([16,100] if legacy else [16])
            if k==.4:widths=[16,64,100]
            for size in widths:
                task=extra.get((dataset,'misocp',k,size))
                if task:
                    rows.append(k04_campaign.record(extra_root,task,extra_plan));continue
                if current is not None:
                    rows.append(current[(dataset,k,size)]);continue
                folder='misocp_native_b100_runs' if size==100 else ('misocp_native_runs' if legacy else 'additional_datasets_runs')
                directory=publication[(dataset,k,size)] if publication is not None else root/folder/'full'/f'{dataset}_misocp_K{k:g}_B{size}'
                rows.append(record(directory,dataset,k,'MISOCP',size))
            ours=root/'v4_runs/full' if legacy else root/'additional_datasets_runs/full'
            for size in (64,256):
                task=extra.get((dataset,'ours_carry',k,size))
                if task:rows.append(k04_campaign.record(extra_root,task,extra_plan))
                else:rows.append(record(ours/f'{dataset}_ours_carry_K{k:g}_B{size}',dataset,k,'Ours',size))
    return rows


def atomic_write(path,content):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(content,encoding='utf-8')
    temporary.replace(path)


def metrics(row,stopped_wall=False):
    if row['status']=='超时':return [f"{row['time_min']:,.2f}",'','','','']
    if row['status']=='完成':
        movement=f"{row['movement']:,.2f}" if row['movement']!='' else ''
        mae=f"{row['mae']:.6f}" if row['mae']!='' else ''
        f1=f"{row['f1']:.4f}" if row['f1']!='' else ''
        changes=f"{row['cell_changes']:,}" if row['cell_changes']!='' else ''
        return [f"{row['time_min']:,.2f}",changes,
                movement,f1,mae]
    wall=f"{row['elapsed_wall_min']:,.2f}*" if stopped_wall and row['status']=='已停止' else ''
    return [wall,'','','','']


def status_label(row):
    return row['status']


def representative_rows(rows,k):
    selected=[]
    integer_method='MISOCP' if any(r['method']=='MISOCP' for r in rows) else 'MISOCP（原生SCIP）'
    for dataset in ROWS:
        for method in ('Ours','L1-SOCP',integer_method):
            candidates=[r for r in rows if r['dataset']==dataset and r['k']==k and r['method']==method]
            if not candidates:continue
            complete=[r for r in candidates if r['status']=='完成' and r['feasible'] is True]
            if complete:
                keys=('cell_changes','movement','time_min') if method=='Ours' else ('time_min','cell_changes','movement')
                chosen=min(complete,key=lambda r:tuple(r[key] if r[key]!='' else math.inf for key in keys)+(r['window_or_batch'],))
            else:
                chosen=min(candidates,key=lambda r:r['window_or_batch'])
            selected.append(chosen)
    return selected


def external_results(root):
    """Import declared units; only the explicitly aligned protocol joins all arrows."""
    results={}
    aliases={'swat':'swat','wadi':'wadi','aep':'aep','exchange_rate':'exchange_rate','psm_train':'psm'}
    for path in sorted(root.glob('MTSClean_result*.md')):
        text=path.read_text(encoding='utf-8-sig')
        raw_units='总 movement（原始单位）' in text
        formula_text=re.sub(r'[\s`]', '', text).replace('−','-').replace('×','*')
        explicit_protocol=all(formula in formula_text for formula in (
            '|R-D|>1e-6','|D-C|>1e-9','2TP/(2TP+FP+FN)',
            'Σ|R-C|/(n*m)','Σ|R-D|'))
        aligned=raw_units and (explicit_protocol or (
            '口径与 `ALL_EXPERIMENTS.md` 一致' in text and '1e-6' in text and '1e-9' in text))
        for line in text.splitlines():
            cells=[cell.strip() for cell in line.split('|')[1:8]]
            if len(cells)!=7:continue
            match=re.fullmatch(r'(SWaT|WADI|AEP|exchange_rate|PSM_train)\s+K=(\d+(?:\.\d+)?)(?:\s*（skip）)?',cells[0],re.IGNORECASE)
            if not match:continue
            dataset=aliases[match[1].lower()];k=float(match[2])
            values=dict(time_min=float(cells[1]),cell_changes=int(cells[2].replace(',','')),
                movement=float(cells[3].replace(',',''))*(1 if raw_units else 1e6),f1=float(cells[4]),
                mae=float(re.split(r'[（(]',cells[5])[0]),skipped_rows=int(cells[6]),aligned=aligned)
            if not all(math.isfinite(v) and v>=0 for v in values.values()) or values['f1']>1:
                raise ValueError(f'invalid MTSClean metrics in {path.name}: {cells[0]}')
            key=(dataset,k)
            if key in results and results[key]!=values:
                raise ValueError(f'conflicting MTSClean results for {key}')
            results[key]=values
    return results


def markdown(rows,stamp,external=None):
    external={} if external is None else external
    count=sum(r['status']=='完成' for r in rows)
    running=sum(r['status']=='进行中' for r in rows)
    stopped=sum(r['status']=='已停止' for r in rows)
    failed=sum(r['status']=='失败已终止' for r in rows)
    lines=['# Ours与优化器基线','',f'更新：{stamp}；完成 {count}/{len(rows)} 组，运行中 {running}，已停止 {stopped}，失败 {failed}。','',
        'Ours=V4。*为停止前墙钟时长。','',
        '以下为Ours、L1-SOCP和MISOCP的指标口径：D为脏数据，R为最终修复数据，C为注错前干净数据，n×m为全表大小。','',
        '| 指标 | 计算方式 |',
        '|---|---|',
        '| 时间↓ | 累加全部窗口/batch的建模与修复耗时，包含重调、回退及可行性检查，除以60后以分钟报告；不计CSV读写和指标统计。 |',
        '| 修改Cell↓ | 统计全表中满足 `abs(R−D)>1e-6` 的Cell数量；同一Cell被反复修改只按最终结果计一次。 |',
        '| Movement↓ | 全表求和 `Σ abs(R−D)`，使用原始数据单位，不除以各列尺度，也不除以Cell总数。 |',
        '| F1↑ | 预测修改集合S满足 `abs(R−D)>1e-6`，真实错误集合I满足 `abs(D−C)>1e-9`，不按约束可见性过滤。令TP为交集大小、FP为S中非错误数量、FN为I中未修改数量，计算 `2TP/(2TP+FP+FN)`；分母为0时记1。 |',
        '| 全表MAE↓ | 计算 `Σ abs(R−C)/(n×m)`，包含所有Cell，使用原始数据单位，不做列标准化。 |','']
    if any(r['method']=='MISOCP' for r in rows):
        lines += ['MISOCP：先优化修改Cell数，再固定支持集优化L1；限时可行解不保证L0最优，gap记录在all_experiments.csv；超时无解不报告质量指标。','']
    for dataset,n in ROWS.items():
        _,authors,_,url=DATASET_PAPERS[dataset]
        lines += [f'## {dataset.upper()}：{n:,}×{COLUMNS[dataset]}（[{authors}]({url})）','',
            '| K | 方法 | 窗口大小/batchsize | 状态 | 进度 | 时间↓ | 修改Cell↓ | Movement↓ | F1↑ | 全表MAE↓ |',
            '|---:|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['dataset']!=dataset:continue
            progress='' if r['progress_pct']=='' else f"{r['progress_pct']:.1f}%"
            cells=[f"{r['k']:g}",r['method'],str(r['window_or_batch']),status_label(r),progress]+metrics(r,True)
            lines.append('| '+' | '.join(cells)+' |')
        lines.append('')
    lines += ['## 代表配置','',
        'Ours选修改Cell最少的完整配置，基线选最快完整配置；箭头标同数据集、同K的最优值。','']
    if external:
        lines += ['MTSClean按所提供文件的声明口径导入；与本表一致且未跳行的结果参与五项箭头比较，跳过行见状态。','']
    ks=sorted({r['k'] for r in rows})
    selected={k:representative_rows(rows,k) for k in ks}
    for dataset in ROWS:
        _,authors,_,url=DATASET_PAPERS[dataset]
        lines += [f'## {dataset.upper()}：代表配置对比（{ROWS[dataset]:,}×{COLUMNS[dataset]}；[{authors}]({url})）','',
            '| K | 方法 | 窗口大小/batchsize | 状态 | 时间↓（分钟） | 修改Cell↓ | Movement↓ | F1↑ | 全表MAE↓ |',
            '|---:|---|---:|---|---:|---:|---:|---:|---:|']
        for k in ks:
            peers=[r for r in selected[k] if r['dataset']==dataset and r['status']=='完成']
            keys=('time_min','cell_changes','movement','f1','mae')
            e=external.get((dataset,k))
            best={}
            for key in keys:
                candidates=[r[key] for r in peers if r[key]!='']
                if e is not None and e['skipped_rows']==0 and (e['aligned'] or key in ('time_min','movement')):
                    candidates.append(e[key])
                if len(candidates)>=2:
                    best[key]=(max if key=='f1' else min)(candidates)
            for r in selected[k]:
                if r['dataset']!=dataset:continue
                values=metrics(r)
                if r['status']=='完成':
                    for i,key in enumerate(keys):
                        if key in best and r[key]==best[key]:
                            values[i]+=' ↑' if key=='f1' else ' ↓'
                cells=[f'{k:g}',r['method'],str(r['window_or_batch']),status_label(r)]+values
                lines.append('| '+' | '.join(cells)+' |')
            if (dataset,k) in external:
                e=external[dataset,k]
                status=f"外部结果；跳过{e['skipped_rows']}行" if e['skipped_rows'] else '外部结果'
                values=[f"{e['time_min']:.2f}",f"{e['cell_changes']:,}",f"{e['movement']:,.2f}",
                        f"{e['f1']:.4f}",f"{e['mae']:.6f}"]
                if e['skipped_rows']==0:
                    for i,key in enumerate(keys):
                        if (e['aligned'] or key in ('time_min','movement')) and e[key]==best.get(key):
                            values[i]+=' ↑' if key=='f1' else ' ↓'
                cells=[f'{k:g}','MTSClean','-',status]+values
                lines.append('| '+' | '.join(cells)+' |')
        lines.append('')
    return '\n'.join(lines)+'\n'


def write_ablation(root,rows,stamp):
    directory=root/'k04_runs';plan=load(directory/'plan.json')
    if not plan.get('include_ablation'):return
    from ..runners import k04_campaign as campaign
    campaign.verify(directory,plan)
    values={(r['method'],r['k'],r['window_or_batch']):r for r in rows if r['dataset']=='aep'}
    for task in plan['tasks']:
        if task.get('experiment')=='ablation':
            r=campaign.record(directory,task,plan)
            values[r['method'],r['k'],r['window_or_batch']]=r
    lines=['# 消融与参数敏感性实验','',f'{ROWS["aep"]:,} × {COLUMNS["aep"]}；更新：{stamp}；时间单位：分钟。','',
        '## K敏感性汇总：Ours，窗口大小=256','',
        '| K | 状态 | 时间↓ | 修改Cell↓ | Movement↓ | F1↑ | 全表MAE↓ |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for k in sorted({key[1] for key in values if key[0]=='Ours' and key[2]==256}):
        r=values['Ours',k,256]
        lines.append('| '+' | '.join([f'{k:g}',status_label(r),*metrics(r)])+' |')
    lines += ['', 'K增大表示约束容忍度放宽；修改更少不等同于恢复准确率更高。','',
        '## Window size：Ours，K=0.2','',
        '| 窗口大小 | 状态 | 时间↓ | 修改Cell↓ | Movement↓ | F1↑ | 全表MAE↓ |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for width in sorted({key[2] for key in values if key[0]=='Ours' and key[1]==.2}):
        r=values['Ours',.2,width]
        lines.append('| '+' | '.join([str(width),status_label(r),*metrics(r)])+' |')
    lines += ['', '## K明细：全部方法与窗口配置','',
        '| K | 方法 | 窗口大小/batchsize | 状态 | 时间↓ | 修改Cell↓ | Movement↓ | F1↑ | 全表MAE↓ |',
        '|---:|---|---:|---|---:|---:|---:|---:|---:|']
    external=external_results(root)
    for k in sorted({key[1] for key in values}):
        for method,widths in (('Ours',(64,256)),('L1-SOCP',(16,64,100)),('MISOCP',(16,64,100))):
            for width in widths:
                r=values.get((method,k,width))
                if r is None:continue
                lines.append('| '+' | '.join([f'{k:g}',method,str(width),status_label(r),*metrics(r)])+' |')
        e=external.get(('aep',k))
        if e is not None:
            status=f"外部结果；跳过{e['skipped_rows']}行" if e['skipped_rows'] else '外部结果'
            lines.append('| '+' | '.join([f'{k:g}','MTSClean','-',status,
                f"{e['time_min']:.2f}",f"{e['cell_changes']:,}",f"{e['movement']:,.2f}",
                f"{e['f1']:.4f}",f"{e['mae']:.6f}"])+' |')
    if (root/'module_ablation').exists():
        from ..runners.module_ablation import ablation_section
        lines += ['', ablation_section(root/'module_ablation')]
    atomic_write(root/'ablation.md','\n'.join(lines)+'\n')


def write_reports(root):
    from .raw_movement import ensure_completed
    ensure_completed(root)
    rows=collect(root)
    stamp=time.strftime('%F %T')
    document=markdown(rows,stamp,external_results(root))
    atomic_write(root/'ALL_EXPERIMENTS.md',document)
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=FIELDS)
    writer.writeheader();writer.writerows(rows)
    atomic_write(root/'all_experiments.csv',stream.getvalue())
    write_ablation(root,rows,stamp)
    print(f'{stamp}: main {sum(r["status"]=="完成" for r in rows)}/{len(rows)}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=DEFAULT_ROOT)
    write_reports(parser.parse_args().results_dir)


if __name__=='__main__':main()
