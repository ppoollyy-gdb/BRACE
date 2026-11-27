"""Recompute original-unit L1 movement from committed repair transactions.

This is offline evaluation, not a change to any solver objective or timing.
Keep a one-window delay so a later two-window recovery replaces its predecessor
before either movement or support is counted.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import update_experiment_tables as tables

PROTOCOL = 'original_units_l1_v1'
SUPPORT_PROTOCOL = 'all_cells_raw_absolute_1e-6_v1'
FOLDERS = dict(swat='SWaT_Normal_v1_all_mixed3_d0p05_s0', wadi='WADI_14days_all_mixed3_d0p05_s0',
    aep='AEP_all_mixed3_d0p05_s0', exchange_rate='exchange_rate_all_mixed3_d0p05_s0',
    psm='PSM_train_all_mixed3_d0p05_s0')


def summary_digest(directory):
    return hashlib.sha256((directory/'summary.json').read_bytes()).hexdigest()


def cached(directory):
    path = directory/'report_metrics.json'
    if not path.exists() or not (directory/'summary.json').exists():
        return None
    result = json.loads(path.read_text())
    if (result.get('movement_protocol') != PROTOCOL or result.get('support_protocol') != SUPPORT_PROTOCOL
            or result.get('summary_sha256') != summary_digest(directory)):
        return None
    return result


def calculate(directory, dirty_path, raw_scale, objective_scale, clean_path=None, *, change_threshold=1e-6):
    if not math.isfinite(change_threshold) or change_threshold<=0:
        raise ValueError('evaluation threshold must be finite and positive')
    cp = json.loads((directory/'checkpoint.json').read_text())
    summary = json.loads((directory/'summary.json').read_text())
    n, m = summary['shape']
    width = n if summary['batch_size']=='global' else int(summary['batch_size'])
    count = cp['next_batch']
    if not cp.get('repair_chunks_saved') or count != math.ceil(n/width):
        raise ValueError('raw movement requires the full committed repair archive')
    pending = None
    raw_sums, weighted_sums, changes = [], [], 0
    counts=dict(cell_changes_raw=0,tp=0,fp=0,fn=0)

    def commit(block):
        nonlocal changes
        _,dirty,repaired,clean = block
        delta = repaired-dirty
        if not np.isfinite(delta).all():
            raise ValueError('nonfinite repair values')
        raw_sums.append(float(np.abs(delta).sum()))
        weighted_sums.append(float(np.abs(delta/objective_scale).sum()))
        # Audit against immutable legacy summaries, not the current reporting rule.
        changes += int(np.count_nonzero(np.abs(delta/raw_scale)>1e-4))
        truth = np.abs(dirty-clean)>1e-9
        magnitude=np.abs(delta)
        changed=magnitude>change_threshold
        counts['cell_changes_raw'] += int(np.count_nonzero(changed))
        counts['tp'] += int(np.count_nonzero(changed & truth))
        counts['fp'] += int(np.count_nonzero(changed & ~truth))
        counts['fn'] += int(np.count_nonzero(~changed & truth))

    clean_path = Path(dirty_path).with_name('clean.csv') if clean_path is None else clean_path
    with pd.read_csv(dirty_path, chunksize=width) as dirty_csv, pd.read_csv(clean_path, chunksize=width) as clean_csv:
        for i in range(count):
            dirty = next(dirty_csv).to_numpy(dtype=float)
            clean = next(clean_csv).to_numpy(dtype=float)
            current_start = i*width
            if dirty.shape != (min(width,n-current_start),m) or clean.shape!=dirty.shape:
                raise ValueError('dirty/archive shape mismatch')
            with np.load(directory/'repair_chunks'/f'{i:08d}.npz') as archive:
                start, values = int(archive['row_start']), archive['values']
            offset = current_start-start
            if offset:
                if pending is None or start!=pending[0] or offset!=len(pending[1]):
                    raise ValueError('unexpected recovery span')
                pending = (start,pending[1],values[:offset],pending[3])
            elif start!=current_start:
                raise ValueError('unexpected archive order')
            if pending is not None:
                commit(pending)
            repaired = values[offset:]
            if repaired.shape!=dirty.shape:
                raise ValueError('archive does not cover current window')
            pending = (current_start,dirty,repaired,clean)
        for reader in (dirty_csv,clean_csv):
            try:
                next(reader)
                raise ValueError('input is longer than the full experiment')
            except StopIteration:
                pass
    commit(pending)
    weighted = math.fsum(weighted_sums)
    if changes!=summary['cell_changes'] or not math.isclose(weighted,summary['value_movement'],rel_tol=1e-8,abs_tol=1e-6):
        raise ValueError(f'archive/summary disagreement: support {changes}/{summary["cell_changes"]}, '
                         f'weighted movement {weighted}/{summary["value_movement"]}')
    denominator=2*counts['tp']+counts['fp']+counts['fn']
    return dict(movement_raw=math.fsum(raw_sums),movement_weighted_l1=weighted,
                verified_cell_changes=changes,shape=[n,m],**counts,
                f1_plain_raw=2*counts['tp']/denominator if denominator else 1.)


def compute(task):
    directory, dataset = task
    result = cached(directory)
    if result is not None:
        return result
    source = tables.DEFAULT_ROOT.parent/'dataset/output'/FOLDERS[dataset]
    from ..runners.portable_baseline_runs import _load_case
    case = _load_case(source)
    raw_scale = np.asarray(case['normalization']['scale'])
    objective_scale = raw_scale*np.asarray(case['normalization']['movement_scale_in_standardized_space'])
    result = dict(calculate(directory,source/'dirty.csv',raw_scale,objective_scale,source/'clean.csv'),
                  movement_protocol=PROTOCOL, summary_sha256=summary_digest(directory),
                  support_protocol=SUPPORT_PROTOCOL, change_threshold_absolute=1e-6,
                  evaluated_at=time.strftime('%F %T'))
    tables.atomic_write(directory/'report_metrics.json',json.dumps(result,indent=2)+'\n')
    return result


def completed_tasks(root):
    for dataset in tables.ROWS:
        legacy = dataset in tables.LEGACY_DATASETS
        base = root/'portable_baseline_runs' if legacy else root/'additional_datasets_runs/full'
        ours = root/'v4_runs/full' if legacy else root/'additional_datasets_runs/full'
        candidates = [(base/f'{dataset}_l1_socp_K{k:g}_B{w}', 'L1-SOCP', k, w)
                      for k in (0.,.2) for w in (100,1000,10000)]
        candidates += [(ours/f'{dataset}_ours_carry_K{k:g}_B{w}', 'Ours', k, w)
                       for k in (0.,.2) for w in (64,256)]
        native = [(16,'misocp_native_runs'),(100,'misocp_native_b100_runs')] if legacy else [(16,'additional_datasets_runs')]
        candidates += [(root/folder/'full'/f'{dataset}_misocp_K{k:g}_B{w}', 'MISOCP（原生SCIP）', k, w)
                       for k in (0.,.2) for w,folder in native]
        for directory,method,k,w in candidates:
            if tables.record(directory,dataset,k,method,w)['status']=='完成':
                yield directory,dataset


def ensure_completed(root):
    for task in completed_tasks(root):
        if cached(task[0]) is None and (task[0]/'repair_chunks').exists():
            compute(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=tables.DEFAULT_ROOT)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    tasks = [t for t in completed_tasks(args.results_dir) if cached(t[0]) is None]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(compute,t):t for t in tasks}
        for future in as_completed(futures):
            result = future.result()
            print(f'{futures[future][0].name}: raw movement {result["movement_raw"]:.8g}',flush=True)
    tables.write_reports(args.results_dir)


if __name__=='__main__':main()
