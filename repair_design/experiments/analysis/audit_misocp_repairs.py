"""Independently reconstruct and audit a complete MISOCP repair in raw units."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from ..runners import portable_baseline_runs as runs
from ..runners.priority_full_campaign import save
from ..baselines.solvers import RMS_CERT_TOL,DOMAIN_CERT_TOL
from . import raw_movement

PROTOCOL='independent_raw_full_and_batch_rms_v1'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def audit(directory,dataset):
    started=time.perf_counter()
    summary=json.loads((directory/'summary.json').read_text());checkpoint=json.loads((directory/'checkpoint.json').read_text())
    n,m=summary['shape'];width=int(summary['batch_size']);nb=math.ceil(n/width)
    if summary['status']!='complete' or checkpoint['next_batch']!=nb:raise ValueError('full repair required')
    source=runs.ROOT/'dataset/output'/raw_movement.FOLDERS[dataset];case=runs._load_case(source)
    if [int(case['shape'][k]) for k in ('rows','columns')]!=[n,m]:raise ValueError('dataset shape mismatch')
    metrics=raw_movement.cached(directory) or raw_movement.compute((directory,dataset))
    domains=case['evaluation']['variable_bounds_original_units']
    lower=np.asarray(domains['lower']);upper=np.asarray(domains['upper'])
    groups=[int(t['group_id']) for t in case['templates']]
    if len(groups)!=len(set(groups)):raise ValueError('audit requires unique group per portable template')
    with tempfile.TemporaryDirectory(prefix='audit-',dir=directory) as temporary:
        path=runs.export_committed_repairs(directory,Path(temporary)/'repaired.npy')
        repaired=np.load(path,mmap_mode='r')
        if repaired.shape!=(n,m):raise ValueError('archive is not the full dataset')
        movement=[];mae=[];changes=tp=fp=fn=seen=0;domain_violation=0.
        dirty_reader=pd.read_csv(source/'dirty.csv',chunksize=65536)
        clean_reader=pd.read_csv(source/'clean.csv',chunksize=65536)
        with dirty_reader as dr,clean_reader as cr:
            for dirty_frame,clean_frame in zip(dr,cr):
                dirty=dirty_frame.to_numpy(dtype=float);clean=clean_frame.to_numpy(dtype=float)
                x=np.asarray(repaired[seen:seen+len(dirty)])
                if (not np.isfinite(x).all() or not np.isfinite(dirty).all() or not np.isfinite(clean).all()
                        or x.shape!=dirty.shape or clean.shape!=dirty.shape):raise ValueError('nonfinite/misaligned archive')
                move=abs(x-dirty);truth=abs(dirty-clean)>1e-9;changed=move>1e-6
                movement.append(float(move.sum()));mae.append(float(abs(x-clean).sum()))
                changes+=int(changed.sum());tp+=int(np.count_nonzero(changed&truth))
                fp+=int(np.count_nonzero(changed&~truth));fn+=int(np.count_nonzero(~changed&truth))
                domain_violation=max(domain_violation,float(np.max(lower-x,initial=0)),float(np.max(x-upper,initial=0)))
                seen+=len(dirty)
            for reader in (dr,cr):
                try:
                    next(reader)
                    raise ValueError('input exceeds declared full shape')
                except StopIteration:
                    pass
        if seen!=n:raise ValueError('input row mismatch')
        group_rms=[];max_batch=0.;worst=None;indices={}
        for template in case['templates']:
            lag=max(int(t['lag']) for t in template['terms'])
            length=n-lag
            activity=np.full(length,float(template.get('constant',0.)))
            for term in template['terms']:
                shift=int(term['lag']);column=int(term['column_index'])
                activity+=float(term['coefficient'])*repaired[lag-shift:n-shift,column]
            v=np.maximum(np.maximum(float(template['lower'])-activity,activity-float(template['upper'])),0)
            v/=float(template['upper'])-float(template['lower'])
            energy=v*v;rms=float(np.sqrt(energy.sum()/length));group_rms.append(rms)
            if lag not in indices:indices[lag]=np.arange(lag,n,dtype=np.int64)//width
            totals=np.bincount(indices[lag],weights=energy,minlength=nb)
            starts=np.maximum(np.arange(nb)*width,lag);ends=np.minimum((np.arange(nb)+1)*width,n)
            counts=np.maximum(ends-starts,0)
            batch=np.sqrt(np.divide(totals,counts,out=np.zeros_like(totals),where=counts>0))
            maximum=float(batch.max(initial=0))
            if maximum>max_batch:
                max_batch=maximum;worst=dict(group=int(template['group_id']),batch=int(np.argmax(batch)))
        result=dict(protocol=PROTOCOL,full_shape=[n,m],complete_rows=seen,complete_batches=nb,
            summary_sha256=digest(directory/'summary.json'),support_protocol=raw_movement.SUPPORT_PROTOCOL,
            k=summary['k'],rms_tolerance=RMS_CERT_TOL,domain_tolerance=DOMAIN_CERT_TOL,
            max_global_rms=max(group_rms,default=0.),max_batch_rms=max_batch,worst_batch=worst,
            domain_violation=domain_violation,cell_changes=changes,movement_raw=math.fsum(movement),
            mae=math.fsum(mae)/(n*m),tp=tp,fp=fp,fn=fn,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.)
        consistent=(changes==metrics['cell_changes_raw'] and (tp,fp,fn)==(metrics['tp'],metrics['fp'],metrics['fn'])
            and math.isclose(result['movement_raw'],metrics['movement_raw'],rel_tol=1e-10,abs_tol=1e-7)
            and math.isclose(result['mae'],summary['mae_all_cells'],rel_tol=1e-9,abs_tol=1e-9))
        result.update(metrics_consistent=consistent,
            feasible=bool(result['max_global_rms']<=summary['k']+RMS_CERT_TOL and max_batch<=summary['k']+RMS_CERT_TOL
                          and domain_violation<=DOMAIN_CERT_TOL),
            audit_runtime_s=time.perf_counter()-started,audited_at=time.strftime('%F %T'))
        result['passed']=result['feasible'] and consistent
    save(directory/'independent_audit.json',result)
    if not result['passed']:raise ValueError('independent full repair audit failed: '+str(result))
    return result
