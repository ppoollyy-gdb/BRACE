"""Audited cardinality-first repair solvers and a fixed-support L1 second stage.

All acceptance uses original-unit constraints and the shared RMS/domain protocol.
A valid first-stage incumbent is never discarded merely because L1 polishing fails.
An optimal L0 claim requires an integer lower-bound certificate, not feasibility.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from fractions import Fraction
import math
import time
import warnings

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp, linprog

from .solvers import RMS_CERT_TOL, DOMAIN_CERT_TOL

VERSION='direct_rms_fixed_support_v1'


def certificate(problem, values):
    if values is None or np.shape(values)!=np.shape(problem.original) or not np.isfinite(values).all():
        return dict(feasible=False,reason='nonfinite_or_wrong_shape')
    activity=problem.matrix@values
    violation=np.maximum(np.maximum(problem.lower-activity,activity-problem.upper),0)/problem.widths
    counts=np.bincount(problem.groups)
    energy=np.bincount(problem.groups,weights=violation**2,minlength=len(counts))
    rms=np.sqrt(np.divide(energy,counts,out=np.zeros_like(energy),where=counts>0))
    domain=float(max(np.max(problem.variable_lower-values,initial=0),
                     np.max(values-problem.variable_upper,initial=0),0.))
    return dict(feasible=bool(np.all(rms<=problem.k_tolerance+RMS_CERT_TOL) and domain<=DOMAIN_CERT_TOL),
                max_rms=float(rms.max(initial=0)),domain_violation=domain,
                rms_tolerance=RMS_CERT_TOL,domain_tolerance=DOMAIN_CERT_TOL)


@dataclass
class Form:
    matrix: sparse.csr_matrix
    lower: np.ndarray
    upper: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    counts: np.ndarray
    radius: np.ndarray


def formulation(problem,tighten=True,*,linearize_zero=True):
    matrix=(sparse.csr_matrix(problem.matrix)@sparse.diags(problem.scale)).tocsr()
    matrix.eliminate_zeros()
    base=problem.matrix@problem.original
    counts=np.bincount(problem.groups)
    radius=problem.k_tolerance*np.sqrt(counts)
    if problem.k_tolerance==0 and linearize_zero:
        divisor=np.maximum(np.asarray(abs(matrix).max(axis=1).toarray()).ravel(),1e-12)
    else:
        divisor=np.asarray(problem.widths)
        if not np.isfinite(divisor).all() or np.any(divisor<=0):raise ValueError('positive finite original widths required')
    matrix=(sparse.diags(1/divisor)@matrix).tocsr()
    lower=(problem.lower-base)/divisor;upper=(problem.upper-base)/divisor
    lo=(problem.variable_lower-problem.original)/problem.scale
    hi=(problem.variable_upper-problem.original)/problem.scale
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError('finite original domains required for certified activation bounds')
    if tighten:
        # Necessary affine bounds from each cone's individual residual radius.
        margin=np.zeros(len(lower)) if problem.k_tolerance==0 else radius[problem.groups]
        L,U=lower-margin,upper+margin
        pos=matrix.maximum(0);neg=matrix.minimum(0)
        row=np.repeat(np.arange(len(lower)),np.diff(matrix.indptr))
        a=matrix.data;idx=matrix.indices
        for _ in range(4):
            amin=pos@lo+neg@hi;amax=pos@hi+neg@lo
            ownmin=np.where(a>0,a*lo[idx],a*hi[idx])
            ownmax=np.where(a>0,a*hi[idx],a*lo[idx])
            first=(L[row]-(amax[row]-ownmax))/a
            second=(U[row]-(amin[row]-ownmin))/a
            lb=np.where(a>0,first,second);ub=np.where(a>0,second,first)
            # Outward padding protects valid points from floating-point propagation.
            pad=1e-9*np.maximum(1,np.maximum(abs(lb),abs(ub)))
            newlo=lo.copy();newhi=hi.copy()
            np.maximum.at(newlo,idx,lb-pad);np.minimum.at(newhi,idx,ub+pad)
            if np.any(newlo>newhi):break  # The actual solver decides infeasibility.
            if np.max(abs(newlo-lo),initial=0)<1e-10 and np.max(abs(newhi-hi),initial=0)<1e-10:break
            lo,hi=newlo,newhi
    return Form(matrix,lower,upper,lo,hi,counts,radius)


def projected_solution(problem,delta,binary):
    binary=np.asarray(binary);rounded=np.rint(binary)
    if np.max(abs(binary-rounded),initial=0)>1e-6:
        return None,None,dict(feasible=False,reason='nonintegral_activation')
    support=np.flatnonzero(rounded>0)
    values=problem.original.copy()
    values[support]+=problem.scale[support]*np.asarray(delta)[support]
    proof=certificate(problem,values)
    return values,support,proof


def _integer_proven(bound,cardinality):
    return bool(bound is not None and math.isfinite(float(bound))
                and float(bound)<=cardinality+1e-5
                and math.ceil(float(bound)-1e-6)>=cardinality)


def activation_cuts(problem):
    """Necessary support-cover inequalities, valid independently of repair values."""
    a=sparse.csr_matrix(problem.matrix).copy();a.eliminate_zeros()
    activity=a@problem.original
    v=np.maximum(np.maximum(problem.lower-activity,activity-problem.upper),0)/problem.widths
    counts=np.bincount(problem.groups);radius=problem.k_tolerance*np.sqrt(counts)
    a.data=np.ones_like(a.data)
    mandatory=np.flatnonzero(v>radius[problem.groups]+1e-9)
    pieces=[a[mandatory]];bounds=[np.ones(len(mandatory))]
    energy=np.bincount(problem.groups,weights=v*v,minlength=len(counts))
    selected=np.flatnonzero(energy>counts*problem.k_tolerance**2+1e-9)
    if len(selected):
        weights=(v*v)/np.maximum(energy[problem.groups],1e-300)
        grouped=sparse.csr_matrix((weights,(problem.groups,np.arange(len(v)))),shape=(len(counts),len(v)))
        pieces.append((grouped@a)[selected])
        bounds.append(1-counts[selected]*problem.k_tolerance**2/energy[selected])
    cover=sparse.vstack(pieces,format='csr');bound=np.concatenate(bounds)
    # Tiny positive support-cover weights can be omitted only with an outward
    # RHS adjustment: z<=1 bounds their entire possible contribution.
    row=np.repeat(np.arange(cover.shape[0]),np.diff(cover.indptr))
    tiny=cover.data<=1e-12
    bound-=np.bincount(row,weights=np.where(tiny,cover.data,0.),minlength=len(bound))
    bound-=np.finfo(float).eps*np.maximum(1,np.diff(cover.indptr))
    cover.data[tiny]=0.;cover.eliminate_zeros()
    return cover,bound


def uncovered_budget_cuts(problem,f,support,nv):
    """Valid support conflicts from untouched rows exceeding an RMS budget.

    A small subset of untouched rows whose dirty energy already exceeds the
    entire group budget must contain at least one newly activated cell. Use
    exact rational comparison of the floating-point model data before adding
    the inequality; no infeasibility conclusion relies on a solver status.
    """
    touched=np.diff(f.matrix[:,support].tocsr().indptr)>0
    dirty=np.maximum(np.maximum(f.lower,-f.upper),0.)
    energy=dirty*dirty;rows=[]
    for g in np.flatnonzero(f.counts):
        pool=np.flatnonzero((problem.groups==g)&~touched&(dirty>0))
        cap=(Fraction(float(problem.k_tolerance))+Fraction(float(RMS_CERT_TOL)))**2*int(f.counts[g])
        if float(energy[pool].sum())<=float(cap):continue
        ordered=pool[np.argsort(-energy[pool])];chosen=[];total=Fraction(0)
        for j in ordered:
            chosen.append(int(j));total+=Fraction(float(dirty[j]))**2
            if total<=cap:continue
            cells=np.unique(np.concatenate([f.matrix.indices[f.matrix.indptr[t]:f.matrix.indptr[t+1]] for t in chosen]))
            if len(cells):
                rows.append(sparse.csr_matrix((-np.ones(len(cells)),(np.zeros(len(cells),dtype=int),len(problem.original)+cells)),shape=(1,nv)))
            chosen=[];total=Fraction(0)
    return rows


def cone_planes(problem,f,violation,nv):
    rows=[];bounds=[];d=len(problem.original)
    for g in np.flatnonzero(f.counts):
        members=np.flatnonzero(problem.groups==g);length=np.linalg.norm(violation[members])
        if length<=0:continue
        unit=violation[members]/length
        # Verify the supporting plane's RHS outward using exact rational
        # arithmetic, protecting against a norm rounded just below its value.
        squared=sum((Fraction(float(w))**2 for w in unit),Fraction(0))
        required=Fraction(float(problem.k_tolerance))**2*int(f.counts[g])*squared
        rhs=float(f.radius[g])
        while Fraction(rhs)**2<required:rhs=float(np.nextafter(rhs,np.inf))
        rows.append(sparse.csr_matrix((unit,(np.zeros(len(members),dtype=int),2*d+members)),shape=(1,nv)))
        bounds.append(rhs)
    return rows,bounds


def conic_root_start(problem,f):
    """Continuous relaxation used only for valid cuts and heuristic seeding."""
    d=len(problem.original);y=cp.Variable(d);z=cp.Variable(d);v=cp.Variable(len(f.lower),nonneg=True)
    constraints=[y>=f.lo,y<=f.hi,z>=0,z<=1,
        y>=cp.multiply(np.minimum(f.lo,-1e-6),z),y<=cp.multiply(np.maximum(f.hi,1e-6),z),
        v>=f.lower-f.matrix@y,v>=f.matrix@y-f.upper]
    for g in np.flatnonzero(f.counts):
        members=np.flatnonzero(problem.groups==g)
        constraints.append(cp.norm(v[members],2)<=f.radius[g])
    model=cp.Problem(cp.Minimize(cp.sum(z)),constraints)
    model.solve(solver='CLARABEL',max_threads=1,tol_gap_abs=1e-7,tol_gap_rel=1e-7,tol_feas=1e-7,max_iter=300)
    if y.value is None:return None
    delta=np.asarray(y.value).ravel()
    if not np.isfinite(delta).all():return None
    return delta


class PersistentHighs:
    """Official HiGHS interface for candidate callbacks, cuts and MIP starts."""
    def __init__(self,matrix,lower,upper,cost,bounds_lower,bounds_upper,integrality,progress=None,feasibility_check=None):
        import highspy as h
        self.api=h;self.model=h.Highs();self.progress=progress
        for key,value in dict(output_flag=False,threads=1,mip_rel_gap=0.,small_matrix_value=1e-12,
                              primal_feasibility_tolerance=1e-8,mip_feasibility_tolerance=1e-8).items():
            if self.model.setOptionValue(key,value)!=h.HighsStatus.kOk:raise RuntimeError('invalid HiGHS option: '+key)
        self.need_separation=False;self.interrupted_candidate=None
        if progress or feasibility_check:
            from highspy import cb
            self.last_progress=0.
            def observe(kind,message,out,data_in,user):
                if feasibility_check and kind==int(cb.kCallbackMipImprovingSolution):
                    candidate=np.asarray(out.mip_solution)
                    if candidate.shape==np.shape(cost) and np.isfinite(candidate).all():
                        if not feasibility_check(candidate):
                            self.need_separation=True;self.interrupted_candidate=candidate.copy()
                if feasibility_check and kind==int(cb.kCallbackMipInterrupt):
                    data_in.user_interrupt=bool(self.need_separation)
                now=time.monotonic()
                if progress and now-self.last_progress>=10:
                    self.last_progress=now
                    progress(dict(stage=1,state='searching',backend='HiGHS',nodes=int(out.mip_node_count),
                        lower_bound=float(out.mip_dual_bound),upper_bound=float(out.mip_primal_bound),
                        gap=float(out.mip_gap),solver_elapsed_s=float(out.running_time)))
            self.callback=observe
            self.model.setOptionValue('output_flag',True);self.model.setOptionValue('log_to_console',False)
            self.model.setCallback(self.callback,None)
            if progress:self.model.startCallback(cb.kCallbackMipLogging)
            if feasibility_check:
                self.model.startCallback(cb.kCallbackMipImprovingSolution)
                self.model.startCallback(cb.kCallbackMipInterrupt)
        a=matrix.tocsc();lp=h.HighsLp();lp.num_col_=a.shape[1];lp.num_row_=a.shape[0]
        lp.col_cost_=np.asarray(cost);lp.col_lower_=np.asarray(bounds_lower);lp.col_upper_=np.asarray(bounds_upper)
        lp.row_lower_=np.asarray(lower);lp.row_upper_=np.asarray(upper)
        lp.integrality_=[h.HighsVarType.kInteger if v else h.HighsVarType.kContinuous for v in integrality]
        lp.a_matrix_.num_col_=a.shape[1];lp.a_matrix_.num_row_=a.shape[0]
        lp.a_matrix_.format_=h.MatrixFormat.kColwise
        lp.a_matrix_.start_=np.asarray(a.indptr,dtype=np.int32)
        lp.a_matrix_.index_=np.asarray(a.indices,dtype=np.int32);lp.a_matrix_.value_=a.data
        status=self.model.passModel(lp)
        if (status==h.HighsStatus.kError or self.model.getNumRow()!=a.shape[0]
                or self.model.getNumCol()!=a.shape[1]):raise RuntimeError('HiGHS rejected master model')

    def seed(self,values):
        solution=self.api.HighsSolution();solution.col_value=np.asarray(values).tolist();solution.value_valid=True
        return self.model.setSolution(solution)==self.api.HighsStatus.kOk

    def close(self):
        # The C++ callback retains its Python closure, which retains this
        # engine. Python garbage collection cannot break that ownership cycle.
        # Detach it explicitly after each block, including exceptional exits.
        if self.model is not None:
            self.model.setCallback(None,None)
            self.model.clear()
            self.model=None
        self.callback=None

    def add(self,rows,upper):
        a=sparse.vstack(rows,format='csr')
        before=self.model.getNumRow()
        status=self.model.addRows(a.shape[0],np.full(a.shape[0],-np.inf),np.asarray(upper),a.nnz,
            np.asarray(a.indptr,dtype=np.int32),np.asarray(a.indices,dtype=np.int32),a.data)
        # HiGHS may warn when it drops negligible positive coefficients. Such
        # a cut is weaker, still valid; verify rows were actually installed.
        if status==self.api.HighsStatus.kError or self.model.getNumRow()!=before+a.shape[0]:
            raise RuntimeError('HiGHS rejected valid cone cuts')

    def run(self,limit=None):
        self.need_separation=False;self.interrupted_candidate=None
        allowance=self.api.kHighsInf if limit is None else self.model.getRunTime()+max(.01,limit)
        self.model.setOptionValue('time_limit',allowance)
        self.model.run();state=self.model.getModelStatus();info=self.model.getInfo();solution=self.model.getSolution()
        candidate=(self.interrupted_candidate if self.need_separation else
                   (np.asarray(solution.col_value) if solution.value_valid else None))
        return SimpleNamespace(status=0 if state==self.api.HighsModelStatus.kOptimal else int(state),message=str(state),
            x=candidate,
            mip_dual_bound=float(info.mip_dual_bound),mip_node_count=int(info.mip_node_count))


def highs_l0(problem,*,progress=None,time_limit=None,outer_approximation=True,tighten=True,persistent=False):
    engines=[]
    try:
        return _highs_l0(problem,progress=progress,time_limit=time_limit,
                         outer_approximation=outer_approximation,tighten=tighten,
                         persistent=persistent,engines=engines)
    finally:
        for engine in engines:
            engine.close()


def _highs_l0(problem,*,progress,time_limit,outer_approximation,tighten,persistent,engines):
    began=time.perf_counter();f=formulation(problem,tighten=tighten)
    d=len(problem.original);q=f.matrix.shape[0];positive=problem.k_tolerance>0
    if positive and not outer_approximation:raise ValueError('K>0 requires cone separation')
    nv=2*d+(q if positive else 0)
    ey=sparse.eye(d,format='csr');zero=sparse.csr_matrix((d,q if positive else 0))
    # Original y bounds remain enforced separately. Outward activation bounds
    # are integer-equivalent and avoid tiny linking coefficients being dropped.
    linklo=sparse.hstack([ey,-sparse.diags(np.minimum(f.lo,-1e-6)),zero],format='csr')
    linkhi=sparse.hstack([ey,-sparse.diags(np.maximum(f.hi,1e-6)),zero],format='csr')
    matrices=[linklo,linkhi];lower=[np.zeros(d),np.full(d,-np.inf)];upper=[np.full(d,np.inf),np.zeros(d)]
    cover,cover_lb=activation_cuts(problem)
    if len(cover_lb):
        matrices.append(sparse.hstack([sparse.csr_matrix((len(cover_lb),d)),cover,
                        sparse.csr_matrix((len(cover_lb),q if positive else 0))],format='csr'))
        lower.append(cover_lb);upper.append(np.full(len(cover_lb),np.inf))
    if positive:
        iz=sparse.csr_matrix((q,d));iv=sparse.eye(q,format='csr')
        matrices += [sparse.hstack([f.matrix,iz,iv],format='csr'),sparse.hstack([f.matrix,iz,-iv],format='csr')]
        lower += [f.lower,np.full(q,-np.inf)];upper += [np.full(q,np.inf),f.upper]
        # Cauchy-Schwarz valid initial cone cuts: sum(v_g) <= K*n_g.
        groups=problem.groups;gr=sparse.csr_matrix((np.ones(q),(groups,np.arange(q))),shape=(len(f.counts),q))
        matrices.append(sparse.hstack([sparse.csr_matrix((len(f.counts),2*d)),gr],format='csr'))
        lower.append(np.full(len(f.counts),-np.inf));upper.append(problem.k_tolerance*f.counts)
    else:
        matrices.append(sparse.hstack([f.matrix,sparse.csr_matrix((q,d))],format='csr'))
        lower.append(f.lower);upper.append(f.upper)
    matrix=sparse.vstack(matrices,format='csr');L=np.concatenate(lower);U=np.concatenate(upper)
    b_lo=np.r_[f.lo,np.zeros(d),np.zeros(q) if positive else []]
    b_hi=np.r_[f.hi,np.ones(d),f.radius[problem.groups] if positive else []]
    integrality=np.r_[np.zeros(d),np.ones(d),np.zeros(q) if positive else []]
    objective=np.r_[np.zeros(d),np.ones(d),np.zeros(q) if positive else []]
    def cone_feasible(candidate):
        values,support,proof=projected_solution(problem,candidate[:d],candidate[d:2*d])
        return values is None or proof['feasible']
    engine=PersistentHighs(matrix,L,U,objective,b_lo,b_hi,integrality,progress,
                           cone_feasible if positive else None) if persistent else None
    if engine is not None:engines.append(engine)
    root_started=False
    def seed_engine():
        nonlocal matrix,L,U,root_started
        root_started=True
        try:
            delta=conic_root_start(problem,f) if positive else None
            candidate=problem.original+problem.scale*delta if delta is not None else None
            if candidate is None:candidate,_,_=continuous_candidate(problem,np.arange(d))
            if candidate is None:return False
            delta=(candidate-problem.original)/problem.scale
            if positive:
                point=f.matrix@delta
                residual=np.maximum(np.maximum(f.lower-point,point-f.upper),0.)
                planes,bounds=cone_planes(problem,f,residual,nv)
                if planes:
                    engine.add(planes,bounds);matrix=sparse.vstack([matrix,*planes],format='csr')
                    L=np.r_[L,np.full(len(bounds),-np.inf)];U=np.r_[U,bounds]
                    cuts.extend(planes);cut_rhs.extend(bounds)
            for threshold in (1e-5,1e-6,1e-7,1e-8,1e-9,0.):
                selected=abs(delta)>threshold
                x=problem.original.copy();x[selected]=candidate[selected]
                if not certificate(problem,x)['feasible']:continue
                seed=np.r_[np.where(selected,delta,0.),selected.astype(float)]
                if positive:
                    expression=problem.matrix@x
                    v=np.maximum(np.maximum(problem.lower-expression,expression-problem.upper),0)/problem.widths
                    seed=np.r_[seed,v]
                return engine.seed(seed)
        except (cp.error.SolverError,ValueError,RuntimeError):
            pass
        return False
    cuts=[];cut_rhs=[];iteration=0;best_bound=-np.inf
    while True:
        iteration+=1
        if progress:progress(dict(stage=1,state='master_started',backend='HiGHS',oa_iteration=iteration,cuts=len(cuts)))
        options=dict(mip_rel_gap=0.,presolve=True,threads=1,small_matrix_value=1e-12,primal_feasibility_tolerance=1e-8,
                     mip_feasibility_tolerance=1e-8)
        if time_limit is not None:options['time_limit']=max(.01,time_limit-(time.perf_counter()-began))
        if engine:
            remaining=None if time_limit is None else max(.01,time_limit-(time.perf_counter()-began))
            result=engine.run(min(.25,remaining) if iteration==1 and remaining is not None else (.25 if iteration==1 else remaining))
            if iteration==1 and result.status!=0:
                seed_engine()
                result=engine.run(None if time_limit is None else max(.01,time_limit-(time.perf_counter()-began)))
        else:
            constraints=LinearConstraint(matrix,L,U)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='Unrecognized options detected')
                result=milp(objective,integrality=integrality,bounds=Bounds(b_lo,b_hi),constraints=constraints,options=options)
        bound=getattr(result,'mip_dual_bound',None)
        if bound is not None:best_bound=max(best_bound,float(bound))
        details=dict(solver=('HiGHS-persistent-OA' if positive else 'HiGHS-persistent-MILP') if persistent else ('HiGHS-OA' if positive else 'HiGHS-MILP'),stage1_status='optimal' if result.status==0 else str(result.message),
                     stage1_runtime_s=time.perf_counter()-began,stage1_bound=best_bound,
                     oa_iterations=iteration,oa_cuts=len(cuts),nodes=int(getattr(result,'mip_node_count',0) or 0),
                     l0_optimal_proven=False,stage2_status='not_run',stage2_runtime_s=0.)
        if result.x is None:return None,None,details
        values,support,proof=projected_solution(problem,result.x[:d],result.x[d:2*d])
        master_was_infeasible=not proof['feasible']
        if positive and engine and not proof['feasible'] and not root_started:
            seed_engine()
        conflicts=uncovered_budget_cuts(problem,f,support,nv) if positive and support is not None and not proof['feasible'] else []
        if conflicts:
            # These integer cover cuts exclude this support, not any feasible
            # repair. Avoid an expensive conic oracle on a certified conflict.
            if time_limit is not None and time.perf_counter()-began>=time_limit:
                details.update(first_stage_certificate=proof,count_optimum=len(support))
                return None,None,details
            point=f.matrix@((values-problem.original)/problem.scale)
            residual=np.maximum(np.maximum(f.lower-point,point-f.upper),0.)
            planes,bounds=cone_planes(problem,f,residual,nv)
            additions=[*conflicts,*planes];rhs=[*([-1.]*len(conflicts)),*bounds]
            if engine:engine.add(additions,rhs)
            matrix=sparse.vstack([matrix,*additions],format='csr')
            L=np.r_[L,np.full(len(additions),-np.inf)];U=np.r_[U,rhs]
            cuts.extend(additions);cut_rhs.extend(rhs)
            continue
        if positive and values is not None and not proof['feasible'] and (time_limit is None or time.perf_counter()-began<time_limit-1):
            # The master chooses a support; a conic subproblem may make that
            # same support feasible without waiting for all tangent cuts.
            try:
                candidate,_,_=continuous_candidate(problem,support)
                if candidate is not None and certificate(problem,candidate)['feasible']:
                    values=candidate;proof=certificate(problem,values)
            except (cp.error.SolverError,ValueError,RuntimeError):
                pass
        details.update(first_stage_certificate=proof,count_optimum=len(support) if support is not None else None)
        if values is not None and proof['feasible']:
            details['l0_optimal_proven']=_integer_proven(best_bound,len(support))
            if engine and not details['l0_optimal_proven'] and (time_limit is None or time.perf_counter()-began<time_limit):
                # A finite internal master run is not a final MISOCP timeout.
                # Continue proof search rather than mislabelling this incumbent.
                delta=(values-problem.original)/problem.scale
                mask=np.zeros(d);mask[support]=1.
                seed=np.r_[delta,mask]
                if positive:
                    if master_was_infeasible:
                        activity=f.matrix@result.x[:d]
                        residual=np.maximum(np.maximum(f.lower-activity,activity-f.upper),0.)
                        planes,bounds=cone_planes(problem,f,residual,nv)
                        if planes:
                            engine.add(planes,bounds);matrix=sparse.vstack([matrix,*planes],format='csr')
                            L=np.r_[L,np.full(len(bounds),-np.inf)];U=np.r_[U,bounds]
                            cuts.extend(planes);cut_rhs.extend(bounds)
                    activity=f.matrix@delta
                    seed=np.r_[seed,np.maximum(np.maximum(f.lower-activity,activity-f.upper),0.)]
                engine.seed(seed)
                continue
            if progress:progress(dict(stage=1,state='finished',count=len(support),bound=best_bound,proven=details['l0_optimal_proven']))
            return values,support,details
        if not positive or values is None:return None,None,details
        if time_limit is not None and time.perf_counter()-began>=time_limit:return None,None,details
        # Globally valid tangent planes of ||v_g|| <= radius_g.
        expression=problem.matrix@values
        v=np.maximum(np.maximum(problem.lower-expression,expression-problem.upper),0)/problem.widths
        additions,rhs=cone_planes(problem,f,v,nv)
        if not additions:
            details['stage1_status']='uncertified_master_candidate';return None,None,details
        if engine:engine.add(additions,rhs)
        matrix=sparse.vstack([matrix,*additions],format='csr');L=np.r_[L,np.full(len(rhs),-np.inf)];U=np.r_[U,rhs]
        cuts.extend(additions);cut_rhs.extend(rhs)


def scip_l0(problem,*,form='indicator',progress=None,time_limit=None,tighten=True,
            initial_values=None,memory_limit_mb=None,strengthen=True,linearize_zero=True):
    from pyscipopt import Model,quicksum,SCIP_EVENTTYPE,Eventhdlr
    began=time.perf_counter();f=formulation(problem,tighten=tighten,linearize_zero=linearize_zero);d=len(problem.original)
    model=Model('audited_l0_'+form);model.hideOutput()
    model.setParams({'parallel/maxnthreads':1,'lp/threads':1,'limits/gap':0.,'limits/absgap':0.,
                     'numerics/feastol':1e-8,'numerics/epsilon':1e-12,'display/verblevel':0})
    model.setParam('nlpi/ipopt/optfile',str(Path(__file__).with_name('ipopt_amd.opt')))
    if time_limit is not None:model.setParam('limits/time',time_limit)
    if memory_limit_mb is not None:model.setParam('limits/memory',float(memory_limit_mb))
    y=[model.addVar(f'delta_{i}',lb=float(f.lo[i]),ub=float(f.hi[i])) for i in range(d)]
    z=[model.addVar(f'edited_{i}',vtype='B') for i in range(d)]
    for i in range(d):
        if form=='indicator':
            model.addConsIndicator(y[i]<=0,binvar=z[i],activeone=False)
            model.addConsIndicator(-y[i]<=0,binvar=z[i],activeone=False)
        elif form=='big_m':
            lb=min(f.lo[i],-1e-6) if strengthen else f.lo[i]
            ub=max(f.hi[i],1e-6) if strengthen else f.hi[i]
            model.addCons(y[i]>=float(lb)*z[i]);model.addCons(y[i]<=float(ub)*z[i])
        else:raise ValueError('unknown SCIP formulation')
    if strengthen:
        cover,cover_lb=activation_cuts(problem)
        for j,bound in enumerate(cover_lb):
            a,b=cover.indptr[j:j+2]
            model.addCons(quicksum(float(c)*z[int(i)] for c,i in zip(cover.data[a:b],cover.indices[a:b]))>=float(bound))
    v=[]
    for j in range(f.matrix.shape[0]):
        a,b=f.matrix.indptr[j:j+2]
        expr=quicksum(float(c)*y[int(i)] for c,i in zip(f.matrix.data[a:b],f.matrix.indices[a:b]))
        if problem.k_tolerance==0 and linearize_zero:
            model.addCons(expr>=float(f.lower[j]));model.addCons(expr<=float(f.upper[j]))
        else:
            t=model.addVar(f'violation_{j}',lb=0.,ub=float(f.radius[problem.groups[j]]) if strengthen else None);v.append(t)
            model.addCons(t>=float(f.lower[j])-expr);model.addCons(t>=expr-float(f.upper[j]))
    if v:
        for g in np.flatnonzero(f.counts):
            members=np.flatnonzero(problem.groups==g)
            model.addCons(quicksum(v[int(j)]**2/len(members) for j in members)**0.5<=problem.k_tolerance)
    model.setObjective(quicksum(z),'minimize')
    class Observer(Eventhdlr):
        last=0.
        def eventinit(self):self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED|SCIP_EVENTTYPE.BESTSOLFOUND,self)
        def eventexit(self):self.model.dropEvent(SCIP_EVENTTYPE.NODESOLVED|SCIP_EVENTTYPE.BESTSOLFOUND,self)
        def eventexec(self,event):
            now=time.monotonic()
            if progress and now-self.last>=10:
                self.last=now
                progress(dict(stage=1,state='searching',backend='SCIP-'+form,nodes=self.model.getNNodes(),
                    lower_bound=self.model.getDualbound(),upper_bound=self.model.getPrimalbound(),gap=self.model.getGap()))
    model.includeEventhdlr(Observer(),'audit_observer','record integer search bounds')
    seed_stored=None
    if initial_values is not None:
        if not certificate(problem,initial_values)['feasible']:
            raise ValueError('initial MIP solution must pass raw feasibility checks')
        delta=(initial_values-problem.original)/problem.scale
        seed=model.createSol()
        for i in range(d):
            model.setSolVal(seed,y[i],float(delta[i]))
            model.setSolVal(seed,z[i],float(delta[i]!=0.))
        if v:
            activity=f.matrix@delta
            residual=np.maximum(np.maximum(f.lower-activity,activity-f.upper),0.)
            for j,variable in enumerate(v):model.setSolVal(seed,variable,float(residual[j]))
        seed_stored=bool(model.addSol(seed))
    if progress:progress(dict(stage=1,state='started',backend='SCIP-'+form))
    model.optimize()
    details=dict(solver='SCIP-'+form,stage1_status=str(model.getStatus()),stage1_runtime_s=time.perf_counter()-began,
                 stage1_bound=float(model.getDualbound()),nodes=model.getNNodes(),
                 stage1_gap=float(model.getGap()),initial_mip_solution_stored=seed_stored,
                 l0_optimal_proven=False,stage2_status='not_run',stage2_runtime_s=0.)
    if model.getBestSol() is None:return None,None,details
    sol=model.getBestSol()
    values,support,proof=projected_solution(problem,[model.getSolVal(sol,t) for t in y],[model.getSolVal(sol,t) for t in z])
    details.update(first_stage_certificate=proof,count_optimum=len(support) if support is not None else None)
    if values is None or not proof['feasible']:return None,None,details
    details['l0_optimal_proven']=_integer_proven(details['stage1_bound'],len(support))
    if progress:progress(dict(stage=1,state='finished',count=len(support),bound=details['stage1_bound'],proven=details['l0_optimal_proven']))
    return values,support,details


def continuous_candidate(problem,support,*,linearize_zero=True):
    support=np.asarray(support,dtype=int)
    f=formulation(problem,tighten=False,linearize_zero=linearize_zero);a=f.matrix[:,support].tocsr();k=len(support)
    if problem.k_tolerance==0 and linearize_zero:
        eye=sparse.eye(k,format='csr');zero=sparse.csr_matrix((len(f.lower),k))
        A=sparse.vstack([sparse.hstack([a,zero]),sparse.hstack([-a,zero]),
            sparse.hstack([eye,-eye]),sparse.hstack([-eye,-eye])],format='csr')
        rhs=np.r_[f.upper,-f.lower,np.zeros(2*k)]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected')
            result=linprog(np.r_[np.zeros(k),np.ones(k)],A_ub=A,b_ub=rhs,
                bounds=list(zip(f.lo[support],f.hi[support]))+[(0,None)]*k,method='highs',
                options=dict(threads=1,primal_feasibility_tolerance=1e-8,dual_feasibility_tolerance=1e-8))
        status=str(result.message);delta=None if result.x is None else result.x[:k]
        optimal=result.status==0
    else:
        u=cp.Variable(k);v=cp.Variable(len(f.lower),nonneg=True)
        constraints=[u>=f.lo[support],u<=f.hi[support],v>=f.lower-a@u,v>=a@u-f.upper]
        for g in np.flatnonzero(f.counts):
            members=np.flatnonzero(problem.groups==g)
            constraints.append(cp.norm(v[members],2)<=f.radius[g])
        model=cp.Problem(cp.Minimize(cp.norm1(u)),constraints)
        model.solve(solver='CLARABEL',max_threads=1,tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-8,max_iter=500)
        status=str(model.status);delta=u.value;optimal=model.status==cp.OPTIMAL
    if delta is None:return None,status,optimal
    candidate=problem.original.copy()
    candidate[support]+=problem.scale[support]*np.asarray(delta).ravel()
    return candidate,status,optimal


def support_l1(problem,incumbent,support,*,linearize_zero=True):
    """Optimize only the supplied support; retain certified incumbent on failure."""
    began=time.perf_counter();support=np.asarray(support,dtype=int)
    proof=certificate(problem,incumbent)
    if not proof['feasible']:raise ValueError('uncertified L0 incumbent cannot seed stage two')
    details=dict(stage2_scope='fixed_stage1_support',stage2_l1_optimal=False)
    if not len(support):
        return incumbent.copy(),dict(details,stage2_status='optimal',stage2_l1_optimal=True,stage2_runtime_s=0.)
    f=formulation(problem,tighten=False,linearize_zero=linearize_zero);a=f.matrix[:,support].tocsr();k=len(support)
    movement_before=float(abs((incumbent-problem.original)/problem.scale).sum())
    # A constraint group untouched by this support may already be feasible only
    # within the declared RMS tolerance. Do not ask a strict model to optimize it.
    if problem.k_tolerance>0:
        touched=np.diff(a.indptr)>0
        v=np.maximum(np.maximum(f.lower,-f.upper),0)
        constant_energy=np.bincount(problem.groups,weights=np.where(touched,0.,v*v),minlength=len(f.counts))
        if np.any(constant_energy>f.counts*problem.k_tolerance**2+1e-12):
            return incumbent.copy(),dict(details,stage2_status='incumbent_retained_constant_tolerance',stage2_runtime_s=time.perf_counter()-began)
    try:
        candidate,status,optimal=continuous_candidate(problem,support,linearize_zero=linearize_zero)
        if candidate is not None:
            after=float(abs((candidate-problem.original)/problem.scale).sum())
            check=certificate(problem,candidate)
            if check['feasible'] and after<=movement_before+1e-7*max(1,movement_before):
                return candidate,dict(details,stage2_status=status,stage2_l1_optimal=optimal,
                    stage2_runtime_s=time.perf_counter()-began,final_certificate=check)
        details['stage2_solver_status']=status
    except (cp.error.SolverError,ValueError,RuntimeError) as error:
        details['stage2_solver_error']=type(error).__name__+': '+str(error)
    return incumbent.copy(),dict(details,stage2_status='incumbent_retained',stage2_runtime_s=time.perf_counter()-began,
        final_certificate=proof)


def z3_l0(problem,*,progress=None,time_limit=None,tighten=True):
    """K=0 alternative: exact rational LRA with unit-cost soft unchanged cells."""
    if problem.k_tolerance!=0:raise ValueError('MaxSMT LRA route is only equivalent for K=0')
    import z3
    began=time.perf_counter();f=formulation(problem,tighten=tighten);n=len(problem.original)
    def rational(value):
        a,b=float(value).as_integer_ratio()
        return z3.RealVal(str(a)+'/'+str(b))
    model=z3.Optimize();model.set(maxsat_engine='maxres')
    if time_limit is not None:model.set(timeout=max(1,int(time_limit*1000)))
    y=[z3.Real('delta_'+str(i)) for i in range(n)]
    for i in range(n):model.add(y[i]>=rational(f.lo[i]),y[i]<=rational(f.hi[i]))
    for j in range(f.matrix.shape[0]):
        a,b=f.matrix.indptr[j:j+2]
        expr=z3.Sum([rational(c)*y[int(i)] for c,i in zip(f.matrix.data[a:b],f.matrix.indices[a:b])])
        model.add(expr>=rational(f.lower[j]),expr<=rational(f.upper[j]))
    handles=[model.add_soft(variable==0,1,id='L0') for variable in y]
    if progress:progress(dict(stage=1,state='started',backend='Z3-MaxSMT'))
    status=model.check()
    details=dict(solver='Z3-MaxSMT',stage1_status=str(status),stage1_runtime_s=time.perf_counter()-began,
                 l0_optimal_proven=False,stage2_status='not_run',stage2_runtime_s=0.,stage1_bound=None)
    try:
        sol=model.model();fraction=[sol.eval(variable,model_completion=True).as_fraction() for variable in y]
        support=np.array([i for i,v in enumerate(fraction) if v],dtype=int)
        values=problem.original.copy();values[support]+=problem.scale[support]*np.array([float(fraction[i]) for i in support])
        lower=model.lower(handles[0])
        bound=(float(lower.as_long()) if z3.is_int_value(lower) else
               (float(lower.as_fraction()) if z3.is_rational_value(lower) else None))
        proof=certificate(problem,values)
        details.update(first_stage_certificate=proof,stage1_bound=bound,count_optimum=len(support))
        details['l0_optimal_proven']=bool(status==z3.sat and proof['feasible'] and _integer_proven(bound,len(support)))
        return (values,support,details) if proof['feasible'] else (None,None,details)
    except (z3.Z3Exception,AttributeError,ValueError):
        return None,None,details


def solve(problem,*,backend='highs',progress=None,time_limit=None,tighten=True):
    start=time.perf_counter()
    if certificate(problem,problem.original)['feasible']:
        return problem.original.copy(),'optimal',dict(implementation=VERSION,solver=backend,
            stage1_status='optimal',stage1_runtime_s=0.,stage1_bound=0.,count_optimum=0,l0_optimal_proven=True,
            stage2_status='optimal',stage2_runtime_s=0.,stage2_l1_optimal=True,lexicographic_optimal_reported=False,
            stage2_scope='fixed_stage1_support',total_solver_runtime_s=time.perf_counter()-start)
    if backend in ('highs','highs_persistent'):
        values,support,details=highs_l0(problem,progress=progress,time_limit=time_limit,tighten=tighten,persistent=backend=='highs_persistent')
    elif backend in ('scip_indicator','scip_big_m'):
        values,support,details=scip_l0(problem,form=backend.removeprefix('scip_'),progress=progress,time_limit=time_limit,tighten=tighten)
    elif backend=='z3':values,support,details=z3_l0(problem,progress=progress,time_limit=time_limit,tighten=tighten)
    else:raise ValueError('unknown MISOCP backend')
    details.update(implementation=VERSION,lexicographic_optimal_reported=False,stage2_scope='fixed_stage1_support')
    if values is None:return None,'stage1_uncertified',details
    if not details['l0_optimal_proven']:
        # Diagnostic time limits never masquerade as optimal results.
        return values,'feasible_unproven',details
    if progress:progress(dict(stage=2,state='started',support_fixed=True,support_size=len(support)))
    values,polish=support_l1(problem,values,support);details.update(polish)
    check=certificate(problem,values)
    details.update(final_certificate=check,total_solver_runtime_s=time.perf_counter()-start)
    if not check['feasible']:raise RuntimeError('stage-two invariant broken: certified incumbent lost')
    if progress:progress(dict(stage=2,state='finished',status=details['stage2_status'],feasible=True))
    return values,'optimal_l0',details


def solve_limited(problem,*,time_limit=None,progress=None,memory_limit_mb=16384.):
    """Direct RMS MISOCP followed by L1 optimization on its returned support.

    No external initial solution, propagated bounds, support cuts, or K=0
    linearization. Native solver presolve and heuristics remain enabled.
    Normal limits without an incumbent return no repair; exceptions propagate.
    """
    began=time.perf_counter()
    values,support,details=scip_l0(problem,form='big_m',progress=progress,
        time_limit=time_limit,memory_limit_mb=memory_limit_mb,
        initial_values=None,tighten=False,strengthen=False,linearize_zero=False)
    details.update(implementation=VERSION,lexicographic_optimal_reported=False,
        limited_policy='direct_rms_fixed_support_v1',
        manual_initial_solution=False,manual_bound_tightening=False,
        manual_support_cuts=False,zero_budget_linearization=False,
        stage2_scope='fixed_stage1_support',mip_time_limit_s=time_limit,
        candidate_source='integer_solver')
    if values is None:return None,'no_feasible_incumbent',details
    details['incumbent_support_size']=len(support)
    if not details['l0_optimal_proven']:details['count_optimum']=None
    bound=details.get('stage1_bound');upper=len(support)
    details['incumbent_gap']=(max(0.,upper-bound)/max(1.,abs(upper))
        if bound is not None and math.isfinite(bound) and bound<=upper+1e-5 else None)
    if progress:progress(dict(stage=2,state='started',support_fixed=True,support_size=len(support)))
    values,polish=support_l1(problem,values,support,linearize_zero=False);details.update(polish)
    check=certificate(problem,values)
    if not check['feasible']:raise RuntimeError('limited MISOCP lost its certified incumbent')
    details.update(final_certificate=check,total_solver_runtime_s=time.perf_counter()-began)
    status='optimal_l0' if details['l0_optimal_proven'] else 'feasible_unproven'
    if progress:progress(dict(stage=2,state='finished',status=status,feasible=True))
    return values,status,details
