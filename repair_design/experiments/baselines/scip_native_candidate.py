"""Experimental native SCIP lexicographic baseline; production is unchanged.

Uses normalized displacements, indicator activation, and one original model
with a certified stage-one incumbent supplied to stage two. freeTransform()
does not preserve a search tree; only the original model/solution is reused.
"""
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from .solvers import DOMAIN_CERT_TOL, budget_is_valid


def certify(problem, values):
    count = np.bincount(problem.groups)
    residual = problem.matrix@values
    violation = np.maximum(np.maximum(problem.lower-residual, residual-problem.upper), 0)/problem.widths
    energy = np.bincount(problem.groups, weights=violation**2, minlength=len(count))
    return bool(np.isfinite(values).all()
                and budget_is_valid(energy, count*problem.k_tolerance**2, count, problem.k_tolerance)
                and np.all(values >= problem.variable_lower-DOMAIN_CERT_TOL)
                and np.all(values <= problem.variable_upper+DOMAIN_CERT_TOL))


def solve_cell_first_misocp(problem, *, count_only=False, warm_start=False, edit_cost=None,
                          progress_callback=None, verbose=False, solver='SCIP',
                          time_limit_s=None, zero_budget_linear=None, scip_nlp_ordering='amd'):
    from pyscipopt import Model, quicksum
    if solver != 'SCIP' or edit_cost is not None:
        raise ValueError('experimental candidate supports unit cell count with SCIP only')
    if zero_budget_linear is False and problem.k_tolerance == 0:
        raise ValueError('candidate uses equivalent linear constraints for K=0')
    if not np.all(np.isfinite(problem.variable_lower)) or not np.all(np.isfinite(problem.variable_upper)):
        raise ValueError('finite original variable domains are required')
    d = len(problem.original)
    scale = np.asarray(problem.scale)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError('positive finite normalization scale required')
    delta_lo = (problem.variable_lower-problem.original)/scale
    delta_hi = (problem.variable_upper-problem.original)/scale
    matrix = (sparse.csr_matrix(problem.matrix)@sparse.diags(scale)).tocsr()
    base = problem.matrix@problem.original
    lower, upper = problem.lower-base, problem.upper-base
    model = Model('native_cell_first')
    if not verbose:
        model.hideOutput()
    model.setParams({'parallel/maxnthreads':1, 'lp/threads':1, 'limits/gap':0., 'limits/absgap':0.})
    if scip_nlp_ordering == 'amd':
        model.setParam('nlpi/ipopt/optfile', str(Path(__file__).with_name('ipopt_amd.opt')))
    if time_limit_s is not None:
        model.setParam('limits/time', time_limit_s)
    y = [model.addVar(f'delta_{i}', lb=float(delta_lo[i]), ub=float(delta_hi[i])) for i in range(d)]
    z = [model.addVar(f'edited_{i}', vtype='B') for i in range(d)]
    movement = [model.addVar(f'move_{i}', lb=0.) for i in range(d)]
    for i in range(d):
        model.addConsIndicator(y[i] <= 0, binvar=z[i], activeone=False)
        model.addConsIndicator(-y[i] <= 0, binvar=z[i], activeone=False)
        model.addCons(movement[i] >= y[i])
        model.addCons(movement[i] >= -y[i])
    v = []
    for j in range(matrix.shape[0]):
        begin, end = matrix.indptr[j:j+2]
        coefficients, indices = matrix.data[begin:end], matrix.indices[begin:end]
        divisor = (max(float(np.max(abs(coefficients), initial=0)), 1e-12)
                   if problem.k_tolerance == 0 else float(problem.widths[j]))
        expr = quicksum(float(a/divisor)*y[int(i)] for a,i in zip(coefficients, indices))
        if problem.k_tolerance == 0:
            model.addCons(expr >= float(lower[j]/divisor))
            model.addCons(expr <= float(upper[j]/divisor))
        else:
            violation = model.addVar(f'violation_{j}', lb=0.)
            v.append(violation)
            model.addCons(violation >= float(lower[j]/divisor)-expr)
            model.addCons(violation >= expr-float(upper[j]/divisor))
    if v:
        for group in problem.group_ids:
            members = np.flatnonzero(problem.groups == group)
            model.addCons(quicksum(v[int(j)]*v[int(j)]/len(members) for j in members)
                          <= problem.k_tolerance**2)
    count_expr = quicksum(z)
    movement_expr = quicksum(movement)
    model.setObjective(count_expr, 'minimize')
    details = dict(solver='SCIP', implementation='normalized_native_indicator_same_model_v1',
                   count_only=count_only, warm_start=True, stage1_status='not_run',
                   stage2_status='not_run', stage1_runtime_s=0., stage2_runtime_s=0.,
                   solver_calls=0, count_optimum=None, search_tree_reused=False)
    if progress_callback:
        progress_callback(dict(stage=1,state='started'))
    began = time.perf_counter()
    model.optimize()
    details.update(stage1_status=str(model.getStatus()), stage1_runtime_s=time.perf_counter()-began, solver_calls=1)
    if details['stage1_status'] != 'optimal' or model.getBestSol() is None:
        return None, details['stage1_status'], details
    solution = model.getBestSol()
    incumbent = [(variable,model.getSolVal(solution,variable)) for variable in model.getVars(transformed=False)]
    delta = np.array([model.getSolVal(solution,t) for t in y])
    binary = np.array([model.getSolVal(solution,t) for t in z])
    rounded = np.rint(binary)
    values = problem.original+scale*delta
    details.update(binary_integrality_error=float(np.max(abs(binary-rounded), initial=0)),
                   stage1_objective=float(model.getObjVal()), stage1_bound=float(model.getDualbound()),
                   stage1_raw_feasible=certify(problem,values))
    details['inactive_delta_max'] = float(np.max(abs(delta[rounded == 0]), initial=0))
    if (details['binary_integrality_error'] > 1e-6 or details['inactive_delta_max'] > 1e-8
            or not details['stage1_raw_feasible']):
        return None, 'stage1_incumbent_uncertified', details
    optimum = int(rounded.sum())
    details['count_optimum'] = optimum
    if progress_callback:
        progress_callback(dict(stage=1,state='finished',status='optimal',objective=optimum))
    if count_only:
        details['stage2_status'] = 'not_requested'
        return values, 'optimal', details
    model.freeTransform()
    model.addCons(count_expr == optimum)
    model.setObjective(movement_expr, 'minimize')
    seed = model.createSol()
    # Indicator constraints introduce original slack variables as well. Copy
    # them too; seeding only the user variables is not a complete incumbent.
    for variable,value in incumbent:
        model.setSolVal(seed,variable,value)
    for i in range(d):
        model.setSolVal(seed,y[i],float(delta[i]))
        model.setSolVal(seed,z[i],float(rounded[i]))
        model.setSolVal(seed,movement[i],float(abs(delta[i])))
    if v:
        expression = problem.matrix@values
        residual = np.maximum(np.maximum(problem.lower-expression, expression-problem.upper),0)/problem.widths
        for j,t in enumerate(v):
            model.setSolVal(seed,t,float(residual[j]))
    details['stage2_seed_accepted'] = bool(model.checkSol(seed,printreason=verbose,original=True))
    if not details['stage2_seed_accepted']:
        model.freeSol(seed)
        return None, 'stage2_incumbent_rejected', details
    # addSol=False may mean an identical/better incumbent is already stored;
    # its return value is not a feasibility certificate.
    details['stage2_seed_stored'] = bool(model.addSol(seed))
    if progress_callback:
        progress_callback(dict(stage=2,state='started',stage1_count=optimum))
    began = time.perf_counter()
    model.optimize()
    details.update(stage2_status=str(model.getStatus()),stage2_runtime_s=time.perf_counter()-began,solver_calls=2)
    if progress_callback:
        progress_callback(dict(stage=2,state='finished',status=details['stage2_status']))
    if details['stage2_status'] != 'optimal' or model.getBestSol() is None:
        return None, 'stage2_optimality_not_proven', details
    solution = model.getBestSol()
    values = problem.original+scale*np.array([model.getSolVal(solution,t) for t in y])
    details['externally_feasible'] = certify(problem,values)
    details['movement_objective'] = float(model.getObjVal())
    details['reported_changed_cells'] = int(np.count_nonzero(abs((values-problem.original)/scale)>1e-4))
    if not details['externally_feasible']:
        return None, 'external_certification_failed', details
    return values, 'optimal', details
