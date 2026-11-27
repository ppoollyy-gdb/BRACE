"""L1-SOCP and cell-first MISOCP baselines, including shared model utilities.

The baseline implementations intentionally live together: ``Problem`` is the
common input representation, ``solve_l1_socp`` is the continuous L1 baseline,
and ``solve_cell_first_misocp`` is the cell-count-first mixed-integer baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from pathlib import Path
import time

import cvxpy as cp
import numpy as np

RMS_CERT_TOL = 1e-5
DOMAIN_CERT_TOL = 1e-6
CERTIFICATION_PROTOCOL = "rms_1e-5_v1"
L1_SOLVER_TOL = 1e-7  # Production default; isolated precision probes may override.


def budget_is_valid(energy, cap, counts, k):
    """RMS-equivalent absolute tolerance; never alter the model's K/budget.

    For independent batches this is exactly RMS <= K + tol. For carry
    windows, only the current window's share of numerical slack is allowed;
    actual spending (including tiny excess) remains in the cumulative ledger.
    """
    slack = np.asarray(counts) * (2 * k * RMS_CERT_TOL + RMS_CERT_TOL**2)
    return bool(np.all(np.asarray(energy) <= np.asarray(cap) + slack))


@dataclass
class Problem:
    """Repair problem in flattened cell coordinates.

    Each matrix row defines one affine expression. Rows sharing a ``group``
    have a normalized RMS violation budget ``k_tolerance``.
    """

    original: np.ndarray
    clean: np.ndarray
    matrix: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    groups: np.ndarray
    variable_lower: np.ndarray
    variable_upper: np.ndarray
    scale: np.ndarray
    error_mask: np.ndarray
    attribute_edit_cost: np.ndarray
    k_tolerance: float
    n: int
    m: int
    scenario: str

    @property
    def widths(self) -> np.ndarray:
        return self.upper - self.lower

    @property
    def group_ids(self) -> np.ndarray:
        return np.unique(self.groups)


def _build_constraints(
    problem: Problem,
    *,
    mixed_integer: bool,
    budget_by_group: np.ndarray | None = None,
    zero_budget_linear: bool = False,
):
    """Build variable-domain, interval, RMS, and optional activation constraints."""
    d = problem.original.size
    q = problem.matrix.shape[0]
    repaired = cp.Variable(d)
    movement = cp.Variable(d, nonneg=True)
    selected = cp.Variable(d, boolean=True) if mixed_integer else None

    constraints = [
        repaired >= problem.variable_lower,
        repaired <= problem.variable_upper,
        movement >= repaired - problem.original,
        movement >= problem.original - repaired,
    ]
    if zero_budget_linear:
        zero_budget = (problem.k_tolerance == 0 if budget_by_group is None
                       else np.all(np.asarray(budget_by_group) == 0))
        if not zero_budget:
            raise ValueError("linear interval formulation requires exactly zero RMS budgets")
        constraints.extend([
            cp.multiply(1.0 / problem.widths, problem.lower - problem.matrix @ repaired) <= 0,
            cp.multiply(1.0 / problem.widths, problem.matrix @ repaired - problem.upper) <= 0,
        ])
    else:
        violation = cp.Variable(q, nonneg=True)
        constraints.extend([violation >= cp.multiply(
            1.0 / problem.widths,
            problem.lower - problem.matrix @ repaired,
        ),
        violation >= cp.multiply(
            1.0 / problem.widths,
            problem.matrix @ repaired - problem.upper,
        ),
        ])
        for group in problem.group_ids:
            members = np.flatnonzero(problem.groups == group)
            radius = (
                np.sqrt(budget_by_group[group])
                if budget_by_group is not None
                else np.sqrt(members.size) * problem.k_tolerance
            )
            constraints.append(cp.norm(violation[members], 2) <= radius)

    if selected is not None:
        lower_delta = problem.variable_lower - problem.original
        upper_delta = problem.variable_upper - problem.original
        constraints.extend((
            repaired - problem.original >= cp.multiply(lower_delta, selected),
            repaired - problem.original <= cp.multiply(upper_delta, selected),
        ))
    return repaired, movement, selected, constraints


def _clarabel_info(model: cp.Problem) -> dict:
    """Retain native termination/residual information even if CVXPY rejects it."""
    cached = model._solver_cache.get("CLARABEL")
    if cached is None:
        return {}
    info = cached.get_info()
    result = {"status": str(info.status), "iterations": int(info.iterations)}
    for key in ("cost_primal", "cost_dual", "res_primal", "res_dual", "gap_abs",
                "gap_rel", "solve_time", "mu", "sigma", "step_length"):
        value = getattr(info, key, None)
        if value is not None:
            result[key] = float(value)
    return result


def solve_l1_socp(
    problem: Problem,
    *,
    support: set[int] | None = None,
    budget_by_group: np.ndarray | None = None,
    diagnostics: dict | None = None,
    zero_budget_linear: bool = False,
    verbose: bool = False,
):
    """Minimize normalized absolute movement under the supplied RMS budgets.

    ``support`` optionally fixes cells outside the support to their input
    values. Clarabel is pinned to one thread for reproducible baseline timing.
    ``zero_budget_linear`` opts into the exactly equivalent K=0 interval LP
    for diagnosis; the default SOCP representation remains unchanged.
    """
    repaired, movement, _, constraints = _build_constraints(
        problem, mixed_integer=False, budget_by_group=budget_by_group,
        zero_budget_linear=zero_budget_linear,
    )
    if support is not None:
        fixed = sorted(set(range(problem.original.size)) - support)
        if fixed:
            constraints.append(repaired[fixed] == problem.original[fixed])

    objective = cp.sum(cp.multiply(1.0 / problem.scale, movement))
    model = cp.Problem(cp.Minimize(objective), constraints)
    settings = dict(tol_gap_abs=L1_SOLVER_TOL, tol_gap_rel=L1_SOLVER_TOL,
                    tol_feas=L1_SOLVER_TOL, max_iter=500)
    event = dict(
        variables=int(problem.original.size),
        constraints=int(problem.matrix.shape[0]),
        solver="CLARABEL",
        threads=1,
        settings=settings,
        formulation="linear_zero_budget" if zero_budget_linear else "socp",
    )
    if diagnostics is not None:
        diagnostics["solver_calls"] = diagnostics.get("solver_calls", 0) + 1
    try:
        model.solve(solver="CLARABEL", max_threads=1, warm_start=False,
                    verbose=verbose, **settings)
    except cp.error.SolverError as error:
        event.update(status="SolverError", error=str(error))
        event.update(_clarabel_info(model))
        if diagnostics is not None:
            diagnostics["solver_numeric_errors"] = diagnostics.get("solver_numeric_errors", 0) + 1
            diagnostics.setdefault("solver_events", []).append(event)
        logging.getLogger(__name__).error("L1 solver failed: %s", event)
        return None, "solver_numerical_failure"

    if diagnostics is not None:
        event.update(_clarabel_info(model))
        event["cvxpy_status"] = str(model.status)
        event["compilation_time_s"] = model.compilation_time

    if model.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        if diagnostics is not None:
            event.setdefault("status", str(model.status))
            diagnostics.setdefault("solver_events", []).append(event)
            key = (
                "solver_infeasible_calls"
                if model.status in {cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE}
                else "solver_other_failures"
            )
            diagnostics[key] = diagnostics.get(key, 0) + 1
        return None, model.status

    values = np.asarray(repaired.value).reshape(-1)
    expression = problem.matrix @ values
    violation = np.maximum(
        np.maximum(problem.lower - expression, expression - problem.upper), 0
    ) / problem.widths
    group_count = np.bincount(problem.groups)
    cap = (
        group_count * problem.k_tolerance**2
        if budget_by_group is None
        else budget_by_group
    )
    energy = np.bincount(
        problem.groups, weights=violation * violation, minlength=len(cap)
    )
    valid = (
        np.isfinite(values).all()
        and budget_is_valid(energy, cap, group_count, problem.k_tolerance)
        and np.all(values >= problem.variable_lower - DOMAIN_CERT_TOL)
        and np.all(values <= problem.variable_upper + DOMAIN_CERT_TOL)
    )
    if support is not None:
        valid = valid and np.all(np.abs(values[fixed] - problem.original[fixed]) <= 1e-6)
    if not valid:
        event.update(native_status=event.get("status"),
                     status="solver_solution_uncertified", certified=False,
                     max_budget_excess=float(np.max(energy-cap, initial=0)),
                     max_lower_domain_excess=float(np.max(problem.variable_lower-values, initial=0)),
                     max_upper_domain_excess=float(np.max(values-problem.variable_upper, initial=0)))
        if diagnostics is not None:
            diagnostics["solver_certification_failures"] = (
                diagnostics.get("solver_certification_failures", 0) + 1
            )
            diagnostics.setdefault("solver_events", []).append(event)
        if problem.k_tolerance == 0 and not zero_budget_linear:
            # Same mathematical K=0 problem, not tighter solver settings.
            # Avoid a degenerate zero-radius SOC only after certification fails.
            if diagnostics is not None:
                diagnostics["zero_budget_linear_retry"] = True
            return solve_l1_socp(problem, support=support,
                                 budget_by_group=budget_by_group,
                                 diagnostics=diagnostics, zero_budget_linear=True,
                                 verbose=verbose)
        return None, "solver_solution_uncertified"
    if diagnostics is not None:
        event.update(certified=True, objective=float(model.value))
        diagnostics.setdefault("solver_events", []).append(event)
    return values, model.status


def solve_support_l1(problem: Problem, support: set[int], *, budget_by_group=None,
                     diagnostics: dict | None = None):
    """Eliminate all non-support variables at dirty values, then solve jointly.

    Keeps every constraint row/group, including rows with no free variable.
    The public full-window L1 baseline is unchanged. Returned values are
    certified in the original full coordinates as well as the reduced model.
    """
    indices = np.asarray(sorted(support), dtype=int)
    if np.any(indices < 0) or np.any(indices >= problem.original.size):
        raise ValueError("support contains an out-of-range cell")
    values = problem.original.copy()
    status = "support_fixed_original"
    if len(indices):
        matrix = problem.matrix[:, indices]
        fixed = problem.matrix @ problem.original - matrix @ problem.original[indices]
        reduced = replace(problem, original=problem.original[indices], clean=problem.clean[indices],
                          matrix=matrix, lower=problem.lower-fixed, upper=problem.upper-fixed,
                          variable_lower=problem.variable_lower[indices],
                          variable_upper=problem.variable_upper[indices], scale=problem.scale[indices],
                          error_mask=problem.error_mask[indices],
                          attribute_edit_cost=problem.attribute_edit_cost[indices],
                          n=1, m=len(indices), scenario=problem.scenario+":fixed_support")
        result, status = solve_l1_socp(reduced, budget_by_group=budget_by_group,
                                      diagnostics=diagnostics)
        if result is None:
            return None, status
        values[indices] = result
    expression = problem.matrix @ values
    violation = np.maximum(np.maximum(problem.lower-expression, expression-problem.upper), 0)/problem.widths
    count = np.bincount(problem.groups, minlength=(len(budget_by_group)
                        if budget_by_group is not None else 0))
    cap = count*problem.k_tolerance**2 if budget_by_group is None else budget_by_group
    energy = np.bincount(problem.groups, weights=violation**2, minlength=len(cap))
    valid = (np.isfinite(values).all() and budget_is_valid(energy, cap, count, problem.k_tolerance)
             and np.all(values >= problem.variable_lower-1e-6)
             and np.all(values <= problem.variable_upper+1e-6))
    if problem.k_tolerance == 0:
        valid = valid and np.all(energy[count > 0] <= count[count > 0]*RMS_CERT_TOL**2)
    if not valid:
        return None, "support_full_certificate_failed"
    return values, status


def solve_cell_first_misocp(
    problem: Problem,
    *,
    count_only: bool = False,
    warm_start: bool = False,
    edit_cost: np.ndarray | None = None,
    progress_callback=None,
    verbose: bool = False,
    solver: str = "ECOS_BB",
    time_limit_s: float | None = None,
    zero_budget_linear: bool | None = None,
    scip_nlp_ordering: str = "default",
):
    """Minimize changed-cell count, then normalized L1 movement.

    ``count_only`` stops after the minimum-cardinality first stage. Otherwise,
    the second independently constructed MISOCP fixes the optimal count and
    minimizes L1 movement. ``solver`` changes only the backend, not the model.
    ``warm_start`` supplies primal values where the backend accepts them;
    it does not reuse a branch-and-bound tree.
    At K=0 the default uses the mathematically equivalent linear interval
    constraints, avoiding squared-cone tolerance artifacts in some backends.
    ``scip_nlp_ordering='amd'`` changes only IPOPT/MUMPS ordering to avoid a
    reported METIS crash path; it does not disable heuristics or relax gaps.
    Returns ``(repaired, status, details)`` with per-stage timing/status.
    """
    if solver not in {"ECOS_BB", "SCIP", "GUROBI", "MOSEK"}:
        raise ValueError("unsupported MISOCP backend")
    if scip_nlp_ordering not in {"default", "amd"}:
        raise ValueError("unsupported SCIP NLP ordering")
    if scip_nlp_ordering != "default" and solver != "SCIP":
        raise ValueError("SCIP NLP ordering requires the SCIP backend")
    if time_limit_s is not None and time_limit_s <= 0:
        raise ValueError("time limit must be positive")
    if zero_budget_linear is None:
        zero_budget_linear = problem.k_tolerance == 0
    options = {}
    if solver == "ECOS_BB":
        options["mi_max_iters"] = 200000
    elif solver == "SCIP":
        params = {"parallel/maxnthreads": 1, "lp/threads": 1,
                  "limits/gap": 0.0, "limits/absgap": 0.0}
        if scip_nlp_ordering == "amd":
            params["nlpi/ipopt/optfile"] = str(Path(__file__).with_name("ipopt_amd.opt"))
        if time_limit_s is not None:
            params["limits/time"] = time_limit_s
        options["scip_params"] = params
    elif solver == "GUROBI":
        options.update(Threads=1, MIPGap=0.0)
        if time_limit_s is not None:
            options["TimeLimit"] = time_limit_s
    elif solver == "MOSEK":
        params = {"MSK_IPAR_NUM_THREADS": 1}
        if time_limit_s is not None:
            params["MSK_DPAR_MIO_MAX_TIME"] = time_limit_s
        options["mosek_params"] = params
    cell_cost = np.ones(problem.original.size) if edit_cost is None else np.asarray(edit_cost)
    if cell_cost.shape != problem.original.shape:
        raise ValueError("edit_cost must have one weight per cell")

    def build_stage():
        repaired, movement, selected, constraints = _build_constraints(
            problem, mixed_integer=True, zero_budget_linear=zero_budget_linear
        )
        count = cp.sum(cp.multiply(cell_cost, selected))
        value = cp.sum(cp.multiply(1.0 / problem.scale, movement))
        return repaired, movement, selected, constraints, count, value

    details = {
        "count_only": bool(count_only),
        "warm_start": bool(warm_start),
        "stage1_runtime_s": 0.0,
        "stage2_runtime_s": 0.0,
        "stage1_status": "not_run",
        "stage2_status": "not_run",
        "count_optimum": None,
        "solver_calls": 0,
        "solver": solver,
        "formulation": "linear_zero_budget" if zero_budget_linear else "socp",
        "solver_options": options,
    }

    repaired1, _, _, constraints1, count1, _ = build_stage()
    first = cp.Problem(cp.Minimize(count1), constraints1)
    started = time.perf_counter()
    if progress_callback:
        progress_callback(dict(stage=1, state="started"))
    try:
        first.solve(solver=solver, verbose=verbose, **options)
    except Exception as exc:
        details["stage1_status"] = f"error:{type(exc).__name__}"
        details["stage1_error"] = str(exc)[:1000]
        details["stage1_runtime_s"] = time.perf_counter() - started
        return None, details["stage1_status"], details
    details["stage1_runtime_s"] = time.perf_counter() - started
    details["solver_calls"] = 1
    details["stage1_status"] = str(first.status)
    if progress_callback:
        progress_callback(dict(stage=1, state="finished", status=str(first.status),
                               runtime_s=details["stage1_runtime_s"], objective=first.value))
    if first.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        return None, first.status, details

    optimum = float(np.rint(first.value)) if edit_cost is None else float(first.value)
    details["count_optimum"] = optimum
    stage1_values = np.asarray(repaired1.value).reshape(-1).copy()
    if count_only:
        details["stage2_status"] = "not_requested"
        return stage1_values, first.status, details

    repaired2, movement2, selected2, constraints2, count2, value2 = build_stage()
    second = cp.Problem(
        cp.Minimize(value2), constraints2 + [count2 <= optimum + 1e-5]
    )
    if warm_start:
        repaired2.value = stage1_values
        movement2.value = np.abs(stage1_values - problem.original)
        selected2.value = (np.abs(stage1_values - problem.original) > 1e-6).astype(float)
    started = time.perf_counter()
    if progress_callback:
        progress_callback(dict(stage=2, state="started", stage1_count=optimum))
    try:
        second.solve(
            solver=solver, warm_start=warm_start, verbose=verbose, **options
        )
    except Exception as exc:
        details["stage2_status"] = f"error:{type(exc).__name__}"
        details["stage2_error"] = str(exc)[:1000]
        details["stage2_runtime_s"] = time.perf_counter() - started
        details["solver_calls"] = 2
        return stage1_values, details["stage2_status"], details
    details["stage2_runtime_s"] = time.perf_counter() - started
    details["solver_calls"] = 2
    details["stage2_status"] = str(second.status)
    if progress_callback:
        progress_callback(dict(stage=2, state="finished", status=str(second.status),
                               runtime_s=details["stage2_runtime_s"]))
    if second.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        return stage1_values, second.status, details
    # A second-stage optimum cannot certify lexicographic optimality if the
    # first-stage cardinality was only an incumbent (e.g. a SCIP time limit).
    status = (second.status if first.status == cp.OPTIMAL
              else cp.OPTIMAL_INACCURATE)
    return np.asarray(repaired2.value).reshape(-1), status, details


