"""Run optimizer baselines and the greedy method on portable dataset cases.

Each batch owns constraints by their latest row (the row with maximum lag).
Earlier-row terms use the preceding repaired halo. Optimizer baselines have
independent per-batch RMS budgets. The explicitly named ``ours_carry`` method
retains unused per-template energy for subsequent batches and checks the same
final global RMS requirement.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import replace
import json
import mmap
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy import sparse

from ..baselines.solvers import Problem, solve_cell_first_misocp, solve_l1_socp, solve_support_l1
from ..baselines.solvers import RMS_CERT_TOL, CERTIFICATION_PROTOCOL, budget_is_valid


ROOT = Path(__file__).resolve().parents[2]
MODULE = "repair_design.experiments.runners.portable_baseline_runs"
DEFAULT_CASES = {
    "swat": ROOT / "dataset/output/SWaT_Normal_v1_all_mixed3_d0p05_s0",
    "wadi": ROOT / "dataset/output/WADI_14days_all_mixed3_d0p05_s0",
}
DEFAULT_RESULTS = ROOT / "results/portable_baseline_runs"
CHANGE_THRESHOLD = 1e-4
VISIBLE_METRICS = "constraint_visible_v1"
LEGACY_METRICS = "all_injected_v1"
GREEDY_OPTIONS = dict(
    movement_weight=1e-3, coordinate_sweeps=1, coordinate_policy="affected",
    prune_support=False, shrink=True, shortlist_fraction=0.25, shortlist_max=256,
    weight_refresh_interval=5, cache_candidate_scores=True,
    lazy_candidate_bounds=True, binary_shrink=True, shrink_restore_first=True,
    recovery_stationary_screen=True, batch_stationary_screen=True,
    compiled_delta=True,
)
GREEDY_VARIANTS = {
    "baseline": {},
    "all_selected": {"coordinate_policy": "all"},
    "feasibility_first": {"movement_weight": 0.0},
    "all_selected_feasibility": {"coordinate_policy": "all", "movement_weight": 0.0},
    "periodic_all": {"global_coordinate_interval": 8},
    "support_joint": {},
    "all_selected_support_joint": {"coordinate_policy": "all"},
    # Opt-in full-data candidates; existing variants/defaults stay unchanged.
    "priority_sparse": {"coordinate_policy": "all", "stall_recovery_sweeps": 200,
                        "stall_recovery_max_total": 200,
                        "stall_recovery_order": "dynamic_gain",
                        "actionable_candidates_only": True},
    "priority_fast": {"coordinate_policy": "all", "stall_recovery_sweeps": 200,
                      "stall_recovery_max_total": 200,
                      "stall_recovery_order": "dynamic_gain",
                      "actionable_candidates_only": True},
}
SUPPORT_JOINT_VARIANTS = frozenset(("support_joint", "all_selected_support_joint"))


def _extract_case_sections(path: Path) -> dict:
    """Extract only small top-level sections with one scan of a large JSON file."""
    keys = ("shape", "columns", "normalization", "evaluation_conventions",
            "constraint_templates")
    pattern = re.compile(rb'\n  "(shape|columns|normalization|evaluation_conventions|constraint_templates)"\s*:')
    result = {}
    with path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            matches = list(pattern.finditer(data))
            for match in matches:
                key = match.group(1).decode()
                pos = match.end()
                while data[pos] in b" \t\r\n":
                    pos += 1
                start = pos
                opening = data[pos]
                if opening not in (ord("{"), ord("[")):
                    end = data.find(b"\n", pos)
                    result[key] = json.loads(data[start:end])
                    continue
                stack = [ord("}") if opening == ord("{") else ord("]")]
                in_string = False
                escaped = False
                pos += 1
                while stack:
                    char = data[pos]
                    if in_string:
                        if escaped:
                            escaped = False
                        elif char == ord("\\"):
                            escaped = True
                        elif char == ord('"'):
                            in_string = False
                    elif char == ord('"'):
                        in_string = True
                    elif char == ord("{"):
                        stack.append(ord("}"))
                    elif char == ord("["):
                        stack.append(ord("]"))
                    elif char in (ord("}"), ord("]")):
                        if char != stack[-1]:
                            raise ValueError(f"malformed JSON value for {key}")
                        stack.pop()
                    pos += 1
                result[key] = json.loads(data[start:pos])
    missing = set(keys) - result.keys()
    if missing:
        raise KeyError(f"missing portable case fields: {sorted(missing)}")
    return result


def _load_case(case_dir: Path) -> dict:
    manifest_path = case_dir / "constraints.json"
    sections = _extract_case_sections(manifest_path)
    document = {
        "shape": sections["shape"],
        "normalization": sections["normalization"],
        "evaluation": sections["evaluation_conventions"],
        "templates": sections["constraint_templates"],
        "columns": sections["columns"],
        "manifest_path": manifest_path,
    }
    document["dirty_path"] = case_dir / "dirty.csv"
    document["clean_path"] = case_dir / "clean.csv"
    if not document["dirty_path"].is_file() or not document["clean_path"].is_file():
        raise FileNotFoundError(f"dirty.csv/clean.csv missing in {case_dir}")
    return document


def _make_batch_problem(case: dict, dirty: np.ndarray, clean: np.ndarray,
                        start: int, halo: dict[int, np.ndarray], k: float) -> Problem:
    rows, m = dirty.shape
    stop = start + rows
    counts = [max(0, stop - max(start, max(int(term["lag"]) for term in t["terms"])))
              for t in case["templates"]]
    q = sum(counts)
    nnz = sum(count * len(template["terms"])
              for count, template in zip(counts, case["templates"]))
    row_idx = np.empty(nnz, dtype=np.int32)
    col_idx = np.empty(nnz, dtype=np.int32)
    values = np.empty(nnz, dtype=float)
    lower = np.empty(q, dtype=float)
    upper = np.empty(q, dtype=float)
    groups = np.empty(q, dtype=np.int32)
    row_cursor = 0
    nnz_cursor = 0
    variable_lower = np.asarray(case["evaluation"]["variable_bounds_original_units"]["lower"])
    variable_upper = np.asarray(case["evaluation"]["variable_bounds_original_units"]["upper"])
    for count, template in zip(counts, case["templates"]):
        if not count:
            continue
        terms = template["terms"]
        max_lag = max(int(term["lag"]) for term in terms)
        group = int(template["group_id"])
        times = np.arange(max(start, max_lag), stop, dtype=np.int64)
        local_rows = row_cursor + np.arange(count, dtype=np.int32)
        fixed_contribution = np.full(count, float(template.get("constant", 0.0)))
        for term in terms:
            attr, lag = int(term["column_index"]), int(term["lag"])
            coeff = float(term["coefficient"])
            global_rows = times - lag
            fixed = global_rows < start
            if fixed.any():
                fixed_contribution[fixed] += coeff * np.fromiter(
                    (float(halo[int(global_row)][attr]) for global_row in global_rows[fixed]),
                    dtype=float, count=int(fixed.sum()),
                )
            free = ~fixed
            if free.any():
                size = int(free.sum())
                row_idx[nnz_cursor:nnz_cursor + size] = local_rows[free]
                col_idx[nnz_cursor:nnz_cursor + size] = ((global_rows[free] - start) * m + attr)
                values[nnz_cursor:nnz_cursor + size] = coeff
                nnz_cursor += size
        lower[row_cursor:row_cursor + count] = float(template["lower"]) - fixed_contribution
        upper[row_cursor:row_cursor + count] = float(template["upper"]) - fixed_contribution
        groups[row_cursor:row_cursor + count] = group
        row_cursor += count

    matrix = sparse.csr_matrix(
        (values[:nnz_cursor], (row_idx[:nnz_cursor], col_idx[:nnz_cursor])),
        shape=(q, rows * m),
    )
    raw_scale = np.asarray(case["normalization"]["scale"], dtype=float)
    movement_scale = np.asarray(
        case["normalization"]["movement_scale_in_standardized_space"], dtype=float
    )
    scale = raw_scale * movement_scale
    return Problem(
        original=dirty.reshape(-1),
        clean=clean.reshape(-1),
        matrix=matrix,
        lower=np.asarray(lower),
        upper=np.asarray(upper),
        groups=np.asarray(groups, dtype=np.int32),
        variable_lower=np.tile(variable_lower, rows),
        variable_upper=np.tile(variable_upper, rows),
        scale=np.tile(scale, rows),
        error_mask=np.abs(dirty - clean).reshape(-1) > 1e-9,
        attribute_edit_cost=np.ones(rows * m),
        k_tolerance=k,
        n=rows,
        m=m,
        scenario=case["manifest_path"].parent.name,
    )


def _standardized_problem(problem: Problem, case: dict) -> tuple[Problem, np.ndarray, np.ndarray]:
    """Change coordinates exactly; preserve RMS intervals, domains and L1 units."""
    offset = np.tile(np.asarray(case["normalization"]["location"]), problem.n)
    unit = np.tile(np.asarray(case["normalization"]["scale"]), problem.n)
    constant = np.asarray(problem.matrix @ offset).reshape(-1)
    normalized = replace(
        problem,
        original=(problem.original - offset) / unit,
        clean=(problem.clean - offset) / unit,
        matrix=problem.matrix.multiply(unit).tocsr(),
        lower=problem.lower - constant, upper=problem.upper - constant,
        variable_lower=(problem.variable_lower - offset) / unit,
        variable_upper=(problem.variable_upper - offset) / unit,
        scale=problem.scale / unit,
    )
    return normalized, offset, unit


def _greedy_system(problem: Problem):
    """Build generic CSR incidence without the legacy three-column heuristic."""
    from ..core.energy_greedy_benchmark import SparseSystem

    matrix = problem.matrix.tocsr()
    cells, coefficients = [], []
    incident = [[] for _ in range(problem.original.size)]
    for j in range(matrix.shape[0]):
        left, right = matrix.indptr[j:j + 2]
        idx, coef = matrix.indices[left:right], matrix.data[left:right]
        nonzero = coef != 0
        idx, coef = idx[nonzero], coef[nonzero]
        cells.append(idx)
        coefficients.append(coef)
        for cell, value in zip(idx, coef):
            incident[int(cell)].append((j, float(value)))
    return SparseSystem(
        original=problem.original, clean=problem.clean, scale=problem.scale,
        lower=problem.lower, upper=problem.upper, groups=problem.groups,
        cells=cells, coeffs=coefficients, incident=incident,
        activation_cost=np.ones(problem.original.size),
        k_tolerance=problem.k_tolerance, n=problem.n, m=problem.m,
        variable_lower=problem.variable_lower, variable_upper=problem.variable_upper,
    )


def _batch_energy(problem: Problem, repaired: np.ndarray, group_size: int) -> np.ndarray:
    expression = problem.matrix @ repaired.reshape(-1)
    violation = np.maximum(
        np.maximum(problem.lower - expression, expression - problem.upper), 0.0
    ) / problem.widths
    return np.bincount(problem.groups, weights=violation**2, minlength=group_size)


def _recovery_options(sweeps: int, variant: str = "baseline") -> dict:
    if sweeps not in (0, 1, 2):
        raise ValueError("support recovery sweeps must be 0, 1, or 2")
    if variant not in GREEDY_VARIANTS:
        raise ValueError("unknown greedy variant")
    options = dict(GREEDY_OPTIONS, stall_recovery_sweeps=sweeps,
                   stall_recovery_max_total=sweeps)
    options.update(GREEDY_VARIANTS[variant])
    return options


def _greedy_candidate_is_valid(problem: Problem, candidate: np.ndarray,
                               cap: np.ndarray) -> bool:
    """Recompute original-unit constraints; retain the existing certification.

    Never trust the greedy engine's incrementally accumulated energy when
    deciding whether an optimizer fallback is necessary.
    """
    if (candidate.shape != problem.original.shape or not np.isfinite(candidate).all()
            or np.any(candidate < problem.variable_lower - 1e-6)
            or np.any(candidate > problem.variable_upper + 1e-6)):
        return False
    energy = _batch_energy(problem, candidate, len(cap))
    counts = np.bincount(problem.groups, minlength=len(cap))
    zero_k_valid = (problem.k_tolerance > 0 or np.all(
        energy[counts > 0] <= counts[counts > 0] * RMS_CERT_TOL**2
    ))
    return bool(np.isfinite(energy).all()
                and budget_is_valid(energy, cap, counts, problem.k_tolerance)
                and zero_k_valid)


def _solve_ours_batch(problem: Problem, case: dict, cap: np.ndarray,
                      recovery_sweeps: int = 0, greedy_variant: str = "baseline",
                      without_joint_selection: bool = False, without_readjustment: bool = False,
                      freeze_candidate_evaluations: bool = False):
    from ..core.energy_greedy_benchmark import solve_energy_greedy

    started = time.perf_counter()
    normalized, offset, unit = _standardized_problem(problem, case)
    system = _greedy_system(normalized)
    association_s = time.perf_counter() - started
    started = time.perf_counter()
    state = {}
    options = _recovery_options(recovery_sweeps, greedy_variant)
    if without_joint_selection:
        options["without_joint_selection"] = True
    if without_readjustment:
        options["without_readjustment"] = True
    if freeze_candidate_evaluations:
        options["freeze_candidate_evaluations"] = True
    options["state_out"] = state
    if greedy_variant == "priority_fast":
        options["recovery_certifier"] = lambda candidate: _greedy_candidate_is_valid(
            problem, candidate*unit+offset, cap)
    values, greedy_status, greedy_detail = solve_energy_greedy(
        system, budget_override=cap, **options
    )
    core_status = greedy_status
    terminal_recheck = values is None and "values" in state
    terminal_accepted = False
    candidate = values if values is not None else state.get("values")
    result = None
    certification_started = time.perf_counter()
    if candidate is not None:
        raw = candidate * unit + offset
        if _greedy_candidate_is_valid(problem, raw, cap):
            result = raw
            if terminal_recheck:
                terminal_accepted = True
                greedy_status = "greedy_terminal_certified"
        elif values is not None:
            result, greedy_status = None, "greedy_raw_certification_failed"
    certification_s = time.perf_counter() - certification_started
    greedy_s = time.perf_counter() - started
    details = {
        "greedy_status": greedy_status, "greedy_setup_s": association_s,
        "greedy_core_status": core_status,
        "greedy_terminal_certification": "raw_recheck_v1",
        "terminal_recheck_attempted": terminal_recheck,
        "terminal_recheck_accepted": terminal_accepted,
        "greedy_certification_s": certification_s,
        "greedy_runtime_s": greedy_s, "fallback_called": result is None,
        "fallback_runtime_s": 0.0,
        "greedy_iterations": greedy_detail.get("greedy_iterations", 0),
        "greedy_diagnostics": {key: value for key, value in greedy_detail.items()
                               if key != "iteration_trace"},
    }
    support_calls = 0
    if greedy_variant in SUPPORT_JOINT_VARIANTS and not terminal_accepted:
        candidate = values if values is not None else state.get("values")
        if candidate is not None:
            support = set(np.flatnonzero(np.abs(candidate-normalized.original) > CHANGE_THRESHOLD).tolist())
            started = time.perf_counter()
            support_detail = {}
            joint, joint_status = solve_support_l1(
                problem, support, budget_by_group=cap, diagnostics=support_detail)
            support_calls = support_detail.get("solver_calls", 0)
            details.update(support_solver_called=True, support_solver_success=joint is not None,
                           support_solver_runtime_s=time.perf_counter()-started,
                           support_solver_status=str(joint_status), support_size=len(support),
                           support_solver_diagnostics=support_detail)
            if joint is not None:
                changed = np.abs((joint-problem.original)/unit) > CHANGE_THRESHOLD
                outside = np.ones(problem.original.size, dtype=bool)
                outside[list(support)] = False
                details.update(support_after=int(changed.sum()),
                               support_outside_changes=int(np.count_nonzero(changed & outside)))
                result = joint
                details["fallback_called"] = False
                details["solver_calls"] = support_calls
                return result, "support_joint_feasible", details
    if result is None:
        started = time.perf_counter()
        solver_detail = {}
        result, status = solve_l1_socp(problem, budget_by_group=cap, diagnostics=solver_detail)
        details["fallback_runtime_s"] = time.perf_counter() - started
        details["fallback_diagnostics"] = solver_detail
        details["solver_calls"] = solver_detail.get("solver_calls", 1)+support_calls
        return result, f"fallback_{status}", details
    details["solver_calls"] = support_calls
    return result, greedy_status, details


def _load_visible_error_mask(case: dict, cache_dir: Path | None = None) -> np.ndarray:
    """Freeze labels from the original full dirty series, never repaired halos.

    Mark injected cells incident to any dirty interval violation >1e-10.
    Lagged constraints may mark cells in the preceding CSV chunk. The mask
    is independent of method, repair window and K; clean values label errors
    only and are never supplied to a repair objective.
    """
    cache_dir = ROOT / "results/evaluation_masks" if cache_dir is None else cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    n, m = int(case["shape"]["rows"]), int(case["shape"]["columns"])
    identity = dict(protocol=VISIBLE_METRICS, shape=[n, m], templates=case["templates"],
                    scale=case["normalization"]["scale"], input_files=[])
    for key in ("dirty_path", "clean_path"):
        path = Path(case[key]).resolve()
        stat = path.stat()
        identity["input_files"].append([str(path), stat.st_size, stat.st_mtime_ns])
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"{digest}.npy"
    with (cache_dir / f"{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            linked = np.zeros((n, m), dtype=bool)
            injected = np.zeros((n, m), dtype=bool)
            span = max(int(t["lag"]) for g in case["templates"] for t in g["terms"])
            raw_scale = np.asarray(case["normalization"]["scale"])
            past = np.empty((0, m))
            start = 0
            with pd.read_csv(case["dirty_path"], nrows=n, chunksize=65536) as dirty_csv, \
                    pd.read_csv(case["clean_path"], nrows=n, chunksize=65536) as clean_csv:
                for dirty_frame, clean_frame in zip(dirty_csv, clean_csv):
                    dirty = dirty_frame.to_numpy(dtype=float)
                    clean = clean_frame.to_numpy(dtype=float)
                    if dirty.shape != clean.shape or dirty.shape[1] != m:
                        raise ValueError("evaluation input shape mismatch")
                    stop = start + len(dirty)
                    injected[start:stop] = np.abs(dirty-clean) > 1e-9
                    data = np.vstack((past, dirty))
                    offset = start-len(past)
                    for template in case["templates"]:
                        terms = template["terms"]
                        anchors = np.arange(max(start, max(int(t["lag"]) for t in terms)), stop)
                        expression = np.full(len(anchors), float(template.get("constant", 0.)))
                        for term in terms:
                            expression += float(term["coefficient"]) * data[
                                anchors-offset-int(term["lag"]), int(term["column_index"])]
                        width = template["upper"]-template["lower"]
                        violation = np.maximum(np.maximum(template["lower"]-expression,
                                                          expression-template["upper"]), 0)/width
                        bad = anchors[violation > 1e-10]
                        for term in terms:
                            attr = int(term["column_index"])
                            if abs(float(term["coefficient"])*raw_scale[attr]) > 1e-12:
                                linked[bad-int(term["lag"]), attr] = True
                    past = data[-span:].copy() if span else np.empty((0, m))
                    start = stop
            if start != n:
                raise ValueError("evaluation input shorter than declared shape")
            linked &= injected
            temporary = path.with_suffix(".tmp.npy")
            np.save(temporary, linked)
            temporary.replace(path)
            path.with_suffix(".json").write_text(json.dumps(dict(
                **identity, visible_error_cells=int(linked.sum()),
                injected_cells=int(injected.sum()), ignored_injected_cells=int((injected & ~linked).sum()),
                interval_violation_threshold=1e-10,
            ), indent=2), encoding="utf-8")
    return np.load(path, mmap_mode="r")


def _accuracy_summary(aggregate: dict, protocol: str) -> dict:
    def f1(tp, fp, fn):
        return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0
    result = dict(metric_protocol=protocol,
                  f1=f1(aggregate["tp"], aggregate["fp"], aggregate["fn"]))
    global_mae = aggregate["mae_sum"]/aggregate["n_values"]
    if protocol == VISIBLE_METRICS:
        count = aggregate.get("visible_error_cells", 0)
        result.update(mae=aggregate.get("visible_mae_sum", 0)/count if count else None,
                      mae_all_cells=global_mae, visible_error_cells=count,
                      ignored_injected_cells=aggregate.get("ignored_injected_cells", 0),
                      f1_all_injected=f1(aggregate["tp_all_injected"],
                                         aggregate["fp_all_injected"], aggregate["fn_all_injected"]))
    elif protocol == LEGACY_METRICS:
        result["mae"] = global_mae
    else:
        raise ValueError(f"unknown metric protocol: {protocol}")
    return result


def _evaluate_batch(problem: Problem, repaired: np.ndarray, group_energy: np.ndarray,
                    group_count: np.ndarray, raw_scale: np.ndarray,
                    visible_error_mask: np.ndarray | None = None) -> dict:
    x = repaired.reshape(-1)
    delta = x - problem.original
    # Portable cases state the change threshold in standardized units.
    standardized_delta = np.abs(delta / np.tile(raw_scale, problem.n))
    changed = standardized_delta > CHANGE_THRESHOLD
    truth = problem.error_mask
    if visible_error_mask is not None:
        visible = np.asarray(visible_error_mask, dtype=bool).reshape(-1)
        if visible.shape != truth.shape or np.any(visible & ~truth):
            raise ValueError("visible error labels must be a subset of injected cells")
    else:
        visible = truth
    tp = int(np.count_nonzero(changed & visible))
    fp = int(np.count_nonzero(changed & ~truth))
    fn = int(np.count_nonzero(~changed & visible))

    expression = problem.matrix @ x
    violation = np.maximum(
        np.maximum(problem.lower - expression, expression - problem.upper), 0.0
    ) / (problem.upper - problem.lower)
    local_energy = np.bincount(problem.groups, weights=violation**2)
    local_count = np.bincount(problem.groups)
    if len(group_energy) < len(local_energy):
        group_energy.resize(len(local_energy), refcheck=False)
        group_count.resize(len(local_count), refcheck=False)
    group_energy[:len(local_energy)] += local_energy
    group_count[:len(local_count)] += local_count
    metrics = {
        "cell_changes": int(changed.sum()),
        "value_movement": float(np.sum(np.abs(delta / problem.scale))),
        "mae_sum": float(np.abs(x - problem.clean).sum()),
        "n_values": int(x.size),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
    if visible_error_mask is not None:
        metrics.update(visible_mae_sum=float(np.abs(x-problem.clean)[visible].sum()),
                       visible_error_cells=int(visible.sum()),
                       ignored_injected_cells=int(np.count_nonzero(truth & ~visible)),
                       tp_all_injected=int(np.count_nonzero(changed & truth)),
                       fp_all_injected=fp, fn_all_injected=int(np.count_nonzero(~changed & truth)))
    return metrics


def _window_snapshot(aggregate, energy, count, halo, row_start):
    """State strictly before a base window; no clipped carry or clean oracle."""
    return dict(aggregate=dict(aggregate), group_energy=energy.tolist(),
                group_count=count.tolist(), row_start=row_start,
                halo={str(t): np.asarray(x).tolist() for t, x in halo.items()})


def _read_case_span(path: Path, start: int, stop: int) -> np.ndarray:
    """Only needed when resuming a rollback; normal streaming reuses RAM."""
    return pd.read_csv(path, skiprows=range(1, start + 1), nrows=stop-start).to_numpy(dtype=float)


def _independent_window_problem(problem: Problem, case: dict, start: int, split: int) -> Problem:
    """Reoptimize two windows without pooling their per-template RMS budgets."""
    owner = np.empty(len(problem.groups), dtype=np.int64)
    for template in case["templates"]:
        members = np.flatnonzero(problem.groups == int(template["group_id"]))
        lag = max(int(term["lag"]) for term in template["terms"])
        anchors = np.arange(max(start, lag), start+problem.n)
        if len(members) != len(anchors):
            raise ValueError("constraint ownership does not match template instances")
        owner[members] = anchors >= split
    return replace(problem, groups=2*problem.groups+owner)


def _solve_optimizer(problem, method, solver, ordering, progress=None):
    if method == "l1_socp":
        details = {}
        repaired, status = solve_l1_socp(problem, diagnostics=details)
    else:
        repaired, status, details = solve_cell_first_misocp(
            problem, solver=solver, scip_nlp_ordering=ordering, progress_callback=progress)
        details["lexicographic_optimal_reported"] = (
            details["stage1_status"] == "optimal" and details["stage2_status"] == "optimal")
    if repaired is not None:
        counts = np.bincount(problem.groups)
        energies = _batch_energy(problem, repaired, len(counts))
        rms = np.sqrt(energies[counts > 0]/counts[counts > 0])
        details["batch_max_rms"] = float(rms.max(initial=0))
        certified = bool(np.isfinite(repaired).all()
                         and np.all(rms <= problem.k_tolerance+RMS_CERT_TOL)
                         and np.all(repaired >= problem.variable_lower-1e-6)
                         and np.all(repaired <= problem.variable_upper+1e-6))
        details["externally_feasible"] = certified
        if not certified:
            return None, "external_certification_failed", details
        if method == "misocp" and not details["lexicographic_optimal_reported"]:
            return None, "lexicographic_optimality_not_proven", details
    return repaired, status, details


def _finalize_misocp_failure(task_dir: Path, failure: dict) -> dict:
    """Keep a terminal diagnosis, not an abandoned prefix of experimental results."""
    if not task_dir.is_dir():
        return failure
    if task_dir.is_symlink() or "_misocp_" not in task_dir.name:
        raise ValueError("refusing to clean an unrecognized MISOCP task directory")
    record = dict(failure, terminal_status="failed", partial_metrics_discarded=True)
    for key in ("aggregate", "cell_changes", "value_movement", "f1", "mae", "mae_all_cells"):
        record.pop(key, None)
    for name in ("solver_config.json", "solver_progress.json"):
        path = task_dir/name
        if path.exists():
            record[name.removesuffix(".json")] = json.loads(path.read_text())
    checkpoint = task_dir/"checkpoint.json"
    if checkpoint.exists():
        record["committed_batches_before_failure"] = json.loads(checkpoint.read_text())["next_batch"]
    destination = task_dir.parent/"failures"
    destination.mkdir(exist_ok=True)
    path = destination/f"{task_dir.name}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(path)
    shutil.rmtree(task_dir)
    return record


def run_one(case_name: str, method: str, k: float, batch_size: int | None,
            results_dir: Path, *, resume: bool = True,
            merge_previous_window: bool = False,
            metric_protocol: str = VISIBLE_METRICS,
            recovery_sweeps: int = 0, row_limit: int | None = None,
            greedy_variant: str = "baseline", misocp_solver: str = "SCIP",
            scip_nlp_ordering: str = "default",
            without_joint_selection: bool = False, without_readjustment: bool = False,
            without_budget_carryover: bool = False,
            freeze_candidate_evaluations: bool = False) -> dict:
    with ExitStack() as readers:
        result = _run_one(case_name, method, k, batch_size, results_dir,
                        resume=resume, merge_previous_window=merge_previous_window,
                        metric_protocol=metric_protocol,
                        recovery_sweeps=recovery_sweeps, row_limit=row_limit,
                        greedy_variant=greedy_variant,
                        misocp_solver=misocp_solver,
                        scip_nlp_ordering=scip_nlp_ordering,
                        readers=readers, without_joint_selection=without_joint_selection,
                        without_readjustment=without_readjustment,
                        without_budget_carryover=without_budget_carryover,
                        freeze_candidate_evaluations=freeze_candidate_evaluations)
    if method == "misocp" and (result.get("status") != "complete" or not result.get("feasible")):
        tag = f"{case_name}_{method}_K{k:g}_B{'global' if batch_size is None else batch_size}"
        return _finalize_misocp_failure(results_dir/tag, result)
    return result


def _run_one(case_name: str, method: str, k: float, batch_size: int | None,
             results_dir: Path, *, resume: bool,
             merge_previous_window: bool, metric_protocol: str, readers: ExitStack,
             recovery_sweeps: int, row_limit: int | None, greedy_variant: str,
             misocp_solver: str = "SCIP", scip_nlp_ordering: str = "default",
             without_joint_selection: bool = False, without_readjustment: bool = False,
             without_budget_carryover: bool = False,
            freeze_candidate_evaluations: bool = False) -> dict:
    ablations = dict(without_joint_selection=without_joint_selection,
                     without_readjustment=without_readjustment,
                     without_budget_carryover=without_budget_carryover)
    if freeze_candidate_evaluations:
        ablations["freeze_candidate_evaluations"] = True
    if any(ablations.values()) and method != "ours_carry":
        raise ValueError("ablation switches apply only to Ours")
    options = _recovery_options(recovery_sweeps, greedy_variant)
    if greedy_variant != "baseline" and method != "ours_carry":
        raise ValueError("greedy variants are only defined for ours_carry")
    if recovery_sweeps and method != "ours_carry":
        raise ValueError("support recovery is only defined for ours_carry")
    if metric_protocol not in (VISIBLE_METRICS, LEGACY_METRICS):
        raise ValueError("unknown metric protocol")
    case = _load_case(DEFAULT_CASES[case_name])
    if row_limit is not None:
        if not isinstance(row_limit, int) or row_limit < 3:
            raise ValueError("row_limit must be an integer >= 3")
        case = dict(case, shape=dict(case["shape"], rows=min(row_limit, case["shape"]["rows"])))
    n, m = int(case["shape"]["rows"]), int(case["shape"]["columns"])
    size = n if batch_size is None else batch_size
    tag = f"{case_name}_{method}_K{k:g}_B{'global' if batch_size is None else batch_size}"
    task_dir = results_dir / tag
    task_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = task_dir / "checkpoint.json"
    log_path = task_dir / "batches.jsonl"
    summary_path = task_dir / "summary.json"
    if method == "ours_carry" and greedy_variant in ("priority_sparse", "priority_fast"):
        # Refuse accidental parameter changes while resuming a long campaign.
        config_path = task_dir / "greedy_config.json"
        config = dict(options=options, terminal_certification="raw_recheck_v1",
                      recovery_certification=greedy_variant == "priority_fast",
                      time_limit_s=None, merge_previous_window=merge_previous_window)
        if any(ablations.values()):
            config["ablations"] = ablations
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("cannot mix greedy configurations in one task")
        elif checkpoint_path.exists() or summary_path.exists():
            raise ValueError("new greedy variants require a fresh task directory")
        else:
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if method == "misocp":
        # Prevent changing the backend/formulation while resuming a prefix.
        config_path = task_dir / "solver_config.json"
        config = dict(solver=misocp_solver, objective="L0_then_normalized_L1",
                      zero_budget_formulation="linear", threads=1,
                      time_limit_s=None, boundary_policy="previous repaired halo fixed",
                      budget_policy="per-template independent batches")
        if scip_nlp_ordering != "default":
            config["scip_nlp_ordering"] = scip_nlp_ordering
        if merge_previous_window:
            config["recovery_policy"] = "two-window reoptimization; original window budgets separate"
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("cannot mix MISOCP backend settings in one task")
        elif checkpoint_path.exists() or summary_path.exists():
            raise ValueError("legacy MISOCP results require a fresh task directory")
        else:
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if summary_path.exists():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "cancelled_by_user":
            return saved  # Queue tombstone, not a completed experimental result.
        if saved.get("metric_protocol", LEGACY_METRICS) != metric_protocol:
            raise ValueError("saved summary uses different metric labels; cannot relabel aggregate scores")
        if saved.get("recovery_sweeps", 0) != recovery_sweeps or saved.get("shape") != [n, m]:
            raise ValueError("saved summary belongs to a different recovery configuration or shape")
        if saved.get("greedy_variant", "baseline") != greedy_variant:
            raise ValueError("saved summary has a different greedy variant")
        return saved

    if method == "ours_carry":
        from ..core.delta_kernel import prepare_kernel
        prepared = time.perf_counter()
        prepare_kernel()
        (task_dir / "preparation.json").write_text(json.dumps({
            "jit_prepare_s": time.perf_counter() - prepared,
            "runtime_excludes_one_time_jit_preparation": True,
            "greedy_options": options,
            "window_size": size,
            "merge_previous_window": merge_previous_window,
            "boundary_policy": "constraints owned by latest row; previous repaired two-row halo fixed",
            "budget_policy": "per-template unused energy carried forward; K=0 has zero budget",
        }, indent=2), encoding="utf-8")

    checkpoint = None
    if resume and checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("metric_protocol", LEGACY_METRICS) != metric_protocol:
            raise ValueError("checkpoint uses different metric labels; cannot mix old and new statistics")
        if checkpoint.get("recovery_sweeps", 0) != recovery_sweeps:
            raise ValueError("cannot change support recovery settings mid-run")
        if checkpoint.get("greedy_variant", "baseline") != greedy_variant:
            raise ValueError("cannot change greedy variant mid-run")
        if checkpoint.get("shape", [n, m]) != [n, m]:
            raise ValueError("checkpoint has a different shape")
    visible_mask = _load_visible_error_mask(case) if metric_protocol == VISIBLE_METRICS else None
    start_batch = int(checkpoint["next_batch"]) if checkpoint else 0
    aggregate = checkpoint["aggregate"] if checkpoint else {
        "cell_changes": 0, "value_movement": 0.0, "mae_sum": 0.0,
        "n_values": 0, "tp": 0, "fp": 0, "fn": 0,
    }
    group_energy = np.asarray(checkpoint["group_energy"], dtype=float) if checkpoint else np.zeros(len(case["templates"]))
    group_count = np.asarray(checkpoint["group_count"], dtype=float) if checkpoint else np.zeros(len(case["templates"]))
    halo = ({int(key): np.asarray(value, dtype=float)
             for key, value in checkpoint.get("halo", {}).items()} if checkpoint else {})
    rollback = checkpoint.get("rollback_checkpoint") if checkpoint else None
    if merge_previous_window and start_batch and rollback is None:
        raise ValueError("cannot resume legacy checkpoint without rollback history; use a fresh result directory")
    previous_dirty = previous_clean = None
    repair_dir = task_dir / "repair_chunks"
    repair_dir.mkdir(exist_ok=True)
    if start_batch and not checkpoint.get("repair_chunks_saved", False):
        raise ValueError("checkpoint lacks repair archives; use a fresh run directory")
    batches_total = (n + size - 1) // size
    dirty_iter = readers.enter_context(pd.read_csv(case["dirty_path"], chunksize=size))
    clean_iter = readers.enter_context(pd.read_csv(case["clean_path"], chunksize=size))
    for batch_index in range(batches_total):
        dirty_frame = next(dirty_iter)
        clean_frame = next(clean_iter)
        if batch_index < start_batch:
            continue
        row_start = batch_index * size
        length = min(size, n-row_start)
        dirty = dirty_frame.iloc[:length].to_numpy(dtype=float)
        clean = clean_frame.iloc[:length].to_numpy(dtype=float)
        before_current = _window_snapshot(aggregate, group_energy, group_count, halo, row_start)
        began = time.perf_counter()
        problem = _make_batch_problem(case, dirty, clean, row_start, halo, k)
        setup_s = time.perf_counter() - began
        began = time.perf_counter()
        started_record = {
            "case": case_name, "method": method, "k": k,
            "batch_size": batch_size or "global", "batch_index": batch_index,
            "row_start": row_start, "row_stop": row_start + len(dirty),
            "variables": int(problem.original.size),
            "constraint_instances": int(problem.matrix.shape[0]),
            "setup_s": setup_s, "status": "running",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(started_record) + "\n")
        if method == "l1_socp":
            repaired, status, details = _solve_optimizer(
                problem, method, misocp_solver, scip_nlp_ordering)
        elif method == "misocp":
            def misocp_progress(event):
                progress = dict(**started_record, solver=misocp_solver,
                                event=event, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                temporary = task_dir / "solver_progress.tmp"
                temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
                temporary.replace(task_dir / "solver_progress.json")

            repaired, status, details = _solve_optimizer(
                problem, method, misocp_solver, scip_nlp_ordering, misocp_progress)
        elif method == "ours_carry":
            counts = np.bincount(problem.groups, minlength=len(group_count))
            carry_before = group_count * k**2 - group_energy
            # At K=0 there is no allowance to carry; numerical residuals are
            # still accumulated and checked in the final global RMS audit.
            cap = (counts * k**2 if without_budget_carryover else
                   counts * k**2 + carry_before if k > 0 else np.zeros_like(group_energy))
            if np.any(cap < 0) and not merge_previous_window:
                raise ValueError("negative available carry budget")
            if np.any(cap < 0):
                repaired, status, details = None, "insufficient_prefix_budget", {}
            else:
                repaired, status, details = _solve_ours_batch(
                    problem, case, cap, recovery_sweeps=recovery_sweeps,
                    greedy_variant=greedy_variant,
                    without_joint_selection=without_joint_selection,
                    without_readjustment=without_readjustment,
                    freeze_candidate_evaluations=freeze_candidate_evaluations)
            details.update(
                budget_policy=("per-template independent windows" if without_budget_carryover else "per-template forward carry"),
                carry_before_sum=0.0 if without_budget_carryover else float(carry_before.sum()),
                budget_by_group=cap.tolist(),
            )
            if repaired is None and merge_previous_window and rollback is not None:
                # Undo the preceding base window's spending and decisions,
                # then solve both windows from the exact pre-window ledger.
                previous_start = rollback["row_start"]
                if previous_start != row_start - size:
                    raise RuntimeError("rollback snapshot does not precede exactly one base window")
                if previous_dirty is None:
                    previous_dirty = _read_case_span(case["dirty_path"], previous_start, row_start)
                    previous_clean = _read_case_span(case["clean_path"], previous_start, row_start)
                old_halo = {int(t): np.asarray(x) for t, x in rollback["halo"].items()}
                merged = _make_batch_problem(
                    case, np.vstack((previous_dirty, dirty)),
                    np.vstack((previous_clean, clean)), previous_start, old_halo, k)
                old_energy = np.asarray(rollback["group_energy"], dtype=float)
                old_count = np.asarray(rollback["group_count"], dtype=float)
                merged_count = np.bincount(merged.groups, minlength=len(group_count))
                merged_cap = ((old_count + merged_count)*k**2 - old_energy
                              if k > 0 else np.zeros_like(old_energy))
                if without_budget_carryover:
                    merged_cap = merged_count * k**2
                merge_detail = {}
                merge_started = time.perf_counter()
                if np.any(merged_cap < 0):
                    merged_x, merge_status = None, "insufficient_merged_budget"
                else:
                    if without_budget_carryover:
                        separate = _independent_window_problem(merged, case, previous_start, row_start)
                        merged_cap = np.bincount(separate.groups) * k**2
                        merged_x, merge_status = solve_l1_socp(
                            separate, budget_by_group=merged_cap, diagnostics=merge_detail)
                    else:
                        merged_x, merge_status = solve_l1_socp(
                            merged, budget_by_group=merged_cap, diagnostics=merge_detail)
                details.update(merge_attempted=True, single_window_status=str(status),
                               merge_span=[previous_start, row_start+len(dirty)],
                               merge_status=str(merge_status), merge_diagnostics=merge_detail,
                               merge_solver_s=time.perf_counter()-merge_started,
                               merged_budget_by_group=merged_cap.tolist())
                status = f"two_window_{merge_status}"
                details["merge_recovered"] = merged_x is not None
        else:
            raise ValueError(f"unknown method: {method}")
        if (method in {"l1_socp", "misocp"} and repaired is None
                and merge_previous_window and rollback is not None):
            previous_start = rollback["row_start"]
            if previous_start != row_start-size:
                raise RuntimeError("rollback does not precede exactly one original batch")
            if previous_dirty is None:
                previous_dirty = _read_case_span(case["dirty_path"], previous_start, row_start)
                previous_clean = _read_case_span(case["clean_path"], previous_start, row_start)
            old_halo = {int(t): np.asarray(x) for t, x in rollback["halo"].items()}
            merged = _make_batch_problem(
                case, np.vstack((previous_dirty, dirty)), np.vstack((previous_clean, clean)),
                previous_start, old_halo, k)
            separate = _independent_window_problem(merged, case, previous_start, row_start)
            merge_started = time.perf_counter()
            callback = (lambda event: misocp_progress(dict(event, recovery=True,
                        recovery_row_start=previous_start))) if method == "misocp" else None
            merged_x, merge_status, merge_detail = _solve_optimizer(
                separate, method, misocp_solver, scip_nlp_ordering, callback)
            old_energy = np.asarray(rollback["group_energy"], dtype=float)
            old_count = np.asarray(rollback["group_count"], dtype=float)
            single_detail = details
            details = dict(merge_detail, merge_attempted=True, single_window_status=str(status),
                           single_window_diagnostics=single_detail,
                           merge_span=[previous_start, row_start+len(dirty)],
                           merge_status=str(merge_status), merge_diagnostics=merge_detail,
                           merge_solver_s=time.perf_counter()-merge_started,
                           merge_recovered=merged_x is not None,
                           merged_budget_policy="each original window/template remains independent")
            details["solver_calls"] = single_detail.get("solver_calls", 0)+merge_detail.get("solver_calls", 0)
            status = f"two_window_{merge_status}"
        if details.get("merge_recovered"):
            # The same transaction/metric replacement path serves both the
            # greedy recovery and optimizer recovery; their budgets differ.
            previous_x = merged_x[:previous_dirty.size]
            previous_problem = _make_batch_problem(
                case, previous_dirty, previous_clean, previous_start, old_halo, k)
            group_energy, group_count = old_energy.copy(), old_count.copy()
            aggregate = dict(rollback["aggregate"])
            previous_metrics = _evaluate_batch(
                previous_problem, previous_x, group_energy, group_count,
                np.asarray(case["normalization"]["scale"]),
                None if visible_mask is None else visible_mask[previous_start:row_start])
            for key, value in previous_metrics.items():
                aggregate[key] = aggregate.get(key, 0)+value
            prior_matrix = previous_x.reshape(previous_dirty.shape)
            halo = {previous_start+i: prior_matrix[i].tolist()
                    for i in range(max(0, len(prior_matrix)-2), len(prior_matrix))}
            before_current = _window_snapshot(aggregate, group_energy, group_count, halo, row_start)
            problem = _make_batch_problem(case, dirty, clean, row_start, halo, k)
            repaired = merged_x[previous_dirty.size:]
            details.update(replaced_batch_index=batch_index-1, replacement_metrics=previous_metrics)
        solver_s = time.perf_counter() - began
        record = {
            "case": case_name, "method": method, "k": k,
            "batch_size": batch_size or "global", "batch_index": batch_index,
            "row_start": row_start, "row_stop": row_start + len(dirty),
            "variables": int(problem.original.size),
            "constraint_instances": int(problem.matrix.shape[0]),
            "setup_s": setup_s, "solver_s": solver_s,
            "certification_protocol": CERTIFICATION_PROTOCOL,
            "status": str(status), **details,
        }
        if repaired is None:
            record["complete"] = False
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            summary = {**record, "tag": tag, "failed_batch": batch_index}
            (task_dir / "failure.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary

        raw_scale = np.asarray(case["normalization"]["scale"], dtype=float)
        batch_metrics = _evaluate_batch(
            problem, np.asarray(repaired), group_energy, group_count, raw_scale,
            None if visible_mask is None else visible_mask[row_start:row_start+len(dirty)]
        )
        if method == "ours_carry":
            record["carry_after_by_group"] = (group_count * k**2 - group_energy).tolist()
        for key, value in batch_metrics.items():
            aggregate[key] = aggregate.get(key, 0) + value
        record.update(batch_metrics, complete=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        repaired_matrix = np.asarray(repaired).reshape(len(dirty), m)
        # Immutable transaction per base window: a two-window recovery also
        # archives the replacement of its preceding window. Only indices below
        # checkpoint.next_batch are committed; ignore later files after a crash.
        archive_start = row_start
        archive_values = repaired_matrix
        if details.get("merge_recovered"):
            archive_start = previous_start
            archive_values = np.asarray(merged_x).reshape(-1, m)
        archive_path = repair_dir / f"{batch_index:08d}.npz"
        archive_tmp = archive_path.with_suffix(".tmp")
        with archive_tmp.open("wb") as handle:
            np.savez_compressed(handle, row_start=np.int64(archive_start),
                                values=archive_values)
        archive_tmp.replace(archive_path)
        halo = {
            row_start + i: repaired_matrix[i].tolist()
            for i in range(max(0, len(dirty) - 2), len(dirty))
        }
        checkpoint_data = {
            "tag": tag,
            "next_batch": batch_index + 1,
            "aggregate": aggregate,
            "group_energy": group_energy.tolist(),
            "group_count": group_count.tolist(),
            "halo": halo,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metric_protocol": metric_protocol,
            "certification_protocol": CERTIFICATION_PROTOCOL,
            "recovery_sweeps": recovery_sweeps,
            "greedy_variant": greedy_variant,
            "shape": [n, m],
            "repair_chunks_saved": True,
        }
        if merge_previous_window:
            checkpoint_data["rollback_checkpoint"] = before_current
            checkpoint_data["merge_previous_window"] = True
            rollback = before_current
        previous_dirty, previous_clean = dirty, clean
        checkpoint_tmp = checkpoint_path.with_suffix(".tmp")
        checkpoint_tmp.write_text(json.dumps(checkpoint_data), encoding="utf-8")
        checkpoint_tmp.replace(checkpoint_path)
        failure_path = task_dir / "failure.json"
        if failure_path.exists():
            failed = json.loads(failure_path.read_text())
            if failed.get("failed_batch", batches_total) <= batch_index:
                failure_path.unlink()  # Superseded only after successful commit.

    total_energy = group_energy[group_count > 0]
    total_count = group_count[group_count > 0]
    max_rms = float(np.max(np.sqrt(total_energy / total_count))) if len(total_count) else 0.0
    summary = {
        "tag": tag,
        "dataset": case_name,
        "shape": [n, m],
        "method": method,
        "k": k,
        "batch_size": batch_size or "global",
        "batch_count": batches_total,
        "recovery_sweeps": recovery_sweeps,
        "greedy_variant": greedy_variant,
        "runtime_s": sum(x["solver_s"] for x in (
            json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and "solver_s" in json.loads(line)
        )),
        "total_runtime_s": sum(x["solver_s"] + x["setup_s"] for x in (
            json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and "solver_s" in json.loads(line)
        )),
        "cell_changes": aggregate["cell_changes"],
        "value_movement": aggregate["value_movement"],
        **_accuracy_summary(aggregate, metric_protocol),
        "max_rms": max_rms,
        "feasible": bool(max_rms <= k + RMS_CERT_TOL),
        "certification_protocol": CERTIFICATION_PROTOCOL,
        "rms_certification_tolerance": RMS_CERT_TOL,
        "status": "complete",
        "budget_policy": ("per-template forward carry" if method == "ours_carry"
                          else "per-template independent batches"),
    }
    interruption_path = task_dir / "interrupted_attempts.json"
    if interruption_path.exists():
        attempts = json.loads(interruption_path.read_text())
        discarded_solver_s = sum(x["solver_s"] for x in attempts)
        discarded_setup_s = sum(x.get("setup_s", 0) for x in attempts)
        summary["runtime_s"] += discarded_solver_s
        summary["total_runtime_s"] += discarded_solver_s + discarded_setup_s
        summary["interrupted_attempt_s"] = discarded_solver_s + discarded_setup_s
    if method == "ours_carry":
        if any(ablations.values()):
            summary["ablations"] = ablations
            if without_budget_carryover:
                summary["budget_policy"] = "per-template independent windows"
        summary["window_size"] = size
        summary["merge_previous_window"] = merge_previous_window
        if greedy_variant in ("priority_sparse", "priority_fast"):
            summary["effective_greedy_options"] = options
            summary["recovery_certification"] = greedy_variant == "priority_fast"
    elif method == "misocp":
        summary.update(solver=misocp_solver, lexicographic_optimal_reported=True,
                       scip_nlp_ordering=scip_nlp_ordering,
                       merge_previous_window=merge_previous_window,
                       optimality_scope="per solved block conditional on preceding halo; recovery may replace two batches")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_committed_repairs(task_dir: Path, output: Path) -> Path:
    """Reconstruct the committed prefix, including later two-window replacements.

    Offline I/O only; never charge reconstruction to the algorithm runtime.
    """
    checkpoint = json.loads((task_dir / "checkpoint.json").read_text())
    if not checkpoint.get("repair_chunks_saved"):
        raise ValueError("this run did not archive repair values")
    count = int(checkpoint["next_batch"])
    chunks = [task_dir / "repair_chunks" / f"{i:08d}.npz" for i in range(count)]
    if not chunks:
        raise ValueError("no committed repaired rows")
    with np.load(chunks[-1]) as last:
        rows = int(last["row_start"]) + len(last["values"])
    target = output.with_suffix(output.suffix + ".tmp")
    values = np.lib.format.open_memmap(target, mode="w+", dtype=np.float64,
                                      shape=(rows, int(checkpoint["shape"][1])))
    end = 0
    for chunk in chunks:
        with np.load(chunk) as saved:
            start, x = int(saved["row_start"]), saved["values"]
            if start > end or start + len(x) > rows:
                raise ValueError("incomplete or malformed repair archive")
            values[start:start+len(x)] = x
            end = max(end, start+len(x))
    if end != rows:
        raise ValueError("repair archive does not cover committed prefix")
    values.flush()
    del values
    target.replace(output)
    return output


def _run_task(task):
    os.environ.update({
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    })
    # Wide 10k-row models can have a much larger memory peak than small
    # batches. Serialize these across queue workers; smaller jobs stay parallel.
    if (task.get("method") == "l1_socp" and task.get("case_name") == "wadi"
            and task.get("batch_size", 0) >= 10000):
        with (task["results_dir"] / "large_wadi_solver.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return run_one(**task)
    return run_one(**task)


def _write_summary_table(results_dir: Path) -> None:
    rows = []
    for path in sorted(results_dir.glob("*/summary.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("status") == "cancelled_by_user":
                continue
            row.setdefault("metric_protocol", LEGACY_METRICS)
            rows.append(row)
        except (OSError, json.JSONDecodeError):
            continue
    if rows:
        pd.DataFrame(rows).to_csv(results_dir / "summary.csv", index=False)


def _process_running(pid: int) -> bool:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        return text[text.rfind(")") + 2:].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _worker_resources(pid: int) -> list[dict]:
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except OSError:
        return []
    result = []
    for child in children:
        try:
            fields = {}
            for line in Path(f"/proc/{child}/status").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in {"VmRSS", "VmHWM", "VmSwap", "Threads", "State"}:
                    fields[key] = value.strip()
            result.append({"pid": int(child), **fields})
        except OSError:
            continue
    return result


def _progress_snapshot(results_dir: Path, coordinator_pids: set[int]) -> dict:
    tasks = []
    now = time.time()
    for directory in sorted(results_dir.iterdir()):
        if not directory.is_dir():
            continue
        checkpoint = directory / "checkpoint.json"
        record = {"task": directory.name, "completed_batches": 0}
        if checkpoint.exists():
            try:
                record["completed_batches"] = json.loads(checkpoint.read_text())["next_batch"]
            except (OSError, json.JSONDecodeError, KeyError):
                pass
        for name in ("failure.json", "summary.json"):
            path = directory / name
            if path.exists():
                try:
                    record[name.removesuffix(".json")] = json.loads(path.read_text())
                except (OSError, json.JSONDecodeError):
                    pass
        log = directory / "batches.jsonl"
        if log.exists():
            try:
                with log.open("rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 8192))
                    lines = handle.read().decode().splitlines()
                record["latest_batch"] = json.loads(lines[-1])
            except (OSError, UnicodeError, json.JSONDecodeError, IndexError):
                pass
        tasks.append(record)
    available = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1])
            break
    return {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "mem_available_kib": available,
        "coordinators": [
            {"pid": pid, "running": _process_running(pid), "workers": _worker_resources(pid)}
            for pid in sorted(coordinator_pids)
        ],
        "tasks": tasks,
    }


def _stop_old_coordinator(pid: int) -> None:
    """Stop only the validated old campaign and its direct solver workers."""
    if not _process_running(pid):
        return
    command = Path(f"/proc/{pid}/cmdline").read_bytes()
    if b"repair_design.experiments.runners.portable_baseline_runs" not in command:
        raise RuntimeError(f"PID {pid} no longer belongs to this baseline campaign")
    os.kill(pid, signal.SIGSTOP)
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        for child in children:
            child_pid = int(child)
            try:
                child_command = Path(f"/proc/{child_pid}/cmdline").read_bytes()
                if b"portable_baseline_runs" in child_command:
                    os.kill(child_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        os.kill(pid, signal.SIGTERM)
    finally:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
    for _ in range(20):
        if not _process_running(pid):
            return
        time.sleep(1)
    raise RuntimeError(f"old coordinator {pid} did not terminate; not launching a duplicate")


def supervise_existing(results_dir: Path, old_pid: int) -> None:
    """Preserve the in-flight 50k batch, then replace the old all-scope queue.

    The old queue cannot reach global work while this local 50k task remains.
    Handoff takes place as soon as its first checkpoint or failure is saved.
    New MISOCP jobs run in a separate coordinator throughout the handoff.
    """
    trigger = results_dir / "swat_l1_socp_K0_B50000"
    control_path = results_dir / "control.json"
    last_sample = 0.0
    handed_off = False
    state = {
        "global_enabled": False,
        "old_coordinator_pid": old_pid,
        "handoff_trigger": "first 50000-row batch checkpoint or failure",
        "handoff_status": "waiting_for_current_50000_batch",
        "sampling_interval_s": 300,
    }
    control_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    while True:
        if not handed_off:
            checkpoint = trigger / "checkpoint.json"
            ready = False
            if checkpoint.exists():
                try:
                    ready = json.loads(checkpoint.read_text()).get("next_batch", 0) >= 1
                except json.JSONDecodeError:
                    pass
            ready = ready or (trigger / "failure.json").exists() or not _process_running(old_pid)
            if ready:
                _stop_old_coordinator(old_pid)
                with (results_dir / "l1_campaign.log").open("a") as log:
                    child = subprocess.Popen(
                        [sys.executable, "-u", "-m", MODULE, "--methods", "l1_socp",
                         "--workers", "4", "--preserve-manifest", "--results-dir", str(results_dir)],
                        cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                state.update(handoff_status="completed", new_l1_coordinator_pid=child.pid,
                             handoff_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                control_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                print(json.dumps(state), flush=True)
                handed_off = True
                last_sample = 0.0

        coordinators = {old_pid} if not handed_off else set()
        for path in results_dir.glob("coordinator_*.json"):
            try:
                coordinators.add(int(json.loads(path.read_text())["pid"]))
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        if time.monotonic() - last_sample >= 300:
            snapshot = _progress_snapshot(results_dir, coordinators)
            (results_dir / "progress.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            with (results_dir / "resources.jsonl").open("a") as handle:
                handle.write(json.dumps({k: v for k, v in snapshot.items() if k != "tasks"}) + "\n")
            _write_summary_table(results_dir)
            last_sample = time.monotonic()
        if handed_off and coordinators and not any(_process_running(pid) for pid in coordinators):
            _write_summary_table(results_dir)
            return
        time.sleep(5)


def run_k0_diagnostic(results_dir: Path, formulation: str, n: int) -> dict:
    """Reproduce only the failed first batch; never overwrite campaign results."""
    import cvxpy as cp
    import clarabel

    task_dir = results_dir / "diagnostics" / f"swat_K0_n{n}_{formulation}"
    task_dir.mkdir(parents=True, exist_ok=True)
    summary_path = task_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"diagnostic already completed: {summary_path}")
    case = _load_case(DEFAULT_CASES["swat"])
    dirty = pd.read_csv(case["dirty_path"], nrows=n).to_numpy(dtype=float)
    clean = pd.read_csv(case["clean_path"], nrows=n).to_numpy(dtype=float)
    if len(dirty) != n or clean.shape != dirty.shape:
        raise ValueError("diagnostic input shape mismatch")
    started = time.perf_counter()
    problem = _make_batch_problem(case, dirty, clean, 0, {}, 0.0)
    setup_s = time.perf_counter() - started
    expression = problem.matrix @ problem.clean
    violation = np.maximum(np.maximum(problem.lower - expression,
                                      expression - problem.upper), 0) / problem.widths
    witness_in_domain = bool(np.all(clean.ravel() >= problem.variable_lower)
                             and np.all(clean.ravel() <= problem.variable_upper))
    identity = hashlib.sha256()
    # Hash all numerical inputs, not just their paths. Both formulations must match.
    for values in (problem.original, problem.clean, problem.matrix.indptr,
                   problem.matrix.indices, problem.matrix.data, problem.lower,
                   problem.upper, problem.groups, problem.variable_lower,
                   problem.variable_upper, problem.scale):
        identity.update(np.ascontiguousarray(values).tobytes())
    record = dict(
        dataset="swat", k=0, batch=0, start=0, stop=n, formulation=formulation,
        pid=os.getpid(), started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        variables=int(problem.original.size), constraint_instances=int(problem.matrix.shape[0]),
        matrix_nnz=int(problem.matrix.nnz), numerical_input_sha256=identity.hexdigest(),
        clean_max_normalized_violation=float(violation.max(initial=0)),
        clean_inside_variable_domain=witness_in_domain,
        setup_s=setup_s, cvxpy_version=cp.__version__, clarabel_version=clarabel.__version__,
        change_threshold=CHANGE_THRESHOLD, threads=1,
        note="First-batch diagnostic only; separate from full-dataset campaign results.",
    )
    (task_dir / "problem.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    del expression, violation, dirty, clean
    details = {}
    started = time.perf_counter()
    cpu_started = time.process_time()
    try:
        repaired, status = solve_l1_socp(
            problem, diagnostics=details, zero_budget_linear=formulation == "linear", verbose=True)
        record.update(status=str(status), solution_returned=repaired is not None)
    except Exception:
        repaired = None
        record.update(status="diagnostic_exception", traceback=traceback.format_exc())
    record.update(solver_and_certification_s=time.perf_counter() - started,
                  process_cpu_s=time.process_time() - cpu_started,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  diagnostics=details, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    if repaired is not None:
        energy = np.zeros(len(case["templates"]))
        count = np.zeros(len(case["templates"]), dtype=np.int64)
        metrics = _evaluate_batch(problem, repaired, energy, count,
                                  np.asarray(case["normalization"]["scale"]))
        rms = np.sqrt(np.divide(energy, count, out=np.zeros_like(energy), where=count > 0))
        tp, fp, fn = metrics["tp"], metrics["fp"], metrics["fn"]
        record.update(metrics=metrics, mae=metrics["mae_sum"] / metrics["n_values"],
                      f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
                      max_rms=float(rms.max(initial=0)),
                      final_rms_feasible=bool(np.all(rms <= 2e-6)))
        np.save(task_dir / "repaired.npy", repaired.reshape(problem.n, problem.m))
    summary_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DEFAULT_CASES), default=list(DEFAULT_CASES))
    parser.add_argument("--methods", nargs="+", choices=("l1_socp", "misocp", "ours_carry"), default=["l1_socp", "misocp"])
    parser.add_argument("--k-values", nargs="+", type=float, default=[0.0, 0.2])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[100, 1000, 10000])
    parser.add_argument("--preserve-manifest", action="store_true",
                        help="keep the shared experiment plan when starting a method-specific queue")
    parser.add_argument("--supervise-pid", type=int,
                        help="monitor and migrate an old running queue after its first 50k checkpoint")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--diagnose-formulation", choices=("socp", "linear"),
                        help="isolated SWaT K=0 first-batch diagnostic; no campaign writes")
    parser.add_argument("--diagnostic-n", type=int, default=50000)
    parser.add_argument("--merge-previous-window", action="store_true",
                        help="retry a failed solve with the preceding window; optimizer budgets stay separate")
    parser.add_argument("--metric-protocol", choices=(VISIBLE_METRICS, LEGACY_METRICS),
                        default=VISIBLE_METRICS,
                        help="visible errors only by default; legacy checkpoints require all_injected_v1")
    parser.add_argument("--support-recovery-sweeps", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--greedy-variant", choices=tuple(GREEDY_VARIANTS), default="baseline")
    parser.add_argument("--row-limit", type=int,
                        help="diagnostic prefix only; omit for the complete dataset")
    parser.add_argument("--misocp-solver", choices=("SCIP", "ECOS_BB", "GUROBI", "MOSEK"),
                        default="SCIP", help="explicit backend for new MISOCP campaigns")
    parser.add_argument("--scip-nlp-ordering", choices=("default", "amd"), default="default",
                        help="SCIP only: optional IPOPT/MUMPS ordering workaround")
    args = parser.parse_args()

    args.results_dir = args.results_dir.resolve()
    if args.diagnose_formulation is not None:
        run_k0_diagnostic(args.results_dir, args.diagnose_formulation, args.diagnostic_n)
        return
    if args.supervise_pid is not None:
        supervise_existing(args.results_dir, args.supervise_pid)
        return

    sizes: list[int | None] = list(args.batch_sizes)
    tasks = [
        dict(case_name=dataset, method=method, k=k, batch_size=size,
             results_dir=args.results_dir, metric_protocol=args.metric_protocol,
             recovery_sweeps=args.support_recovery_sweeps, row_limit=args.row_limit,
             greedy_variant=args.greedy_variant, misocp_solver=args.misocp_solver,
             scip_nlp_ordering=args.scip_nlp_ordering)
        for size in sizes
        for k in args.k_values
        for dataset in args.datasets
        for method in args.methods
    ]
    if args.merge_previous_window:
        for task in tasks:
            task["merge_previous_window"] = True
    args.results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "datasets": args.datasets,
        "methods": args.methods,
        "k_values": args.k_values,
        "batch_sizes": ["global" if s is None else s for s in sizes],
        "tasks": len(tasks),
        "merge_previous_window": args.merge_previous_window,
        "metric_protocol": args.metric_protocol,
        "support_recovery_sweeps": args.support_recovery_sweeps,
        "greedy_variant": args.greedy_variant,
        "row_limit": args.row_limit,
        "misocp_solver": args.misocp_solver if "misocp" in args.methods else None,
        "scip_nlp_ordering": args.scip_nlp_ordering if "misocp" in args.methods else None,
        "budget_policy": {
            method: ("per-template forward carry; final global RMS K"
                     if method == "ours_carry" else "per-template per-batch RMS K; no carry-over")
            for method in args.methods
        },
        "same-sequential-partitions-for-both-solvers": True,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not args.preserve_manifest:
        (args.results_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    coordinator_tag = '_'.join(args.methods)
    if args.methods == ["misocp"]:
        coordinator_tag += '_' + '_'.join(args.datasets) + '_K' + '_'.join(f'{k:g}' for k in args.k_values)
    coordinator_path = args.results_dir / f"coordinator_{coordinator_tag}.json"
    coordinator_path.write_text(json.dumps({"pid": os.getpid(), "methods": args.methods,
                                           "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                encoding="utf-8")
    # Separate phases keep a long MISOCP from starving the continuous baseline.
    phases = [
        ("local_l1", [t for t in tasks if t["method"] == "l1_socp" and t["batch_size"] is not None], args.workers),
        ("local_misocp", [t for t in tasks if t["method"] == "misocp" and t["batch_size"] is not None], min(2, args.workers)),
        ("local_ours", [t for t in tasks if t["method"] == "ours_carry"], args.workers),
    ]
    for phase, phase_tasks, workers in phases:
        if not phase_tasks:
            continue
        print(json.dumps({"phase": phase, "tasks": len(phase_tasks), "workers": workers}), flush=True)
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(_run_task, task): task for task in phase_tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    print(json.dumps(future.result()), flush=True)
                except Exception as exc:
                    error = {"task": {key: str(value) if isinstance(value, Path) else value
                                      for key, value in task.items()},
                             "error": f"{type(exc).__name__}: {exc}"}
                    with (args.results_dir / "task_errors.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(error) + "\n")
                    if task["method"] == "misocp":
                        tag = f'{task["case_name"]}_misocp_K{task["k"]:g}_B{task["batch_size"]}'
                        _finalize_misocp_failure(args.results_dir/tag, dict(status="worker_failed", **error))
                    print(json.dumps(error), flush=True)
    _write_summary_table(args.results_dir)


if __name__ == "__main__":
    main()
