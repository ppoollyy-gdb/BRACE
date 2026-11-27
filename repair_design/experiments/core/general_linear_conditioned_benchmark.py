"""General-coefficient, violation-conditioned repair benchmark.

This is the canonical follow-up experiment.  Every constraint is represented
as a sparse linear interval ``lower <= a @ x <= upper``.  Errors are injected
by selecting a cell and one incident constraint, then moving that cell across
the selected bound with a margin.  Thus every injected cell has an explicit
violation target; a counterfactual audit still measures cancellation between
multiple injections.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .energy_greedy_benchmark import SparseSystem, expressions, solve_energy_greedy
from ..baselines.solvers import Problem, solve_l1_socp


CHANGE_EPS = 1e-4
K = 0.08


@dataclass(frozen=True)
class Spec:
    cells: tuple[int, ...]
    coeffs: tuple[float, ...]
    lower: float
    upper: float
    group: int
    kind: str


def coefficient_family(name: str) -> tuple[np.ndarray, list[tuple[float, float]]]:
    if name == "family_a":
        rows = np.asarray([[0.8, 3.0, -1.2, 0.5], [-1.1, 0.6, 2.2, -0.7]])
        temporal = [(0.7, -1.1), (1.15, -0.65), (0.85, -1.25), (1.3, -0.9)]
    elif name == "family_b":
        rows = np.asarray([[1.7, -0.45, 0.9, 1.25], [-0.55, 1.4, -1.8, 0.75]])
        temporal = [(1.2, -0.55), (0.65, -1.35), (1.4, -0.8), (0.9, -1.15)]
    else:
        raise ValueError(name)
    return rows, temporal


def generate_clean(seed: int, n: int, family: str) -> tuple[np.ndarray, list[Spec]]:
    rng = np.random.default_rng(8101 + seed)
    values = np.zeros((n, 4), dtype=float)
    values[0] = rng.normal(0.0, 0.018, 4)
    for t in range(1, n):
        values[t] = 0.82 * values[t - 1] + rng.normal(0.0, 0.012, 4)
    row_coeffs, temporal = coefficient_family(family)
    specs: list[Spec] = []
    for t in range(n):
        for r, coeff in enumerate(row_coeffs):
            cells = tuple(4 * t + a for a in range(4))
            specs.append(Spec(cells, tuple(coeff), -0.16, 0.16, r, "row"))
    for t in range(1, n):
        for a, (alpha, beta) in enumerate(temporal):
            specs.append(
                Spec(
                    (4 * t + a, 4 * (t - 1) + a),
                    (alpha, beta),
                    -0.095,
                    0.095,
                    2 + a,
                    "column",
                )
            )
    # Reject only the rare random-walk draw that is not strictly feasible.
    # The generated ranges are deliberately wide relative to clean noise.
    values_flat = values.reshape(-1)
    max_v = max(
        max(spec.lower - np.dot(spec.coeffs, values_flat[list(spec.cells)]), 0.0,
            np.dot(spec.coeffs, values_flat[list(spec.cells)]) - spec.upper)
        for spec in specs
    )
    if max_v > 1e-10:
        return generate_clean(seed + 100_000, n, family)
    return values, specs


def inject_conditioned(
    clean: np.ndarray,
    specs: list[Spec],
    seed: int,
    density: float,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    rng = np.random.default_rng(9107 + seed + int(density * 10000))
    total = clean.size
    count = max(1, int(round(total * density)))
    chosen_cells = rng.choice(total, count, replace=False)
    incident: dict[int, list[int]] = {c: [] for c in range(total)}
    for j, spec in enumerate(specs):
        for cell, coefficient in zip(spec.cells, spec.coeffs):
            if abs(coefficient) > 1e-14:
                incident[cell].append(j)
    dirty = clean.reshape(-1).copy()
    targets: list[int] = []
    for cell in chosen_cells:
        candidates = incident[int(cell)]
        target = int(rng.choice(candidates))
        spec = specs[target]
        coeff = spec.coeffs[spec.cells.index(int(cell))]
        base = float(np.dot(spec.coeffs, dirty[list(spec.cells)]))
        direction = 1.0 if rng.random() < 0.5 else -1.0
        boundary = spec.upper if direction > 0 else spec.lower
        # Cross the boundary by a fixed margin plus a random overshoot.
        desired = boundary + direction * float(rng.uniform(0.025, 0.065))
        dirty[int(cell)] += (desired - base) / coeff
        targets.append(target)
    return dirty.reshape(clean.shape), np.asarray(chosen_cells, dtype=int), targets


def build_system(dirty: np.ndarray, clean: np.ndarray, specs: list[Spec]) -> SparseSystem:
    cells = [np.asarray(s.cells, dtype=int) for s in specs]
    coeffs = [np.asarray(s.coeffs, dtype=float) for s in specs]
    lower = np.asarray([s.lower for s in specs], dtype=float)
    upper = np.asarray([s.upper for s in specs], dtype=float)
    groups = np.asarray([s.group for s in specs], dtype=int)
    incident: list[list[tuple[int, float]]] = [[] for _ in range(dirty.size)]
    for j, (idx, coef) in enumerate(zip(cells, coeffs)):
        for cell, value in zip(idx, coef):
            if abs(value) > 1e-14:
                incident[int(cell)].append((j, float(value)))
    center = np.median(dirty, axis=0)
    mad = np.median(np.abs(dirty - center), axis=0)
    scale = np.tile(np.maximum(1.4826 * mad, 0.02), dirty.shape[0])
    return SparseSystem(
        original=dirty.reshape(-1).copy(),
        clean=clean.reshape(-1).copy(),
        scale=scale,
        lower=lower,
        upper=upper,
        groups=groups,
        cells=cells,
        coeffs=coeffs,
        incident=incident,
        activation_cost=np.ones(dirty.size),
        k_tolerance=K,
        n=dirty.shape[0],
        m=dirty.shape[1],
    )


def dense_problem_generic(system: SparseSystem) -> Problem:
    d = system.original.size
    q = len(system.cells)
    rows = np.zeros((q, d))
    for j, (idx, coef) in enumerate(zip(system.cells, system.coeffs)):
        rows[j, idx] = coef
    return Problem(
        original=system.original,
        clean=system.clean,
        matrix=rows,
        lower=system.lower,
        upper=system.upper,
        groups=system.groups,
        # This is only a numerical safety box, not a data-derived cleaning
        # rule.  General coefficients can require a larger raw delta when a
        # selected coefficient is below one.
        variable_lower=system.original - 4.0,
        variable_upper=system.original + 4.0,
        scale=system.scale,
        error_mask=np.abs(system.original - system.clean) > 1e-9,
        attribute_edit_cost=np.ones(d),
        k_tolerance=system.k_tolerance,
        n=system.n,
        m=system.m,
        scenario="general_linear",
    )


def direct_lp(system: SparseSystem) -> np.ndarray | None:
    d, q = system.original.size, len(system.cells)
    rows = np.concatenate([np.full(len(i), j) for j, i in enumerate(system.cells)])
    cols = np.concatenate(system.cells)
    vals = np.concatenate(system.coeffs)
    matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(q, d))
    eye = sparse.eye(d, format="csr")
    zeros = sparse.csr_matrix((q, d))
    a_ub = sparse.vstack([
        sparse.hstack([matrix, zeros]), sparse.hstack([-matrix, zeros]),
        sparse.hstack([eye, -eye]), sparse.hstack([-eye, -eye])], format="csr")
    relax = (system.upper - system.lower) * K
    b_ub = np.concatenate([system.upper + relax, -system.lower + relax,
                           system.original, -system.original])
    c = np.concatenate([np.zeros(d), 1.0 / system.scale])
    bounds = list(zip(system.original - 4.0, system.original + 4.0)) + [(0, None)] * d
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return None if not result.success else result.x[:d]


def mtsclean_general(system: SparseSystem, specs: list[Spec], k: float) -> np.ndarray | None:
    """Sequential LP analogue of MTSClean for general row/lag-one columns."""
    n, m = system.n, system.m
    repaired = np.zeros((n, m))
    variables = 3 * m
    objective = np.zeros(variables)
    objective[m:] = 1.0 / np.tile(system.scale[:m], 2)
    equality = np.zeros((m, variables))
    for a in range(m):
        equality[a, a] = 1.0
        equality[a, m + a] = -1.0
        equality[a, 2 * m + a] = 1.0
    bounds = [(None, None)] * m + [(0, None)] * (2 * m)
    row_specs = [s for s in specs if s.kind == "row"]
    col_specs = [s for s in specs if s.kind == "column"]
    for t in range(n):
        aub, bub = [], []
        for spec in row_specs:
            local = np.zeros(variables)
            for cell, coef in zip(spec.cells, spec.coeffs):
                if cell // m == t:
                    local[cell % m] = coef
            width = spec.upper - spec.lower
            aub.extend([local, -local])
            bub.extend([spec.upper + width * k, -spec.lower + width * k])
        if t:
            for spec in col_specs:
                current = spec.cells[0]
                previous = spec.cells[1]
                if current // m != t:
                    continue
                attr = current % m
                local = np.zeros(variables)
                local[attr] = spec.coeffs[0]
                fixed = spec.coeffs[1] * repaired[t - 1, attr]
                width = spec.upper - spec.lower
                aub.extend([local, -local])
                bub.extend([spec.upper + width * k - fixed,
                            -spec.lower + width * k + fixed])
        result = linprog(objective, A_ub=np.asarray(aub), b_ub=np.asarray(bub),
                         A_eq=equality, b_eq=system.original[t * m:(t + 1) * m],
                         bounds=bounds, method="highs")
        if not result.success:
            return None
        repaired[t] = result.x[:m]
    return repaired.reshape(-1)


def energy(system: SparseSystem, values: np.ndarray) -> tuple[float, set[int], set[int]]:
    expr = expressions(system, values)
    v = np.maximum.reduce([system.lower - expr, expr - system.upper, np.zeros_like(expr)]) / system.widths
    bad = set(int(j) for j in np.flatnonzero(v > 1e-10))
    return float(np.sum(v * v)), bad, set(int(c) for j in bad for c in system.cells[j])


def max_rms(system: SparseSystem, values: np.ndarray) -> float:
    expr = expressions(system, values)
    violation = np.maximum.reduce(
        [system.lower - expr, expr - system.upper, np.zeros_like(expr)]
    ) / system.widths
    return max(
        float(np.sqrt(np.mean(violation[system.groups == group] ** 2)))
        for group in np.unique(system.groups)
    )


def score(system: SparseSystem, clean: np.ndarray, dirty: np.ndarray,
          repaired: np.ndarray, injected: np.ndarray) -> dict:
    flat = repaired.reshape(-1)
    _, bad, incidence = energy(system, flat)
    _, dirty_bad, dirty_incidence = energy(system, dirty.reshape(-1))
    causal = set()
    total_dirty_energy, _, _ = energy(system, dirty.reshape(-1))
    for cell in injected:
        trial = dirty.reshape(-1).copy()
        trial[int(cell)] = clean.reshape(-1)[int(cell)]
        trial_energy, _, _ = energy(system, trial)
        if total_dirty_energy - trial_energy > 1e-10:
            causal.add(int(cell))
    changed = set(int(c) for c in np.flatnonzero(np.abs(flat - system.original) > CHANGE_EPS))
    truth = set(int(c) for c in injected)
    def f1(target: set[int]) -> float:
        tp = len(changed & target)
        p = tp / len(changed) if changed else 1.0
        r = tp / len(target) if target else 1.0
        return 2 * p * r / (p + r) if p + r else 0.0
    return {
        "feasible": max_rms(system, flat) <= K + 2e-6,
        "max_rms": max_rms(system, flat),
        "cell_changes": len(changed),
        "value_movement": float(np.sum(np.abs(flat - system.original) / system.scale)),
        "gt_mae": float(np.mean(np.abs(repaired - clean))),
        "gt_nmae": float(np.mean(np.abs(repaired - clean) / system.scale.reshape(clean.shape))),
        "f1_injected": f1(truth),
        "f1_incident": f1(dirty_incidence),
        "f1_causal": f1(causal),
        "injected_cells": len(truth),
        "incident_cells": len(dirty_incidence),
        "causal_cells": len(causal),
        "dirty_violation_instances": len(dirty_bad),
        "repaired_violation_instances": len(bad),
        "new_violation_instances": len(bad - dirty_bad),
    }


METHODS = ("ours", "direct_socp", "direct_lp", "mtsclean_hard", "mtsclean_lp")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(50, 55)))
    parser.add_argument("--densities", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20])
    parser.add_argument("--families", nargs="+", default=["family_a", "family_b"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for family in args.families:
        for seed in args.seeds:
            clean, specs = generate_clean(seed, args.n, family)
            for density in args.densities:
                dirty, injected, targets = inject_conditioned(clean, specs, seed, density)
                system = build_system(dirty, clean, specs)
                dense = dense_problem_generic(system)
                for method in METHODS:
                    start = time.perf_counter()
                    calls = 0
                    if method == "ours":
                        repaired, status, detail = solve_energy_greedy(system, prune_support=False)
                        if repaired is None:
                            repaired, status = solve_l1_socp(dense)
                            calls = 1
                        else:
                            support = set(int(c) for c in np.flatnonzero(np.abs(repaired - system.original) > CHANGE_EPS))
                            polished, polish_status = solve_l1_socp(dense, support=support) if support else (repaired, "feasible")
                            calls = int(bool(support))
                            if polished is not None:
                                repaired, status = polished, polish_status
                    elif method == "direct_socp":
                        repaired, status = solve_l1_socp(dense)
                        calls = 1
                    elif method == "direct_lp":
                        repaired = direct_lp(system)
                        status = "optimal" if repaired is not None else "failed"
                        calls = 1
                    elif method == "mtsclean_hard":
                        repaired = mtsclean_general(system, specs, 0.0)
                        status = "optimal" if repaired is not None else "failed"
                        calls = args.n
                    else:
                        repaired = mtsclean_general(system, specs, K)
                        status = "optimal" if repaired is not None else "failed"
                        calls = args.n
                    row = {"family": family, "seed": seed, "n": args.n, "error_density": density,
                           "method": method, "status": status, "runtime_s": time.perf_counter() - start,
                           "solver_calls": calls}
                    if repaired is not None:
                        row.update(score(system, clean, dirty, repaired.reshape(clean.shape), injected))
                    records.append(row)
                    print(json.dumps(row), flush=True)
    fields = sorted({k for row in records for k in row})
    with (args.output_dir / "general_linear_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    (args.output_dir / "general_linear_runs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
