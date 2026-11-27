"""Scale row/column repair jointly in row count and attributes per row.

Each method runs in its own process.  Timeouts and failures are recorded, not
silently omitted.  All methods receive the same complete dirty table and
general sparse linear row/lag-one column constraints.
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .energy_greedy_benchmark import expressions, solve_energy_greedy
from .general_linear_conditioned_benchmark import Spec, build_system
from ..baselines.solvers import Problem, solve_l1_socp


METHODS = ("uniform_lp", "sparse_socp", "ours_global", "ours_window", "sequential_lp")
ROW_PATTERN = (0.8, 3.0, -1.2, 0.5, 1.7, -0.45, 0.9, -0.75)
TEMPORAL_PATTERN = ((0.7, -1.1), (1.15, -0.65), (0.85, -1.25), (1.3, -0.9))


def make_problem(n: int, m: int, seed: int, density: float, k: float):
    if m < 4 or m % 4:
        raise ValueError("m must be a multiple of 4")
    rng = np.random.default_rng(83_071 + seed)
    clean = np.zeros((n, m), dtype=float)
    clean[0] = rng.normal(0.0, 0.005, m)
    for t in range(1, n):
        clean[t] = 0.82 * clean[t - 1] + rng.normal(0.0, 0.004, m)
    block = 4 if m == 4 else 8
    blocks = m // block
    specs: list[Spec] = []
    row_by_t: list[list[Spec]] = [[] for _ in range(n)]
    col_by_t: list[list[Spec]] = [[] for _ in range(n)]
    for t in range(n):
        for b in range(blocks):
            attrs = tuple(range(b * block, (b + 1) * block))
            spec = Spec(tuple(t * m + a for a in attrs), ROW_PATTERN[:block],
                        -0.16, 0.16, b, "row")
            specs.append(spec)
            row_by_t[t].append(spec)
    for t in range(1, n):
        for a in range(m):
            coefs = TEMPORAL_PATTERN[a % len(TEMPORAL_PATTERN)]
            spec = Spec((t * m + a, (t - 1) * m + a), coefs,
                        -0.095, 0.095, blocks + a, "column")
            specs.append(spec)
            col_by_t[t].append(spec)
    flat = clean.reshape(-1)
    max_clean = max(
        max(s.lower - np.dot(s.coeffs, flat[list(s.cells)]),
            np.dot(s.coeffs, flat[list(s.cells)]) - s.upper, 0.0)
        for s in specs
    )
    if max_clean > 1e-10:
        raise ValueError(f"Clean data violate constraints by {max_clean}")
    # One violation-conditioned injection protocol for every (n,m) case.
    inject_rng = np.random.default_rng(91_071 + seed + int(round(density * 10000)))
    chosen = inject_rng.choice(n * m, max(1, int(round(n * m * density))), replace=False)
    dirty_flat = flat.copy()
    for cell in chosen:
        t, attr = divmod(int(cell), m)
        candidates = [row_by_t[t][attr // block]]
        if t > 0:
            candidates.append(col_by_t[t][attr])
        if t + 1 < n:
            candidates.append(col_by_t[t + 1][attr])
        target = candidates[int(inject_rng.integers(len(candidates)))]
        coefficient = target.coeffs[target.cells.index(int(cell))]
        expression = float(np.dot(target.coeffs, dirty_flat[list(target.cells)]))
        direction = 1.0 if inject_rng.random() < 0.5 else -1.0
        bound = target.upper if direction > 0 else target.lower
        desired = bound + direction * float(inject_rng.uniform(0.025, 0.065))
        dirty_flat[cell] += (desired - expression) / coefficient
    dirty = dirty_flat.reshape(n, m)
    system = replace(build_system(dirty, clean, specs), k_tolerance=k)
    return system, specs, row_by_t, col_by_t, chosen


def constraint_matrix(system):
    q, d = len(system.cells), system.original.size
    row = np.concatenate([np.full(len(c), j, dtype=np.int32) for j, c in enumerate(system.cells)])
    col = np.concatenate(system.cells)
    data = np.concatenate(system.coeffs)
    return sparse.csr_matrix((data, (row, col)), shape=(q, d))


def sparse_problem(system):
    d = system.original.size
    return Problem(
        original=system.original, clean=system.clean, matrix=constraint_matrix(system),
        lower=system.lower, upper=system.upper, groups=system.groups,
        variable_lower=(system.original-4.0 if system.variable_lower is None else system.variable_lower),
        variable_upper=(system.original+4.0 if system.variable_upper is None else system.variable_upper),
        scale=system.scale, error_mask=np.abs(system.original - system.clean) > 1e-9,
        attribute_edit_cost=np.ones(d), k_tolerance=system.k_tolerance,
        n=system.n, m=system.m, scenario="wide_scale",
    )


def uniform_lp(system):
    matrix = constraint_matrix(system)
    d, q = system.original.size, matrix.shape[0]
    eye = sparse.eye(d, format="csr")
    zeros = sparse.csr_matrix((q, d))
    a_ub = sparse.vstack((
        sparse.hstack((matrix, zeros)), sparse.hstack((-matrix, zeros)),
        sparse.hstack((eye, -eye)), sparse.hstack((-eye, -eye)),
    ), format="csr")
    relax = system.widths * system.k_tolerance
    b_ub = np.concatenate((system.upper + relax, -system.lower + relax,
                           system.original, -system.original))
    objective = np.concatenate((np.zeros(d), 1.0 / system.scale))
    bounds = list(zip(system.original - 4.0, system.original + 4.0)) + [(0, None)] * d
    result = linprog(objective, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return result.x[:d] if result.success else None, result.message


def sequential_lp(system, row_by_t, col_by_t):
    n, m = system.n, system.m
    dirty = system.original.reshape(n, m)
    scale = system.scale.reshape(n, m)
    repaired = np.empty_like(dirty)
    variables = 3 * m
    objective = np.zeros(variables)
    objective[m:] = np.tile(1.0 / scale[0], 2)
    equality = np.zeros((m, variables))
    attr = np.arange(m)
    equality[attr, attr] = 1.0
    equality[attr, m + attr] = -1.0
    equality[attr, 2 * m + attr] = 1.0
    bounds = [(None, None)] * m + [(0, None)] * (2 * m)
    for t in range(n):
        aub, bub = [], []
        for spec in row_by_t[t]:
            local = np.zeros(variables)
            for cell, coef in zip(spec.cells, spec.coeffs):
                local[cell % m] = coef
            cap = system.k_tolerance * (spec.upper - spec.lower)
            aub.extend((local, -local))
            bub.extend((spec.upper + cap, -spec.lower + cap))
        if t:
            for spec in col_by_t[t]:
                local = np.zeros(variables)
                local[spec.cells[0] % m] = spec.coeffs[0]
                fixed = spec.coeffs[1] * repaired[t - 1, spec.cells[1] % m]
                cap = system.k_tolerance * (spec.upper - spec.lower)
                aub.extend((local, -local))
                bub.extend((spec.upper + cap - fixed, -spec.lower + cap + fixed))
        result = linprog(objective,
                         A_ub=np.asarray(aub) if aub else None,
                         b_ub=np.asarray(bub) if bub else None,
                         A_eq=equality, b_eq=dirty[t], bounds=bounds, method="highs")
        if not result.success:
            return None, f"failed_at_row_{t}"
        repaired[t] = result.x[:m]
    return repaired.reshape(-1), "optimal"


def ours_global(system):
    greedy, status, _ = solve_energy_greedy(system, prune_support=False,
                                            shortlist_fraction=0.25)
    if greedy is None:
        return solve_l1_socp(sparse_problem(system))
    support = set(int(i) for i in np.flatnonzero(np.abs(greedy - system.original) > 1e-4))
    if not support:
        return greedy, "greedy_feasible"
    polished, polish_status = solve_l1_socp(sparse_problem(system), support=support)
    return (polished, polish_status) if polished is not None else (greedy, status)


def build_local_window_system(system, row_by_t, col_by_t, repaired, start, stop):
    """Reduce committed past cells to constants; preserve all local coefficients."""
    n, m = system.n, system.m
    dirty = system.original.reshape(n, m)
    clean = system.clean.reshape(n, m)
    local_specs = []
    for t in range(start, stop):
        for family in (row_by_t[t], col_by_t[t]):
            for spec in family:
                indices, coefficients, fixed = [], [], 0.0
                for cell, coefficient in zip(spec.cells,spec.coeffs):
                    if cell >= stop*m:
                        raise ValueError('constraint references an uncommitted future cell')
                    if cell < start*m:
                        fixed += coefficient*repaired[cell//m,cell % m]
                    else:
                        indices.append(cell-start*m);coefficients.append(coefficient)
                if not indices:
                    raise ValueError('constraint must be anchored in current span')
                local_specs.append(Spec(tuple(indices),tuple(coefficients),
                                        spec.lower-fixed,spec.upper-fixed,spec.group,
                                        'boundary' if any(c<start*m for c in spec.cells) else spec.kind))
    return replace(build_system(dirty[start:stop], clean[start:stop], local_specs),
                   scale=system.scale[start * m:stop * m].copy(),
                   activation_cost=system.activation_cost[start * m:stop * m].copy(),
                   k_tolerance=system.k_tolerance,
                   variable_lower=(None if system.variable_lower is None else system.variable_lower[start*m:stop*m].copy()),
                   variable_upper=(None if system.variable_upper is None else system.variable_upper[start*m:stop*m].copy()))


def ours_window(system, row_by_t, col_by_t, window: int):
    n, m = system.n, system.m
    dirty = system.original.reshape(n, m)
    repaired = np.empty_like(dirty)
    fallbacks = 0
    for start in range(0, n, window):
        stop = min(n, start + window)
        local = build_local_window_system(system, row_by_t, col_by_t,
                                          repaired, start, stop)
        x, status, _ = solve_energy_greedy(local, prune_support=False,
                                            shortlist_fraction=0.25)
        if x is None:
            x, status = solve_l1_socp(sparse_problem(local))
            fallbacks += 1
        if x is None:
            return None, f"window_failed_{start}", fallbacks
        repaired[start:stop] = x.reshape(stop - start, m)
    return repaired.reshape(-1), "feasible", fallbacks


def evaluate(system, x):
    expression = expressions(system, x)
    v = np.maximum.reduce((system.lower - expression, expression - system.upper,
                           np.zeros_like(expression))) / system.widths
    count = np.bincount(system.groups)
    energy = np.bincount(system.groups, weights=v * v)
    rms = float(np.max(np.sqrt(energy[count > 0] / count[count > 0])))
    changed = np.abs(x - system.original) > 1e-4
    truth = np.abs(system.original - system.clean) > 1e-9
    tp = int(np.count_nonzero(changed & truth))
    fp = int(np.count_nonzero(changed & ~truth))
    fn = int(np.count_nonzero(~changed & truth))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    support_f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return dict(feasible=rms <= system.k_tolerance + 2e-6, max_rms=rms,
                cell_changes=int(np.count_nonzero(changed)),
                value_movement=float(np.sum(np.abs(x - system.original) / system.scale)),
                gt_mae=float(np.mean(np.abs(x - system.clean))),
                support_f1=support_f1,
                violating_instances=int(np.count_nonzero(v > 1e-10)))


def worker(args):
    # Bound a single solver process even when its internal sparse factorization
    # expands unexpectedly.  This is a resource limit, not a method failure.
    limit = int(args.memory_gb * 1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    start = time.perf_counter()
    system, specs, row_by_t, col_by_t, injected = make_problem(
        args.n, args.m, args.seed, args.density, args.k
    )
    setup = time.perf_counter() - start
    start = time.perf_counter()
    fallbacks = 0
    if args.method == "uniform_lp":
        x, status = uniform_lp(system)
    elif args.method == "sparse_socp":
        x, status = solve_l1_socp(sparse_problem(system))
    elif args.method == "ours_global":
        x, status = ours_global(system)
    elif args.method == "ours_window":
        x, status, fallbacks = ours_window(system, row_by_t, col_by_t, args.window)
    else:
        x, status = sequential_lp(system, row_by_t, col_by_t)
    elapsed = time.perf_counter() - start
    row = dict(n=args.n, m=args.m, seed=args.seed, density=args.density, k=args.k,
               method=args.method, status=str(status), setup_s=setup,
               runtime_s=elapsed, total_s=setup + elapsed,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               variables=system.original.size, constraints=len(system.cells),
               nnz=sum(len(c) for c in system.cells), fallbacks=fallbacks,
               injected_cells=len(injected))
    if x is not None:
        row.update(evaluate(system, x))
    print(json.dumps(row), flush=True)


def orchestrate(args):
    output = args.output_dir / "wide_scale_runs.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = ([tuple(map(int, item.lower().split("x"))) for item in args.cases]
             if args.cases else [(n, m) for n in args.ns for m in args.ms])
    batch = dict(cases=cases, seeds=args.seeds, density=args.density, k=args.k,
                 methods=args.methods, timeout_sec=args.timeout_sec,
                 memory_gb=args.memory_gb, window=args.window)
    manifest_path = args.output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.setdefault("batches", []).append(batch)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    fields = ("n", "m", "seed", "density", "k", "method", "status", "setup_s",
              "runtime_s", "total_s", "peak_rss_mb", "variables", "constraints",
              "nnz", "fallbacks", "injected_cells", "feasible", "max_rms",
              "cell_changes", "value_movement", "gt_mae", "support_f1", "violating_instances", "error")
    existing = set()
    if output.exists():
        with output.open(newline="", encoding="utf-8") as handle:
            existing = {(int(r["n"]), int(r["m"]), int(r["seed"]), r["method"])
                        for r in csv.DictReader(handle)}
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not existing:
            writer.writeheader()
        for n, m in cases:
            for seed in args.seeds:
                for method in args.methods:
                        if (n, m, seed, method) in existing:
                            continue
                        command = [sys.executable, "-m",
                                   "research.repair_design.experiments.core.wide_scale_benchmark",
                                   "--worker", "--n", str(n),
                                   "--m", str(m), "--seed", str(seed), "--density", str(args.density),
                                   "--k", str(args.k), "--method", method, "--window", str(args.window),
                                   "--memory-gb", str(args.memory_gb)]
                        try:
                            completed = subprocess.run(command, capture_output=True, text=True,
                                                       timeout=args.timeout_sec,
                                                       cwd=Path(__file__).resolve().parents[4])
                            if completed.returncode:
                                row = dict(n=n, m=m, seed=seed, density=args.density, k=args.k,
                                           method=method, status="error",
                                           error=(completed.stderr or completed.stdout)[-300:])
                            else:
                                row = json.loads(completed.stdout.strip().splitlines()[-1])
                        except subprocess.TimeoutExpired:
                            row = dict(n=n, m=m, seed=seed, density=args.density, k=args.k,
                                       method=method, status="timeout",
                                       error=f"exceeded {args.timeout_sec}s process wall time")
                        writer.writerow(row)
                        handle.flush()
                        print(json.dumps({key: row.get(key) for key in
                            ("n", "m", "seed", "method", "status", "runtime_s", "feasible")}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--m", type=int, default=4)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--density", type=float, default=0.02)
    parser.add_argument("--k", type=float, default=0.05)
    parser.add_argument("--method", choices=METHODS, default="uniform_lp")
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--memory-gb", type=float, default=8.0)
    parser.add_argument("--ns", type=int, nargs="+", default=[120, 500, 1000])
    parser.add_argument("--ms", type=int, nargs="+", default=[4, 16, 64])
    parser.add_argument("--cases", nargs="+", help="Explicit N x m cases, e.g. 1000x16 5000x4")
    parser.add_argument("--seeds", type=int, nargs="+", default=[50])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        if args.output_dir is None:
            parser.error("--output-dir is required")
        orchestrate(args)


if __name__ == "__main__":
    main()
