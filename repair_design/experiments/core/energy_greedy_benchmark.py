"""Solver-free squared-violation greedy repair experiments.

RMS constraints are maintained as squared-energy budgets, so the greedy
algorithm itself uses no LP/SOCP.  An optional single fixed-support SOCP can
polish values after support selection.
"""

from __future__ import annotations

import time
import heapq
from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from ..baselines.solvers import Problem


def _top_proxy_candidates(candidate_cells: np.ndarray, proxy: np.ndarray,
                          keep: int) -> np.ndarray:
    """Return the exact deterministic top-k order without sorting all cells.

    The previous full lexsort sorted every active candidate although callers
    retain at most a few hundred. Partition finds the boundary score in linear
    time; tied boundary scores are resolved by cell index to preserve the old
    lexsort's exact ordering.
    """
    candidates = np.asarray(candidate_cells, dtype=int)
    # For small window neighborhoods, sorting the short vector is cheaper
    # than setting up the partition/tie-resolution path.
    if candidates.size <= 512 or keep >= candidates.size:
        return candidates[np.lexsort((candidates, -proxy[candidates]))[:keep]]
    values = proxy[candidates]
    threshold = np.partition(values, values.size - keep)[values.size - keep]
    above = np.flatnonzero(values > threshold)
    tied = np.flatnonzero(values == threshold)
    tied = tied[np.argsort(candidates[tied], kind="stable")]
    selected_positions = np.concatenate((above, tied[:keep - above.size]))
    selected = candidates[selected_positions]
    return selected[np.lexsort((selected, -proxy[selected]))]


@dataclass
class SparseSystem:
    original: np.ndarray
    clean: np.ndarray
    scale: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    groups: np.ndarray
    cells: list[np.ndarray]
    coeffs: list[np.ndarray]
    incident: list[list[tuple[int, float]]]
    activation_cost: np.ndarray
    k_tolerance: float
    n: int
    m: int
    variable_lower: np.ndarray | None = None
    variable_upper: np.ndarray | None = None

    @cached_property
    def temporal_span(self) -> int:
        return max((int(cells.max()//self.m-cells.min()//self.m)
                    for cells in self.cells),default=0)

    @cached_property
    def widths(self) -> np.ndarray:
        return self.upper - self.lower

    @cached_property
    def group_ids(self) -> np.ndarray:
        return np.unique(self.groups)

    @cached_property
    def incident_indices(self) -> tuple[np.ndarray, ...]:
        return tuple(
            np.fromiter((j for j, _ in incident), dtype=int)
            for incident in self.incident
        )

    @cached_property
    def incident_coefficients(self) -> tuple[np.ndarray, ...]:
        return tuple(
            np.fromiter((coefficient for _, coefficient in incident), dtype=float)
            for incident in self.incident
        )


def infer_segment_activation_cost(values: np.ndarray) -> np.ndarray:
    """Data-driven tie-breaker for persistent row-violation segments.

    For the current A+B-C row template, a sustained level shift produces a
    contiguous run of row violations and large entry/exit jumps in the
    corrupted attribute.  We only introduce a preference when both signals
    are strong; isolated and diffuse violations retain uniform costs.
    """
    matrix = np.asarray(values, dtype=float).reshape(-1, 3)
    n = matrix.shape[0]
    costs = np.ones_like(matrix)
    if n < 4:
        return costs.reshape(-1)
    row_expr = matrix[:, 0] + matrix[:, 1] - matrix[:, 2]
    violated = np.abs(row_expr) > 0.025 + 1e-10
    differences = np.diff(matrix, axis=0)
    center = np.median(differences, axis=0)
    diff_scale = np.maximum(
        1.4826 * np.median(np.abs(differences - center), axis=0), 0.025
    )

    start = 0
    while start < n:
        if not violated[start]:
            start += 1
            continue
        stop = start
        while stop + 1 < n and violated[stop + 1]:
            stop += 1
        if stop - start + 1 >= 3:
            boundary = np.zeros(3)
            if start > 0:
                boundary += np.abs(matrix[start] - matrix[start - 1]) / diff_scale
            if stop + 1 < n:
                boundary += np.abs(matrix[stop + 1] - matrix[stop]) / diff_scale
            order = np.argsort(-boundary)
            best = int(order[0])
            second = float(boundary[order[1]])
            if boundary[best] >= 4.0 and boundary[best] >= 1.5 * max(second, 1e-9):
                costs[start : stop + 1, :] = 1.35
                costs[start : stop + 1, best] = 0.45
        start = stop + 1
    return costs.reshape(-1)


def sparse_from_problem(problem: "Problem") -> SparseSystem:
    cells: list[np.ndarray] = []
    coeffs: list[np.ndarray] = []
    incident: list[list[tuple[int, float]]] = [
        [] for _ in range(problem.original.size)
    ]
    for j, row in enumerate(problem.matrix):
        indices = np.flatnonzero(np.abs(row) > 0)
        values = row[indices].astype(float)
        cells.append(indices)
        coeffs.append(values)
        for cell, coefficient in zip(indices, values):
            incident[int(cell)].append((j, float(coefficient)))
    return SparseSystem(
        original=problem.original.copy(),
        clean=problem.clean.copy(),
        scale=problem.scale.copy(),
        lower=problem.lower.copy(),
        upper=problem.upper.copy(),
        groups=problem.groups.copy(),
        cells=cells,
        coeffs=coeffs,
        incident=incident,
        activation_cost=infer_segment_activation_cost(problem.original),
        k_tolerance=problem.k_tolerance,
        n=problem.n,
        m=problem.m,
    )


def expressions(system: SparseSystem, values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            float(np.dot(coefs, values[indices]))
            for indices, coefs in zip(system.cells, system.coeffs)
        ]
    )


def violation_value(system: SparseSystem, j: int, expression: float) -> float:
    return max(
        system.lower[j] - expression,
        expression - system.upper[j],
        0.0,
    ) / system.widths[j]


def energy_state(system: SparseSystem, expr: np.ndarray):
    violation = np.maximum.reduce(
        [system.lower - expr, expr - system.upper, np.zeros_like(expr)]
    ) / system.widths
    group_count = np.bincount(system.groups)
    energy = np.bincount(system.groups, weights=violation**2)
    budget = group_count * system.k_tolerance**2
    return violation, energy, budget


def group_weights(energy: np.ndarray, budget: np.ndarray) -> np.ndarray:
    ratio = energy / np.maximum(budget, 1e-12)
    # Protect all groups, while strongly prioritizing those over budget.
    return (1.0 + 30.0 * np.maximum(ratio - 1.0, 0.0)) / np.maximum(
        budget, 1e-12
    )


def temporal_activation_cost(original, n, m, strength=0.25):
    """Bounded ranking preference from observed temporal curvature, not truth."""
    if not 0 <= strength <= 1:
        raise ValueError("temporal prior strength must lie in [0, 1]")
    matrix = np.asarray(original, dtype=float).reshape(n, m)
    if n < 3 or strength == 0:
        return np.ones(matrix.size)
    residual = np.zeros_like(matrix)
    residual[1:-1] = matrix[1:-1] - 0.5 * (matrix[:-2] + matrix[2:])
    center = np.median(residual[1:-1], axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(residual[1:-1] - center), axis=0), 0.02)
    suspicious = np.minimum(np.abs(residual - center) / scale, 8.0) / 8.0
    suspicious[[0, -1]] = 0.0
    return (1.0 / (1.0 + strength * suspicious)).reshape(-1)


def best_cell_delta(
    system: SparseSystem,
    values: np.ndarray,
    expr: np.ndarray,
    cell: int,
    weights: np.ndarray,
    movement_weight: float,
    adaptive_delta: bool = False,
    stationary_screen: bool = False,
    screen_diagnostics: dict | None = None,
    current_piece_fastpath: bool = False,
    fast_diagnostics: dict | None = None,
    compiled_delta: bool = False,
) -> tuple[float, float]:
    """Return (delta, local objective decrease) using exact 1-D breakpoints."""
    current = values[cell]
    original = system.original[cell]
    incident_j = system.incident_indices[cell]
    coefficients = system.incident_coefficients[cell]
    if incident_j.size == 0:
        delta = float(original - current)
        gain = movement_weight * abs(current - original) / system.scale[cell]
        return delta, float(gain)
    local_expr = expr[incident_j]
    local_lower = system.lower[incident_j]
    local_upper = system.upper[incident_j]
    local_width = system.widths[incident_j]
    local_weights = weights[system.groups[incident_j]]
    if (stationary_screen and current == original and movement_weight > 0
            and np.all(local_weights >= 0) and np.all(local_lower <= local_upper)):
        if screen_diagnostics is not None:
            screen_diagnostics["stationary_screen_checks"] = screen_diagnostics.get("stationary_screen_checks", 0) + 1
        # At the original value, the L1 subgradient is [-lambda/s, lambda/s].
        # A smooth gradient strictly inside this interval certifies delta=0
        # as the unique minimizer of the convex local objective. Uncertain
        # floating-point cases still use the complete breakpoint calculation.
        residual = local_expr - np.clip(local_expr, local_lower, local_upper)
        terms = 2.0 * local_weights * residual * coefficients / local_width**2
        gradient = float(np.sum(terms))
        threshold = movement_weight / system.scale[cell]
        factor = (32 + 8 * incident_j.size) * np.finfo(float).eps
        margin = factor * (1.0 + float(np.sum(np.abs(terms))) + threshold)
        local_cost = float(np.sum(local_weights * (residual / local_width)**2))
        if (abs(gradient) + margin < threshold
                and factor * max(1.0, local_cost) < 1e-12):
            if screen_diagnostics is not None:
                screen_diagnostics["stationary_screen_skips"] = screen_diagnostics.get("stationary_screen_skips", 0) + 1
            return 0.0, 0.0
    if adaptive_delta:
        # A fixed raw-value box is not coefficient invariant: a small
        # |c| can require a larger value displacement to cross a boundary.
        # Use the incident one-dimensional breakpoints to enlarge the box,
        # while retaining a finite safety cap for pathological inputs.
        required = [1.25]
        required.extend(np.abs((local_lower - local_expr) / coefficients).tolist())
        required.extend(np.abs((local_upper - local_expr) / coefficients).tolist())
        span = min(20.0, max(required) * 1.10)
    else:
        span = 1.25
    delta_lower = original - span - current
    delta_upper = original + span - current
    if system.variable_lower is not None:
        delta_lower = float(system.variable_lower[cell])-current
        delta_upper = float(system.variable_upper[cell])-current
    if compiled_delta:
        from .delta_kernel import compiled_local_delta
        return compiled_local_delta(local_expr, local_lower, local_upper, coefficients,
                                    local_width, local_weights, current, original,
                                    system.scale[cell], movement_weight, delta_lower, delta_upper)
    breakpoints = np.concatenate((
        np.asarray([delta_lower, delta_upper, original - current]),
        (local_lower - local_expr) / coefficients,
        (local_upper - local_expr) / coefficients,
    ))
    if current_piece_fastpath and current == original and np.all(local_weights >= 0):
        if fast_diagnostics is not None:
            fast_diagnostics["quadratic_fast_checks"] += 1
        below, above = local_expr < local_lower, local_expr > local_upper
        intercept = np.where(below, (local_lower-local_expr)/local_width,
                             np.where(above, (local_expr-local_upper)/local_width, 0.0))
        slope = np.where(below, -coefficients/local_width,
                        np.where(above, coefficients/local_width, 0.0))
        quadratic = float((local_weights*slope**2).sum())
        linear = float((2.0*local_weights*intercept*slope).sum())
        penalty = movement_weight / system.scale[cell]
        if quadratic > 1e-18 and abs(linear) > penalty:
            candidate = -(linear + np.sign(-linear)*penalty) / (2.0*quadratic)
            negative, positive = breakpoints[breakpoints < 0], breakpoints[breakpoints > 0]
            left = float(np.max(negative)) if candidate < 0 and negative.size else 0.0
            right = float(np.min(positive)) if candidate > 0 and positive.size else 0.0
            test = local_expr + candidate*coefficients
            if (left < candidate < right
                    and np.array_equal(test < local_lower, below)
                    and np.array_equal(test > local_upper, above)):
                trial = np.array([left, candidate, right, 0.0])
                trial_expr = local_expr[None, :] + trial[:, None]*coefficients[None, :]
                violation = np.maximum.reduce([local_lower[None, :]-trial_expr,
                    trial_expr-local_upper[None, :], np.zeros_like(trial_expr)]) / local_width
                objective = (movement_weight*np.abs(current+trial-original)/system.scale[cell]
                             + (violation**2*local_weights).sum(axis=1))
                margin = 128*np.finfo(float).eps*(1.0 + np.max(np.abs(objective)))
                if min(objective[0], objective[2]) - objective[1] > margin:
                    if fast_diagnostics is not None:
                        fast_diagnostics["quadratic_fast_hits"] += 1
                    return float(candidate), float(objective[3]-objective[1])
    points = np.unique(
        np.clip(breakpoints, delta_lower, delta_upper)
    )

    left = points[:-1]
    right = points[1:]
    valid_intervals = right - left > 1e-14
    left = left[valid_intervals]
    right = right[valid_intervals]
    midpoint = 0.5 * (left + right)
    test = local_expr[None, :] + midpoint[:, None] * coefficients[None, :]
    below = test < local_lower[None, :]
    above = test > local_upper[None, :]
    intercept = np.where(
        below,
        (local_lower - local_expr)[None, :] / local_width[None, :],
        np.where(
            above,
            (local_expr - local_upper)[None, :] / local_width[None, :],
            0.0,
        ),
    )
    slope = np.where(
        below,
        -coefficients[None, :] / local_width[None, :],
        np.where(
            above,
            coefficients[None, :] / local_width[None, :],
            0.0,
        ),
    )
    quadratic = (local_weights[None, :] * slope**2).sum(axis=1)
    linear = (2.0 * local_weights[None, :] * intercept * slope).sum(axis=1)
    derivative_constant = linear + (
        movement_weight * np.sign(current + midpoint - original) / system.scale[cell]
    )
    stationary = np.divide(
        -derivative_constant,
        2.0 * quadratic,
        out=np.zeros_like(derivative_constant),
        where=quadratic > 1e-18,
    )
    valid_stationary = (
        (quadratic > 1e-18) & (stationary >= left) & (stationary <= right)
    )
    # Evaluate every breakpoint/stationary point in one small dense batch.
    # The previous implementation called the Python objective once per point
    # and then evaluated the winning point a second time.
    candidate_array = np.unique(np.concatenate((
        points, stationary[valid_stationary], np.asarray([0.0]),
    )))
    candidate_expr = (
        local_expr[None, :] + candidate_array[:, None] * coefficients[None, :]
    )
    candidate_violation = np.maximum.reduce(
        [
            local_lower[None, :] - candidate_expr,
            candidate_expr - local_upper[None, :],
            np.zeros_like(candidate_expr),
        ]
    ) / local_width[None, :]
    objectives = (
        movement_weight
        * np.abs(current + candidate_array - original)
        / system.scale[cell]
        + (candidate_violation**2 * local_weights[None, :]).sum(axis=1)
    )
    zero_index = int(np.searchsorted(candidate_array, 0.0))
    baseline = float(objectives[zero_index])
    best_index = int(np.argmin(objectives))
    return float(candidate_array[best_index]), float(baseline - objectives[best_index])


def apply_delta(
    system: SparseSystem,
    values: np.ndarray,
    expr: np.ndarray,
    energy: np.ndarray,
    cell: int,
    delta: float,
) -> None:
    if abs(delta) <= 1e-14:
        return
    for j, coefficient in system.incident[cell]:
        old_violation = violation_value(system, j, expr[j])
        new_expression = expr[j] + coefficient * delta
        new_violation = violation_value(system, j, new_expression)
        energy[system.groups[j]] += new_violation**2 - old_violation**2
        expr[j] = new_expression
    values[cell] += delta


def feasible(energy: np.ndarray, budget: np.ndarray, tolerance: float = 1e-12) -> bool:
    return bool(np.all(energy <= budget + tolerance))


def _priority_support_sweep(system, values, expr, energy, selected, score,
                            max_updates, time_limit_reached):
    """Fixed-weight best-coordinate updates, invalidating instance neighbors.

    A cell may be revisited after a neighbor changes. The caller must rebuild
    the heap if weights change. Bound accepted updates, not distinct cells.
    """
    support = set(selected)
    versions = {cell: 0 for cell in support}
    heap = []
    evaluations = 0
    modified = set()

    def refresh(cell):
        nonlocal evaluations
        delta, gain = score(cell)
        evaluations += 1
        versions[cell] += 1
        heapq.heappush(heap, (-gain, cell, versions[cell], delta))

    for cell in sorted(support):
        if time_limit_reached():
            return modified, evaluations, True
        refresh(cell)
    for _ in range(max_updates):
        while heap:
            negative_gain, cell, version, delta = heapq.heappop(heap)
            if version == versions[cell]:
                break
        else:
            break
        if -negative_gain <= 1e-10:
            break
        if abs(delta) <= 1e-10:
            continue
        if time_limit_reached():
            return modified, evaluations, True
        apply_delta(system, values, expr, energy, cell, delta)
        modified.add(cell)
        affected = {cell}
        for j, _ in system.incident[cell]:
            affected.update(int(c) for c in system.cells[j] if int(c) in support)
        for neighbor in sorted(affected):
            if time_limit_reached():
                return modified, evaluations, True
            refresh(neighbor)
    return modified, evaluations, False


def piecewise_shrink_alpha(system, expr, energy, budget, cell, displacement):
    """Intersect quadratic budget intervals along a single-cell restoration.

    Returns a continuous alpha candidate; the caller must verify it before use.
    """
    incident = system.incident[cell]
    if not incident:
        return 0.0
    indices = np.array([j for j, _ in incident], dtype=int)
    slope = np.array([c * displacement for _, c in incident])
    intercept = expr[indices] - slope
    groups, inverse = np.unique(system.groups[indices], return_inverse=True)
    widths = system.widths[indices]
    lower, upper = system.lower[indices], system.upper[indices]
    old = np.maximum.reduce([lower - expr[indices], expr[indices] - upper,
                             np.zeros(len(indices))]) / widths
    constant = energy[groups] - np.bincount(inverse, weights=old**2,
                                           minlength=len(groups)) - budget[groups]
    nonzero = slope != 0
    crossings = np.concatenate([(lower[nonzero] - intercept[nonzero]) / slope[nonzero],
                                (upper[nonzero] - intercept[nonzero]) / slope[nonzero]])
    breaks = np.unique(np.r_[0.0, crossings[(crossings > 0) & (crossings < 1)], 1.0])
    for left, right in zip(breaks[:-1], breaks[1:]):
        midpoint = (left + right) / 2
        value = intercept + slope * midpoint
        below, above = value < lower, value > upper
        a = np.where(below, -slope, np.where(above, slope, 0)) / widths
        b = np.where(below, lower - intercept,
                     np.where(above, intercept - upper, 0)) / widths
        aa = np.bincount(inverse, weights=a*a, minlength=len(groups))
        bb = np.bincount(inverse, weights=2*a*b, minlength=len(groups))
        cc = constant + np.bincount(inverse, weights=b*b, minlength=len(groups))
        lo, hi = left, right
        for A, B, C in zip(aa, bb, cc):
            if A == 0:
                if B == 0:
                    if C > 1e-12:
                        hi = -1.0
                        break
                elif B > 0:
                    hi = min(hi, -C / B)
                else:
                    lo = max(lo, -C / B)
                continue
            discriminant = B*B - 4*A*C
            if discriminant < 0:
                hi = -1.0
                break
            root = np.sqrt(discriminant)
            # Stable quadratic roots avoid cancellation near complete restoration.
            q = -0.5 * (B + np.copysign(root, B))
            roots = (-B / (2*A),) * 2 if q == 0 else (q / A, C / q)
            lo, hi = max(lo, min(roots)), min(hi, max(roots))
        if lo <= hi:
            return float(np.clip(lo, 0, 1))
    return 1.0


def shrink_selected(
    system: SparseSystem,
    values: np.ndarray,
    expr: np.ndarray,
    energy: np.ndarray,
    budget: np.ndarray,
    selected: set[int],
    sweeps: int = 3,
    deadline: float | None = None,
    binary_grid: bool = False,
    analytic: bool = False,
    local_checks: bool = False,
    restore_first: bool = False,
) -> bool:
    """Move selected values toward the original while preserving budgets."""
    grid = np.linspace(0.0, 1.0, 33)
    # Ignoring unrelated groups is valid only from a feasible starting point.
    local_checks = local_checks and feasible(energy, budget)
    for sweep in range(sweeps):
        changed = False
        cells = list(selected)
        visits = ([(True, cell) for cell in cells] if restore_first and sweep == 0 else [])
        visits.extend((False, cell) for cell in cells)
        for restore_only, cell in visits:
            if deadline is not None and time.perf_counter() >= deadline:
                return False
            displacement = values[cell] - system.original[cell]
            if abs(displacement) <= 1e-8:
                selected.discard(cell)
                continue
            if local_checks:
                touched = np.unique([system.groups[j] for j, _ in system.incident[cell]])
                group_positions = {group: i for i, group in enumerate(touched)}

            def alpha_feasible(alpha):
                delta = (alpha - 1.0) * displacement
                candidate_energy = energy[touched].copy() if local_checks else energy.copy()
                for j, coefficient in system.incident[cell]:
                    old_v = violation_value(system, j, expr[j])
                    new_v = violation_value(system, j, expr[j] + coefficient * delta)
                    group = system.groups[j]
                    candidate_energy[group_positions[group] if local_checks else group] += new_v**2 - old_v**2
                return feasible(candidate_energy, budget[touched] if local_checks else budget)

            alpha = None
            if restore_only:
                if not alpha_feasible(0.0):
                    continue
                alpha = 0.0
            elif analytic and feasible(energy, budget):
                candidate = piecewise_shrink_alpha(system, expr, energy, budget,
                                                   cell, displacement)
                # Verify the original energy predicate, moving slightly inward
                # only for roundoff at a quadratic root. Otherwise use the grid.
                for trial in (candidate, min(1.0, candidate + 1e-10)):
                    if alpha_feasible(trial):
                        alpha = trial
                        break
            if alpha is not None:
                delta = (alpha - 1.0) * displacement
            elif (binary_grid or analytic) and feasible(energy, budget):
                # Each group energy is convex along this line. Its feasible
                # interval contains alpha=1, so feasible grid points form a
                # suffix, even though energy itself need not be monotone.
                low, high = -1, len(grid) - 1
                while high - low > 1:
                    if deadline is not None and time.perf_counter() >= deadline:
                        return False
                    middle = (low + high) // 2
                    if alpha_feasible(grid[middle]):
                        high = middle
                    else:
                        low = middle
                delta = (grid[high] - 1.0) * displacement
            else:
                # Retain exhaustive behavior when no feasible endpoint is known.
                feasible_alphas = []
                for alpha in grid:
                    if deadline is not None and time.perf_counter() >= deadline:
                        return False
                    if alpha_feasible(alpha):
                        feasible_alphas.append((alpha, (alpha - 1.0) * displacement))
                if not feasible_alphas:
                    continue
                _, delta = min(feasible_alphas, key=lambda item: item[0])
            if abs(delta) > 1e-7:
                apply_delta(system, values, expr, energy, cell, delta)
                changed = True
            if abs(values[cell] - system.original[cell]) <= 1e-4:
                selected.discard(cell)
        if not changed:
            break
    return True


def fit_fixed_support(
    system: SparseSystem,
    support: set[int],
    max_sweeps: int = 80,
    budget_override: np.ndarray | None = None,
    initial_values: np.ndarray | None = None,
    fixed_cells: set[int] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Find a feasible value assignment on a fixed support without a solver.

    For a fixed support, squared hinge violation is convex.  Cyclic exact
    one-dimensional updates therefore provide a cheap feasibility oracle for
    deletion/exchange search.  Failure means "not found", not a proof of
    infeasibility.
    """
    values = (system.original.copy() if initial_values is None
              else initial_values.copy())
    fixed = set() if fixed_cells is None else set(fixed_cells)
    expr = expressions(system, values)
    _, energy, budget = energy_state(system, expr)
    if budget_override is not None:
        if budget_override.shape != budget.shape or np.any(budget_override < 0):
            raise ValueError("budget_override must match the nonnegative group budget array")
        budget = budget_override.copy()
    if feasible(energy, budget):
        return values, expr, energy
    if not support:
        return None, None, None

    previous_ratio = np.inf
    stalled = 0
    for _ in range(max_sweeps):
        weights = group_weights(energy, budget)
        total_gain = 0.0
        # Gauss-Seidel updates: later cells see the changes made by earlier ones.
        for cell in sorted(support - fixed):
            delta, gain = best_cell_delta(
                system, values, expr, cell, weights, movement_weight=0.0
            )
            if gain > 1e-12 and abs(delta) > 1e-12:
                apply_delta(system, values, expr, energy, cell, delta)
                total_gain += gain
        if feasible(energy, budget):
            shrink_selected(system, values, expr, energy, budget,
                            set(support) - fixed)
            return values, expr, energy
        ratio = float(np.max(energy / np.maximum(budget, 1e-12)))
        if total_gain <= 1e-12 or previous_ratio - ratio <= 1e-10:
            stalled += 1
        else:
            stalled = 0
        if stalled >= 5:
            break
        previous_ratio = ratio
    return None, None, None


def prune_support_solver_free(
    system: SparseSystem,
    selected: set[int],
    values: np.ndarray,
    budget_override: np.ndarray | None = None,
    max_tests: int | None = None,
    fit_sweeps: int = 80,
) -> tuple[np.ndarray, set[int], int]:
    """Backward-delete redundant edits using only coordinate calculations.

    ``max_tests`` bounds the number of cell-deletion attempts; ``fit_sweeps``
    bounds each fixed-support coordinate-feasibility test.
    """
    if max_tests is not None and max_tests < 0:
        raise ValueError("max_tests must be nonnegative")
    if fit_sweeps <= 0:
        raise ValueError("fit_sweeps must be positive")
    tests = 0
    # First try cells with the smallest current movement: they are often
    # auxiliary choices made by an early greedy iteration.
    order = sorted(
        selected,
        key=lambda cell: abs(values[cell] - system.original[cell]) / system.scale[cell],
    )
    current = set(selected)
    current_values = values
    for cell in order:
        if max_tests is not None and tests >= max_tests:
            break
        candidate = current - {cell}
        fitted, _, _ = fit_fixed_support(
            system, candidate, max_sweeps=fit_sweeps,
            budget_override=budget_override,
        )
        tests += 1
        if fitted is not None:
            current = candidate
            current_values = fitted
    return current_values, current, tests


def prune_support_warm_start(
    system: SparseSystem,
    selected: set[int],
    values: np.ndarray,
    budget_override: np.ndarray | None = None,
    max_tests: int | None = None,
    fit_sweeps: int = 20,
    fixed_cells: set[int] | None = None,
    ranking: str = "magnitude",
) -> tuple[np.ndarray, set[int], int]:
    """Try bounded cell deletions from a feasible warm start.

    Each accepted deletion is refit from the current feasible assignment. The
    per-group energy cap is tightened to the assignment immediately before
    deletion, so pruning cannot consume additional RMS carryover. Callers may
    freeze boundary cells shared with the next window.
    """
    if max_tests is not None and max_tests < 0:
        raise ValueError("max_tests must be nonnegative")
    if fit_sweeps <= 0:
        raise ValueError("fit_sweeps must be positive")
    if ranking not in ("magnitude", "energy_risk"):
        raise ValueError("ranking must be magnitude or energy_risk")
    fixed = set() if fixed_cells is None else set(fixed_cells)
    current_values = values.copy()
    current = set(selected)
    if budget_override is not None:
        _, _, system_budget = energy_state(system, expressions(system, current_values))
        if (budget_override.shape != system_budget.shape
                or np.any(budget_override < 0)):
            raise ValueError("budget_override must match the nonnegative group budget array")

    def magnitude_key(cell: int) -> tuple[float, float]:
        return (
            abs(current_values[cell] - system.original[cell]) / system.scale[cell],
            float(cell),
        )

    def energy_risk_key(
        cell: int, current_expr: np.ndarray, budget: np.ndarray,
    ) -> tuple[float, float, float]:
        # Estimate the exact per-group energy change from deleting this cell,
        # before paying for a coordinate refit. Prefer cells whose deletion
        # least worsens any normalized group budget, then those with the
        # smallest total positive energy increase.
        group_delta = np.zeros_like(budget)
        reset_delta = system.original[cell] - current_values[cell]
        for constraint, coefficient in system.incident[cell]:
            old_violation = violation_value(system, constraint, current_expr[constraint])
            new_violation = violation_value(
                system, constraint,
                current_expr[constraint] + coefficient * reset_delta,
            )
            group_delta[system.groups[constraint]] += (
                new_violation**2 - old_violation**2
            )
        positive = np.maximum(group_delta, 0.0) / np.maximum(budget, 1e-12)
        return (
            float(np.max(positive)) if positive.size else 0.0,
            float(np.sum(positive)),
            magnitude_key(cell)[0],
        )

    tests = 0
    attempted: set[int] = set()
    while max_tests is None or tests < max_tests:
        candidates = current - fixed - attempted
        if not candidates:
            break
        current_expr = expressions(system, current_values)
        _, current_energy, fit_budget = energy_state(system, current_expr)
        if budget_override is not None:
            fit_budget = budget_override.copy()
        if ranking == "energy_risk":
            key = lambda cell: energy_risk_key(cell, current_expr, fit_budget)
        else:
            key = magnitude_key
        cell = min(candidates, key=key)
        # Keep every RMS group at or below its pre-deletion energy. This makes
        # the carry available to later windows no smaller after an accepted prune.
        preserve_energy_budget = np.minimum(fit_budget, current_energy + 1e-8)
        initial = current_values.copy()
        initial[cell] = system.original[cell]
        candidate = current - {cell}
        fitted, _, _ = fit_fixed_support(
            system, candidate, max_sweeps=fit_sweeps,
            budget_override=preserve_energy_budget,
            initial_values=initial, fixed_cells=fixed,
        )
        tests += 1
        attempted.add(cell)
        if fitted is not None:
            current_values = fitted
            current = set(np.flatnonzero(
                np.abs(current_values - system.original) > 1e-4
            ).tolist())
            attempted.clear()
    return current_values, current, tests


def solve_energy_greedy(
    system: SparseSystem,
    movement_weight: float = 1e-3,
    coordinate_sweeps: int = 1,
    prune_support: bool = True,
    active_candidates: bool = True,
    use_activation_cost: bool = True,
    adaptive_delta: bool = False,
    shortlist_fraction: float | None = None,
    budget_override: np.ndarray | None = None,
    coordinate_policy: str = "all",
    coordinate_order: str = "set",
    shrink: bool = True,
    shortlist_max: int | None = None,
    weight_refresh_interval: int = 1,
    cache_candidate_scores: bool = False,
    lazy_candidate_bounds: bool = False,
    trace_iterations: bool = False,
    max_iterations: int | None = None,
    global_coordinate_interval: int = 0,
    stall_recovery_sweeps: int = 0,
    time_limit_s: float | None = None,
    time_limit_gate_fraction: float | None = None,
    time_limit_gate_active_groups: int | None = None,
    binary_shrink: bool = False,
    analytic_shrink: bool = False,
    shrink_local_checks: bool = False,
    shrink_restore_first: bool = False,
    recovery_stationary_screen: bool = False,
    stall_recovery_max_total: int | None = None,
    batch_stationary_screen: bool = False,
    current_piece_fastpath: bool = False,
    compiled_delta: bool = False,
    state_out: dict | None = None,
    candidate_hops: int = 0,
    stall_recovery_order: str = "insertion",
    actionable_candidates_only: bool = False,
    recovery_certifier: Callable[[np.ndarray], bool] | None = None,
    without_joint_selection: bool = False,
    without_readjustment: bool = False,
    freeze_candidate_evaluations: bool = False,
) -> tuple[np.ndarray | None, str, dict]:
    if without_readjustment:
        coordinate_sweeps = 0
        stall_recovery_sweeps = 0
        stall_recovery_max_total = 0
    if without_joint_selection:
        lazy_candidate_bounds = False

    if stall_recovery_order not in ("insertion", "dynamic_gain"):
        raise ValueError("stall_recovery_order must be insertion or dynamic_gain")
    if candidate_hops not in (0, 1):
        raise ValueError("candidate_hops must be 0 or 1")
    if coordinate_policy not in ("all", "affected"):
        raise ValueError("coordinate_policy must be 'all' or 'affected'")
    if coordinate_order not in ("set", "insertion", "gain"):
        raise ValueError("coordinate_order must be 'set', 'insertion', or 'gain'")
    if coordinate_sweeps < 0:
        raise ValueError("coordinate_sweeps must be nonnegative")
    if shortlist_max is not None and shortlist_max <= 0:
        raise ValueError("shortlist_max must be positive")
    if weight_refresh_interval < 0:
        raise ValueError("weight_refresh_interval must be nonnegative")
    if max_iterations is not None and max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if global_coordinate_interval < 0:
        raise ValueError("global_coordinate_interval must be nonnegative")
    if stall_recovery_sweeps < 0:
        raise ValueError("stall_recovery_sweeps must be nonnegative")
    if stall_recovery_max_total is not None and stall_recovery_max_total < 0:
        raise ValueError("stall_recovery_max_total must be nonnegative")
    if batch_stationary_screen and not recovery_stationary_screen:
        raise ValueError("batch screening requires recovery_stationary_screen")
    if time_limit_s is not None and time_limit_s <= 0:
        raise ValueError("time_limit_s must be positive")
    if time_limit_gate_fraction is not None:
        if not 0 < time_limit_gate_fraction <= 1:
            raise ValueError("time_limit_gate_fraction must be in (0, 1]")
        if time_limit_s is None or time_limit_gate_active_groups is None:
            raise ValueError("time limit gate requires a limit and active group count")
        if time_limit_gate_active_groups <= 0:
            raise ValueError("time_limit_gate_active_groups must be positive")
    if cache_candidate_scores and weight_refresh_interval == 1:
        # Dynamic group weights change the score of every cell in the group,
        # so there is no exact cross-iteration cache to reuse.
        cache_candidate_scores = False
    values = system.original.copy()
    expr = expressions(system, values)
    _, energy, budget = energy_state(system, expr)
    if budget_override is not None:
        if budget_override.shape != budget.shape or np.any(budget_override < 0):
            raise ValueError("budget_override must match the nonnegative group budget array")
        budget = budget_override.copy()
    # Use the already-computed initial energy; the window caller need not
    # recompute every expression just to decide whether the short cap applies.
    if (time_limit_gate_fraction is not None
            and np.count_nonzero(energy > budget + 1e-8)
            / time_limit_gate_active_groups >= time_limit_gate_fraction):
        time_limit_s = None
    selected: set[int] = set()
    selected_order: list[int] = []
    score_evaluations = 0
    candidate_evaluations = 0
    coordinate_evaluations = 0
    iterations = 0
    candidate_cache_hits = 0
    candidate_bound_skips = 0
    stationary_diagnostics = dict(stationary_screen_checks=0, stationary_screen_skips=0,
                                  quadratic_fast_checks=0, quadratic_fast_hits=0,
                                  tiny_candidate_skips=0)
    score_delta = (partial(best_cell_delta, current_piece_fastpath=current_piece_fastpath,
                           compiled_delta=compiled_delta,
                           fast_diagnostics=stationary_diagnostics)
                   if current_piece_fastpath or compiled_delta else best_cell_delta)
    global_score_refreshes = 0
    forced_weight_refreshes = 0
    active_fallback_scans = 0
    full_fallback_scans = 0
    recovery_sweeps = 0
    consecutive_recovery_sweeps = 0
    max_shortlist_size = 0
    score_cache: dict[int, tuple[float, float]] = {}
    weights = None
    iteration_trace: list[dict] = []
    started_at = time.perf_counter()

    def capture_state():
        if state_out is not None:
            state_out["values"] = values.copy()
            state_out["selected_cells"] = tuple(sorted(selected))
            state_out["incremental_energy"] = energy.copy()

    def time_limit_reached() -> bool:
        return (time_limit_s is not None
                and time.perf_counter() - started_at >= time_limit_s)

    def time_limit_diagnostics() -> dict:
        ratio = energy / np.maximum(budget, 1e-12)
        return {
            **stationary_diagnostics,
            "solver_calls": 0,
            "greedy_iterations": iterations,
            "score_evaluations": score_evaluations,
            "candidate_evaluations": candidate_evaluations,
            "coordinate_evaluations": coordinate_evaluations,
            "support_tests": 0,
            "candidate_cache_hits": candidate_cache_hits,
            "candidate_bound_skips": candidate_bound_skips,
            "global_score_refreshes": global_score_refreshes,
            "forced_weight_refreshes": forced_weight_refreshes,
            "active_fallback_scans": active_fallback_scans,
            "full_fallback_scans": full_fallback_scans,
            "recovery_sweeps": recovery_sweeps,
            "max_shortlist_size": max_shortlist_size,
            "greedy_elapsed_s": time.perf_counter() - started_at,
            "remaining_max_energy_ratio": float(np.max(ratio)),
            "remaining_worst_group": int(np.argmax(ratio)),
            "remaining_over_budget_groups": int(np.count_nonzero(
                energy > budget + 1e-8)),
            "iteration_trace": iteration_trace if trace_iterations else None,
        }

    def time_limit_result():
        # A deadline limits further work, not the validity of a repair already
        # found. Partial shrink moves preserve feasibility; verify from values
        # before accepting, rather than discarding them and invoking a solver.
        diagnostics = time_limit_diagnostics()
        _, verified_energy, _ = energy_state(system, expressions(system, values))
        if feasible(verified_energy, budget, tolerance=1e-7):
            diagnostics["deadline_feasible_accepted"] = 1
            return values.copy(), "greedy_feasible", diagnostics
        capture_state()
        return None, "greedy_time_limit", diagnostics

    # Static flattened incidence makes active-set construction and proxy
    # accumulation linear NumPy operations.  Previously each iteration
    # revisited every active constraint separately for every incident cell.
    edge_constraints = np.repeat(
        np.arange(len(system.cells), dtype=int),
        np.fromiter((len(indices) for indices in system.cells), dtype=int),
    )
    edge_cells = np.concatenate(system.cells).astype(int, copy=False)
    edge_coefficients = np.concatenate(system.coeffs)
    edge_abs_coefficients = np.abs(edge_coefficients)
    screen_factor = ((32 + 8 * np.bincount(edge_cells, minlength=values.size))
                     * np.finfo(float).eps if batch_stationary_screen else None)

    if freeze_candidate_evaluations:
        frozen_values, frozen_expr = values.copy(), expr.copy()
        frozen_weights = group_weights(energy, budget)
        frozen_violation = np.maximum.reduce(
            [system.lower-frozen_expr, frozen_expr-system.upper, np.zeros_like(expr)]
        ) / system.widths
        frozen_bound = np.bincount(edge_cells,
            weights=(frozen_weights[system.groups]*frozen_violation**2)[edge_constraints],
            minlength=values.size)
        frozen_bound += movement_weight*np.abs(frozen_values-system.original)/system.scale
        if use_activation_cost:
            frozen_bound /= system.activation_cost
        frozen_scores = {}
        stationary_diagnostics.update(frozen_candidate_evaluations=0,
            frozen_candidate_cache_hits=0, frozen_max_evaluations_per_cell=0)

    def frozen_candidate_score(cell):
        if cell not in frozen_scores:
            frozen_scores[cell] = score_delta(system, frozen_values, frozen_expr, cell,
                frozen_weights, movement_weight, adaptive_delta=adaptive_delta)
            stationary_diagnostics['frozen_candidate_evaluations'] += 1
            stationary_diagnostics['frozen_max_evaluations_per_cell'] = 1
        else:
            stationary_diagnostics['frozen_candidate_cache_hits'] += 1
        return frozen_scores[cell]

    def proxy_order(cells):
        # Same incident-violation proxy used by the original shortlist.
        constraint_proxy = weights[system.groups] * violation / system.widths
        scores = np.bincount(edge_cells,
            weights=constraint_proxy[edge_constraints] * edge_abs_coefficients,
            minlength=values.size)
        cells = np.asarray(cells, dtype=int)
        return _top_proxy_candidates(cells, scores, len(cells))

    def batch_zero_gain_mask():
        if movement_weight <= 0 or np.any(weights < 0) or np.any(system.lower > system.upper):
            return np.zeros(values.size, dtype=bool)
        residual = expr - np.clip(expr, system.lower, system.upper)
        terms = (2.0 * weights[system.groups[edge_constraints]]
                 * residual[edge_constraints] * edge_coefficients
                 / system.widths[edge_constraints]**2)
        gradient = np.bincount(edge_cells, weights=terms, minlength=values.size)
        absolute_sum = np.bincount(edge_cells, weights=np.abs(terms), minlength=values.size)
        cost = weights[system.groups] * (residual / system.widths)**2
        local_cost = np.bincount(edge_cells, weights=cost[edge_constraints], minlength=values.size)
        threshold = movement_weight / system.scale
        margin = screen_factor * (1.0 + absolute_sum + threshold)
        return ((values == system.original) & (np.abs(gradient) + margin < threshold)
                & (screen_factor * np.maximum(1.0, local_cost) < 1e-12))

    def batch_recovery_score(cell):
        if values[cell] == system.original[cell]:
            stationary_diagnostics["stationary_screen_checks"] += 1
        if screening_mask[cell]:
            stationary_diagnostics["stationary_screen_skips"] += 1
            return 0.0, 0.0
        return score_delta(system, values, expr, cell, weights, movement_weight,
                               adaptive_delta=adaptive_delta)

    while not feasible(energy, budget):
        screening_mask = None
        if time_limit_reached():
            return time_limit_result()
        if max_iterations is not None and iterations >= max_iterations:
            return None, "greedy_diagnostic_limit", {
                **stationary_diagnostics,
                "solver_calls": 0,
                "greedy_iterations": iterations,
                "score_evaluations": score_evaluations,
                "candidate_evaluations": candidate_evaluations,
                "coordinate_evaluations": coordinate_evaluations,
                "support_tests": 0,
                "candidate_cache_hits": candidate_cache_hits,
                "candidate_bound_skips": candidate_bound_skips,
                "global_score_refreshes": global_score_refreshes,
                "forced_weight_refreshes": forced_weight_refreshes,
                "active_fallback_scans": active_fallback_scans,
                "full_fallback_scans": full_fallback_scans,
                "recovery_sweeps": recovery_sweeps,
                "max_shortlist_size": max_shortlist_size,
                "remaining_max_energy_ratio": float(np.max(
                    energy / np.maximum(budget, 1e-12)
                )),
                "remaining_worst_group": int(np.argmax(
                    energy / np.maximum(budget, 1e-12)
                )),
                "remaining_over_budget_groups": int(np.count_nonzero(
                    energy > budget + 1e-8
                )),
                "iteration_trace": iteration_trace if trace_iterations else None,
            }
        refresh_weights = (
            weights is None
            or weight_refresh_interval == 1
            or (weight_refresh_interval > 1 and iterations % weight_refresh_interval == 0)
        )
        if refresh_weights:
            weights = group_weights(energy, budget)
            score_cache.clear()
            global_score_refreshes += 1
        violation = np.maximum.reduce(
            [system.lower - expr, expr - system.upper, np.zeros_like(expr)]
        ) / system.widths
        best_cell = None
        best_delta = 0.0
        best_gain = -np.inf
        if active_candidates:
            over_budget = energy > budget + 1e-8
            active_constraints = over_budget[system.groups] & (violation > 0.0)
            candidate_mask = np.zeros(values.size, dtype=bool)
            candidate_mask[edge_cells[active_constraints[edge_constraints]]] = True
            if candidate_hops:
                # Experimental local expansion: share an actual constraint
                # instance, not merely a template/group. Defaults stay intact.
                adjacent = np.zeros(len(system.cells), dtype=bool)
                adjacent[edge_constraints[candidate_mask[edge_cells]]] = True
                candidate_mask[edge_cells[adjacent[edge_constraints]]] = True
            candidates = np.flatnonzero(candidate_mask)
            # Numerical corner case: retain the complete search as a fallback.
            candidate_cells = candidates if candidates.size else range(values.size)
        else:
            candidate_cells = range(values.size)
        if shortlist_fraction is not None:
            if not 0.0 < shortlist_fraction <= 1.0:
                raise ValueError("shortlist_fraction must be in (0, 1]")
            candidate_cells = list(candidate_cells)
            if len(candidate_cells) > 20:
                constraint_proxy = (
                    weights[system.groups] * violation / system.widths
                )
                proxy = np.bincount(
                    edge_cells,
                    weights=(
                        constraint_proxy[edge_constraints] * edge_abs_coefficients
                    ),
                    minlength=values.size,
                )
                keep = max(20, int(np.ceil(shortlist_fraction * len(candidate_cells))))
                if shortlist_max is not None:
                    keep = min(keep, shortlist_max)
                candidate_array = np.asarray(candidate_cells, dtype=int)
                candidate_cells = _top_proxy_candidates(
                    candidate_array, proxy, keep
                )
        elif shortlist_max is not None:
            candidate_cells = list(candidate_cells)[:shortlist_max]
        max_shortlist_size = max(max_shortlist_size, len(candidate_cells))
        if without_joint_selection:
            candidate_cells = proxy_order(candidate_cells)
        candidate_rank = None
        candidate_upper_bound = None
        if lazy_candidate_bounds and len(candidate_cells):
            # The current local objective is an upper bound on any decrease:
            # every possible post-move objective is nonnegative. Evaluate
            # candidates in descending bound order and stop when the remaining
            # candidates cannot beat the best exact gain already found.
            if freeze_candidate_evaluations:
                # The bound must refer to the same snapshot as frozen gains.
                objective_bound = frozen_bound
            else:
                weighted_violation_energy = weights[system.groups] * violation**2
                objective_bound = np.bincount(
                    edge_cells,
                    weights=weighted_violation_energy[edge_constraints],
                    minlength=values.size,
                )
                objective_bound += (
                    movement_weight * np.abs(values - system.original) / system.scale
                )
                if use_activation_cost:
                    objective_bound /= system.activation_cost
            candidate_cells = np.asarray(candidate_cells, dtype=int)
            candidate_rank = np.empty(values.size, dtype=int)
            candidate_rank[candidate_cells] = np.arange(candidate_cells.size)
            candidate_upper_bound = objective_bound
            candidate_cells = candidate_cells[
                np.argsort(-objective_bound[candidate_cells], kind="stable")
            ]
        tested = np.zeros(values.size, dtype=bool)
        time_limited = False
        best_rank = np.iinfo(np.int64).max
        for position, cell in enumerate(candidate_cells):
            if time_limit_reached():
                time_limited = True
                break
            cell = int(cell)
            if (lazy_candidate_bounds and best_cell is not None
                    and candidate_upper_bound[cell] < best_gain - 1e-12):
                # Candidates are sorted by descending bound, so all later
                # exact evaluations are provably unnecessary.
                candidate_bound_skips += len(candidate_cells) - position
                break
            if cell in selected:
                continue
            tested[cell] = True
            cached = score_cache.get(cell) if cache_candidate_scores else None
            if cached is None:
                if freeze_candidate_evaluations:
                    delta, gain = frozen_candidate_score(cell)
                else:
                    delta, gain = score_delta(
                        system,
                        values,
                        expr,
                        cell,
                        weights,
                        movement_weight,
                        adaptive_delta=adaptive_delta,
                    )
                score_evaluations += 1
                candidate_evaluations += 1
                if cache_candidate_scores:
                    score_cache[cell] = (delta, gain)
            else:
                delta, gain = cached
                candidate_cache_hits += 1
            score = gain / system.activation_cost[cell] if use_activation_cost else gain
            if (actionable_candidates_only or without_joint_selection) and abs(delta) <= 1e-10:
                stationary_diagnostics["tiny_candidate_skips"] += 1
                continue
            rank = candidate_rank[cell] if candidate_rank is not None else 0
            if score > best_gain or (score == best_gain and rank < best_rank):
                best_cell = cell
                best_delta = delta
                best_gain = score
                best_rank = rank
            if without_joint_selection and score > 1e-10 and abs(delta) > 1e-10:
                break
        if time_limited:
            return time_limit_result()
        # A stale periodic-weight shortlist can report no progress even though
        # the current global weights would rank useful active cells highly.
        # Refresh and retry the bounded shortlist before widening the search.
        if (
            active_candidates
            and best_gain <= 1e-10
            and cache_candidate_scores
            and not refresh_weights
        ):
            weights = group_weights(energy, budget)
            score_cache.clear()
            global_score_refreshes += 1
            forced_weight_refreshes += 1
            refreshed_cells = candidates if candidates.size else np.arange(values.size)
            if shortlist_fraction is not None and len(refreshed_cells) > 20:
                constraint_proxy = weights[system.groups] * violation / system.widths
                proxy = np.bincount(
                    edge_cells,
                    weights=constraint_proxy[edge_constraints] * edge_abs_coefficients,
                    minlength=values.size,
                )
                keep = max(20, int(np.ceil(shortlist_fraction * len(refreshed_cells))))
                if shortlist_max is not None:
                    keep = min(keep, shortlist_max)
                refreshed_cells = _top_proxy_candidates(
                    refreshed_cells, proxy, keep
                )
            elif shortlist_max is not None:
                refreshed_cells = refreshed_cells[:shortlist_max]
            best_cell = None
            best_delta = 0.0
            best_gain = -np.inf
            tested[:] = False
            if batch_stationary_screen:
                screening_mask = batch_zero_gain_mask()
            if without_joint_selection:
                refreshed_cells = proxy_order(refreshed_cells)
            for cell in refreshed_cells:
                if time_limit_reached():
                    time_limited = True
                    break
                cell = int(cell)
                if cell in selected:
                    continue
                tested[cell] = True
                if freeze_candidate_evaluations:
                    delta, gain = frozen_candidate_score(cell)
                elif batch_stationary_screen:
                    delta, gain = batch_recovery_score(cell)
                else:
                    delta, gain = score_delta(
                        system, values, expr, cell, weights, movement_weight,
                        adaptive_delta=adaptive_delta,
                        stationary_screen=recovery_stationary_screen,
                        screen_diagnostics=stationary_diagnostics,
                    )
                score_evaluations += 1
                candidate_evaluations += 1
                score_cache[cell] = (delta, gain)
                score = gain / system.activation_cost[cell] if use_activation_cost else gain
                if (actionable_candidates_only or without_joint_selection) and abs(delta) <= 1e-10:
                    stationary_diagnostics["tiny_candidate_skips"] += 1
                    continue
                if score > best_gain:
                    best_cell = cell
                    best_delta = delta
                    best_gain = score
                if without_joint_selection and score > 1e-10 and abs(delta) > 1e-10:
                    break
            if time_limited:
                return time_limit_result()
        # If the proxy shortlist misses progress, check the remaining active
        # neighborhood only; unrelated table cells are no longer scanned.
        if active_candidates and best_gain <= 1e-10 and candidates.size:
            active_fallback_scans += 1
            if batch_stationary_screen and screening_mask is None:
                screening_mask = batch_zero_gain_mask()
            fallback_candidates = proxy_order(candidates) if without_joint_selection else candidates
            for raw_cell in fallback_candidates:
                if time_limit_reached():
                    time_limited = True
                    break
                cell = int(raw_cell)
                if cell in selected or tested[cell]:
                    continue
                cached = score_cache.get(cell) if cache_candidate_scores else None
                if cached is None:
                    if freeze_candidate_evaluations:
                        delta, gain = frozen_candidate_score(cell)
                    elif batch_stationary_screen:
                        delta, gain = batch_recovery_score(cell)
                    else:
                        delta, gain = score_delta(
                            system, values, expr, cell, weights, movement_weight,
                            adaptive_delta=adaptive_delta,
                            stationary_screen=recovery_stationary_screen,
                            screen_diagnostics=stationary_diagnostics,
                        )
                    score_evaluations += 1
                    candidate_evaluations += 1
                    if cache_candidate_scores:
                        score_cache[cell] = (delta, gain)
                else:
                    delta, gain = cached
                    candidate_cache_hits += 1
                tested[cell] = True
                score = gain / system.activation_cost[cell] if use_activation_cost else gain
                if (actionable_candidates_only or without_joint_selection) and abs(delta) <= 1e-10:
                    stationary_diagnostics["tiny_candidate_skips"] += 1
                    continue
                if score > best_gain:
                    best_cell = cell
                    best_delta = delta
                    best_gain = score
                if without_joint_selection and score > 1e-10 and abs(delta) > 1e-10:
                    break
            if time_limited:
                return time_limit_result()
        # When every useful cell in the remaining violated constraints is
        # already selected, adding unrelated support cannot repair that group.
        # Re-coordinate the selected support before declaring a local stall.
        if (
            active_candidates
            and best_gain <= 1e-10
            and selected
            and consecutive_recovery_sweeps < stall_recovery_sweeps
            and (stall_recovery_max_total is None or recovery_sweeps < stall_recovery_max_total)
        ):
            weights = group_weights(energy, budget)
            global_score_refreshes += 1
            score_cache.clear()
            recovered = False
            if stall_recovery_order == "dynamic_gain":
                def recovery_score(cell):
                    return score_delta(system, values, expr, cell, weights,
                                       movement_weight, adaptive_delta=adaptive_delta)

                modified, evaluations, expired = _priority_support_sweep(
                    system, values, expr, energy, selected, recovery_score,
                    len(selected), time_limit_reached)
                score_evaluations += evaluations
                coordinate_evaluations += evaluations
                recovered = bool(modified)
                if expired:
                    return time_limit_result()
            else:
                for cell in selected_order:
                    if time_limit_reached():
                        return time_limit_result()
                    delta, gain = score_delta(
                        system, values, expr, cell, weights, movement_weight,
                        adaptive_delta=adaptive_delta,
                    )
                    score_evaluations += 1
                    coordinate_evaluations += 1
                    if gain > 1e-10 and abs(delta) > 1e-10:
                        apply_delta(system, values, expr, energy, cell, delta)
                        recovered = True
            recovery_sweeps += 1
            consecutive_recovery_sweeps += 1
            if recovery_certifier is not None and recovery_certifier(values):
                # The portable caller supplies original-unit certification.
                # A numerical/internal stop rule must not force further work
                # after that same final acceptance standard is already met.
                diagnostics = time_limit_diagnostics()
                diagnostics["recovery_certified_early"] = True
                return values.copy(), "greedy_terminal_certified", diagnostics
            if recovered:
                continue
        # Do not scan the complete table when active candidates stall. The
        # caller may hand the original problem to a global optimizer; windowed
        # callers have their own local fallback.
        if best_cell is None or best_gain <= 1e-10 or abs(best_delta) <= 1e-10:
            capture_state()
            return None, "greedy_stalled", {
                "stall_reason": ("no_candidate" if best_cell is None else
                                 "no_positive_gain" if best_gain <= 1e-10 else
                                 "delta_too_small"),
                "stall_best_cell": best_cell,
                "stall_best_gain": float(best_gain) if np.isfinite(best_gain) else None,
                "stall_best_delta": float(best_delta),
                "recovery_limit_reached": bool(
                    stall_recovery_max_total is not None
                    and recovery_sweeps >= stall_recovery_max_total),
                "remaining_over_budget_groups": int(np.count_nonzero(energy > budget + 1e-8)),
                "remaining_max_energy_ratio": float(np.max(energy/np.maximum(budget, 1e-12))),
                "remaining_budget_excess_max": float(np.max(energy-budget)),
                "selected_cells": len(selected),
                **stationary_diagnostics,
                "solver_calls": 0,
                "greedy_iterations": iterations,
                "score_evaluations": score_evaluations,
                "candidate_evaluations": candidate_evaluations,
                "coordinate_evaluations": coordinate_evaluations,
                "support_tests": 0,
                "candidate_cache_hits": candidate_cache_hits,
                "candidate_bound_skips": candidate_bound_skips,
                "global_score_refreshes": global_score_refreshes,
                "forced_weight_refreshes": forced_weight_refreshes,
                "active_fallback_scans": active_fallback_scans,
                "full_fallback_scans": full_fallback_scans,
                "recovery_sweeps": recovery_sweeps,
                "max_shortlist_size": max_shortlist_size,
                "iteration_trace": iteration_trace if trace_iterations else None,
            }
        if trace_iterations:
            iteration_trace.append({
                "iteration": iterations,
                "active_candidates": int(len(candidates)) if active_candidates else values.size,
                "shortlist_size": int(len(candidate_cells)),
                "selected_cell": int(best_cell),
                "selected_row": int(best_cell // system.m),
                "selected_attribute": int(best_cell % system.m),
                "best_delta": float(best_delta),
                "best_gain": float(best_gain),
                "max_energy_ratio": float(np.max(energy / np.maximum(budget, 1e-12))),
                "over_budget_groups": int(np.count_nonzero(energy > budget + 1e-8)),
                "score_evaluations_total": score_evaluations,
                "candidate_cache_hits_total": candidate_cache_hits,
                "global_score_refreshes_total": global_score_refreshes,
                "forced_weight_refreshes_total": forced_weight_refreshes,
                "active_fallback_scans_total": active_fallback_scans,
                "full_fallback_scans_total": full_fallback_scans,
                "recovery_sweeps_total": recovery_sweeps,
            })
        selected.add(best_cell)
        selected_order.append(best_cell)
        consecutive_recovery_sweeps = 0
        apply_delta(system, values, expr, energy, best_cell, best_delta)
        modified_cells = {best_cell}
        iterations += 1

        # Selected coordinates may cooperate without paying another edit cost.
        for _ in range(coordinate_sweeps):
            if weight_refresh_interval == 1:
                weights = group_weights(energy, budget)
            if coordinate_policy == "affected":
                global_sweep = (
                    global_coordinate_interval > 0
                    and iterations % global_coordinate_interval == 0
                )
                if global_sweep:
                    sweep_cells = (list(selected) if coordinate_order == "set"
                                   else selected_order.copy())
                else:
                    affected = {best_cell}
                    for j, _ in system.incident[best_cell]:
                        affected.update(
                            int(cell) for cell in system.cells[j]
                            if int(cell) in selected
                        )
                    sweep_cells = (list(affected) if coordinate_order == "set" else
                                   [cell for cell in selected_order if cell in affected])
            elif coordinate_order == "set":
                sweep_cells = list(selected)
            else:
                sweep_cells = selected_order.copy()
            if coordinate_order == "gain":
                gains = {}
                for cell in sweep_cells:
                    if time_limit_reached():
                        return time_limit_result()
                    _, gains[cell] = score_delta(
                        system, values, expr, cell, weights, movement_weight,
                        adaptive_delta=adaptive_delta,
                    )
                    score_evaluations += 1
                    coordinate_evaluations += 1
                sweep_cells.sort(key=lambda cell: (-gains[cell], cell))
            for cell in sweep_cells:
                if time_limit_reached():
                    return time_limit_result()
                delta, gain = score_delta(
                    system,
                    values,
                    expr,
                    cell,
                    weights,
                    movement_weight,
                    adaptive_delta=adaptive_delta,
                )
                score_evaluations += 1
                coordinate_evaluations += 1
                if gain > 1e-10:
                    apply_delta(system, values, expr, energy, cell, delta)
                    modified_cells.add(cell)
        if cache_candidate_scores:
            # With weights held fixed, only cells sharing a constraint with an
            # actually modified coordinate have stale exact delta/gain values.
            affected_cells: set[int] = set()
            for changed_cell in modified_cells:
                for j, _ in system.incident[changed_cell]:
                    affected_cells.update(int(cell) for cell in system.cells[j])
            for affected_cell in affected_cells:
                score_cache.pop(affected_cell, None)
        if iterations >= values.size:
            break

    if not feasible(energy, budget):
        capture_state()
        return None, "greedy_infeasible", {
            **stationary_diagnostics,
            "solver_calls": 0,
            "greedy_iterations": iterations,
            "score_evaluations": score_evaluations,
            "candidate_evaluations": candidate_evaluations,
            "coordinate_evaluations": coordinate_evaluations,
            "support_tests": 0,
            "candidate_cache_hits": candidate_cache_hits,
            "candidate_bound_skips": candidate_bound_skips,
            "global_score_refreshes": global_score_refreshes,
            "forced_weight_refreshes": forced_weight_refreshes,
            "active_fallback_scans": active_fallback_scans,
            "full_fallback_scans": full_fallback_scans,
            "recovery_sweeps": recovery_sweeps,
            "max_shortlist_size": max_shortlist_size,
        }
    if shrink:
        deadline = started_at + time_limit_s if time_limit_s is not None else None
        if not shrink_selected(system, values, expr, energy, budget, selected,
                               deadline=deadline, binary_grid=binary_shrink,
                               analytic=analytic_shrink, local_checks=shrink_local_checks,
                               restore_first=shrink_restore_first):
            return time_limit_result()
    if time_limit_reached():
        return time_limit_result()
    support_tests = 0
    if prune_support:
        values, selected, support_tests = prune_support_solver_free(
            system, selected, values, budget_override=budget
        )
    _, final_energy, _ = energy_state(system, expressions(system, values))
    if not feasible(final_energy, budget, tolerance=1e-7):
        capture_state()
        return None, "postprocess_infeasible", {
            **stationary_diagnostics,
            "solver_calls": 0,
            "greedy_iterations": iterations,
            "score_evaluations": score_evaluations,
            "candidate_evaluations": candidate_evaluations,
            "coordinate_evaluations": coordinate_evaluations,
            "support_tests": support_tests,
            "candidate_cache_hits": candidate_cache_hits,
            "candidate_bound_skips": candidate_bound_skips,
            "global_score_refreshes": global_score_refreshes,
            "forced_weight_refreshes": forced_weight_refreshes,
            "active_fallback_scans": active_fallback_scans,
            "full_fallback_scans": full_fallback_scans,
            "recovery_sweeps": recovery_sweeps,
            "max_shortlist_size": max_shortlist_size,
        }
    return values, "greedy_feasible", {
        **stationary_diagnostics,
        "solver_calls": 0,
        "greedy_iterations": iterations,
        "score_evaluations": score_evaluations,
        "candidate_evaluations": candidate_evaluations,
        "coordinate_evaluations": coordinate_evaluations,
        "support_tests": support_tests,
        "candidate_cache_hits": candidate_cache_hits,
        "candidate_bound_skips": candidate_bound_skips,
        "global_score_refreshes": global_score_refreshes,
        "forced_weight_refreshes": forced_weight_refreshes,
        "active_fallback_scans": active_fallback_scans,
        "full_fallback_scans": full_fallback_scans,
        "recovery_sweeps": recovery_sweeps,
        "max_shortlist_size": max_shortlist_size,
        "iteration_trace": iteration_trace if trace_iterations else None,
    }


