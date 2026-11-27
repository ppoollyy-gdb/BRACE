from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Constraint:
    terms: tuple
    lower: float
    upper: float

    def __post_init__(self):
        terms = tuple(tuple(term) for term in self.terms)
        for lag, col, coef in terms:
            if not isinstance(lag, (int, np.integer)) or lag < 0:
                raise ValueError("lag must be a nonnegative integer")
            if not isinstance(col, (int, np.integer)) or col < 0:
                raise ValueError("column must be a nonnegative integer")
            if not np.isfinite(coef):
                raise ValueError("coefficients must be finite")
        if (np.isnan(self.lower) or np.isnan(self.upper)
                or self.lower > self.upper
                or self.lower == np.inf or self.upper == -np.inf):
            raise ValueError("invalid constraint interval")
        object.__setattr__(self, "terms", terms)

    @classmethod
    def row(cls, coefficients, lower, upper):
        return cls(tuple((0, j, c) for j, c in enumerate(coefficients)), lower, upper)

    @classmethod
    def speed(cls, column, lower, upper, lag=1):
        if not isinstance(lag, (int, np.integer)) or lag < 1:
            raise ValueError("speed lag must be a positive integer")
        return cls(((0, column, 1.), (lag, column, -1.)),
                   lower * lag, upper * lag)

    @classmethod
    def acceleration(cls, column, lower, upper):
        return cls(((0, column, 1.), (1, column, -2.), (2, column, 1.)),
                   lower, upper)


class InfeasibleRepairError(ValueError):
    def __init__(self, row):
        self.row = row
        super().__init__(f"No feasible repair at row {row} (zero-based); "
                         "check constraints and the fixed repaired history.")


class MTSCleanHard:
    def __init__(self, constraints=(), tolerance=1e-7):
        self.constraints = tuple(constraints)
        self.max_lag = max((lag for c in self.constraints for lag, _, _ in c.terms),
                           default=0)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        self.tolerance = tolerance

    def clean(self, data, *, history=None):
        observed = np.array(data, dtype=float, copy=True)
        if observed.ndim != 2 or observed.shape[1] == 0:
            raise ValueError("data must have shape (rows, columns), columns > 0")
        if not np.isfinite(observed).all():
            raise ValueError("data must contain only finite numbers")

        history_size = 0
        if history is not None:
            previous = np.asarray(history, dtype=float)
            if (previous.ndim != 2 or previous.shape[1] != observed.shape[1]
                    or not np.isfinite(previous).all()):
                raise ValueError("history must be finite and have the same columns as data")
            previous = previous[-self.max_lag:] if self.max_lag else previous[:0]
            history_size = len(previous)
            observed = np.concatenate((previous, observed))

        n, m = observed.shape
        repaired = observed.copy()
        current = np.zeros((len(self.constraints), m))
        past, start = [], []
        for k, constraint in enumerate(self.constraints):
            historical_terms = []
            for lag, col, coef in constraint.terms:
                if col >= m:
                    raise ValueError(f"constraint {k}: column {col} >= {m}")
                if lag == 0:
                    current[k, col] += coef
                else:
                    historical_terms.append((lag, col, coef))
            past.append(historical_terms)
            start.append(max((lag for lag, _, _ in historical_terms), default=0))

        lower = np.array([c.lower for c in self.constraints])
        upper = np.array([c.upper for c in self.constraints])
        start = np.array(start)
        objective = np.ones(2 * m)

        for t in range(history_size, n):
            active = np.flatnonzero(start <= t)
            if not len(active):
                continue
            a = current[active]
            offset = np.array([sum(coef * repaired[t-lag, col]
                                   for lag, col, coef in past[k]) for k in active])
            lo, hi = lower[active] - offset, upper[active] - offset
            value = a @ observed[t]
            if np.all(lo <= value) and np.all(value <= hi):
                continue
            matrix = np.block([[a, -a], [-a, a]])
            rhs = np.concatenate((hi - value, value - lo))
            finite = np.concatenate((np.isfinite(upper[active]),
                                     np.isfinite(lower[active])))
            if not np.isfinite(rhs[finite]).all():
                raise RuntimeError(f"Nonfinite constraint arithmetic at row {t-history_size}")
            result = linprog(objective, A_ub=matrix[finite], b_ub=rhs[finite],
                             bounds=(0, None), method="highs",
                             options={"primal_feasibility_tolerance": 1e-9,
                                      "dual_feasibility_tolerance": 1e-9})
            if result.status == 2:
                raise InfeasibleRepairError(t-history_size)
            if not result.success:
                raise RuntimeError(f"LP failed at row {t-history_size}: {result.message}")

            repaired[t] = observed[t] + result.x[:m] - result.x[m:]
            value = a @ repaired[t]
            if (np.any(value < lo - self.tolerance)
                    or np.any(value > hi + self.tolerance)):
                raise RuntimeError(f"LP solution violates constraints at row {t-history_size}")

        return repaired[history_size:]
