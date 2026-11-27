import numpy as np
from scipy.optimize import linprog

from .solver import Constraint, MTSCleanHard


class MTSCleanSkip(MTSCleanHard):
    def __init__(self, constraints=(), tolerance=1e-7, skip_statuses=(2,)):
        super().__init__(constraints, tolerance=tolerance)
        self.skip_statuses = tuple(int(s) for s in skip_statuses)
        self.skipped_rows = []
        self.skip_messages = []

    def clean(self, data, *, history=None):
        return self.clean_with_report(data, history=history)[0]

    def clean_with_report(self, data, *, history=None):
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
        skipped = []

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
            if result.status in self.skip_statuses:
                skipped.append(t - history_size)
                self.skipped_rows.append(t - history_size)
                self.skip_messages.append(str(getattr(result, 'message', result.status)))
                continue
            if not result.success:
                raise RuntimeError(f"LP failed at row {t-history_size}: {result.message}")

            repaired[t] = observed[t] + result.x[:m] - result.x[m:]
            value = a @ repaired[t]
            if (np.any(value < lo - self.tolerance)
                    or np.any(value > hi + self.tolerance)):
                raise RuntimeError(f"LP solution violates constraints at row {t-history_size}")

        return repaired[history_size:], skipped
