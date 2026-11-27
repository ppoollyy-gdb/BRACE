"""Optional single-thread compiled version of the existing 1-D objective.

No relaxed fast-math, new search bounds, or optimizer is introduced. Floating
reduction order can differ from NumPy; end-to-end quality must be verified.
"""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True, fastmath=False)
def compiled_local_delta(expr, lower, upper, coefficients, widths, weights,
                         current, original, scale, movement_weight, delta_lower, delta_upper):
    breakpoints = np.concatenate((np.array([delta_lower, delta_upper, original-current]),
                                  (lower-expr)/coefficients, (upper-expr)/coefficients))
    points = np.unique(np.clip(breakpoints, delta_lower, delta_upper))
    roots = np.empty(points.size-1)
    root_count = 0
    for i in range(points.size-1):
        left, right = points[i], points[i+1]
        if right-left <= 1e-14:
            continue
        midpoint = 0.5*(left+right)
        test = expr + midpoint*coefficients
        intercept = np.where(test < lower, (lower-expr)/widths,
                             np.where(test > upper, (expr-upper)/widths, 0.0))
        slope = np.where(test < lower, -coefficients/widths,
                         np.where(test > upper, coefficients/widths, 0.0))
        quadratic = (weights*slope**2).sum()
        linear = (2.0*weights*intercept*slope).sum()
        if quadratic > 1e-18:
            root = -(linear + movement_weight*np.sign(current+midpoint-original)/scale)/(2.0*quadratic)
            if left <= root <= right:
                roots[root_count] = root
                root_count += 1
    candidates = np.unique(np.concatenate((points, roots[:root_count], np.array([0.0]))))
    objectives = np.empty(candidates.size)
    for i in range(candidates.size):
        test = expr + candidates[i]*coefficients
        violation = np.maximum(np.maximum(lower-test, test-upper), 0.0)/widths
        objectives[i] = (movement_weight*abs(current+candidates[i]-original)/scale
                         + (violation**2*weights).sum())
    zero = np.searchsorted(candidates, 0.0)
    best = np.argmin(objectives)
    return candidates[best], objectives[zero]-objectives[best]


def prepare_kernel():
    """Warm the float64 signature; worker records preparation as setup time."""
    compiled_local_delta(np.array([2.0]), np.array([0.0]), np.array([1.0]),
                         np.array([1.0]), np.array([1.0]), np.array([1.0]),
                         2.0, 2.0, 1.0, 1e-3, -1.25, 1.25)
