"""EXPERIMENTAL O(k log k) solver; NOT a certified drop-in replacement.

Real K=0 traces expose floating-point/reference discrepancies despite the
same convex objective in real arithmetic. Production delta kernel is unchanged.

Sort hinge events, then scan curvature and derivative in coordinates centered
at the current breakpoint. A direct stationarity check catches accumulated
cancellation. Its fallback searches the *sorted exact breakpoints*, not a
numerical grid: O(log k) derivative evaluations of O(k) each. Thus the guarded
algorithm remains O(k log k) time and O(k) space. Nonnegative weights, positive
widths/scale and finite inputs are required, as in the production objective.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _add(total, correction, value):
    updated = total + value
    if abs(total) >= abs(value):
        correction += (total-updated)+value
    else:
        correction += (value-updated)+total
    return updated, correction


@njit(cache=True)
def _gradient(x, expr, lower, upper, coeff, widths, weights):
    total, correction, absolute, curvature = 0., 0., 0., 0.
    for j in range(expr.size):
        if coeff[j] == 0.:
            continue
        first=(lower[j]-expr[j])/coeff[j]
        second=(upper[j]-expr[j])/coeff[j]
        lo,hi=min(first,second),max(first,second)
        a=weights[j]*(coeff[j]/widths[j])**2
        # Evaluate derivatives in displacement coordinates. Reconstructing
        # expr+x*coeff at a breakpoint can round across a narrow interval.
        distance=x-lo if x<lo else (x-hi if x>hi else 0.)
        term=2.*a*distance
        total, correction = _add(total,correction,term)
        absolute += abs(term)
        if x<lo or x>hi:
            curvature += a
    return total+correction, absolute, curvature


@njit(cache=True)
def _objective(x, expr, lower, upper, coeff, widths, weights,
               current, original, penalty):
    value = 0.
    for j in range(expr.size):
        expression = expr[j]+x*coeff[j]
        violation = max(lower[j]-expression,expression-upper[j],0.)/widths[j]
        value += weights[j]*violation**2
    return value+penalty*abs(current+x-original)


@njit(cache=True)
def _binary_candidate(points, expr, lower, upper, coeff, widths, weights, kink, penalty):
    # Find the first nonnegative right derivative at an exact breakpoint.
    left, right = 0, points.size-1
    while left < right:
        mid = (left+right)//2
        x = points[mid]
        g, _, _ = _gradient(x,expr,lower,upper,coeff,widths,weights)
        g += penalty if x >= kink else -penalty
        if g >= 0.:
            right = mid
        else:
            left = mid+1
    index = left
    if index == 0:
        return points[0],points[0],points[0]
    lo, hi = points[index-1],points[index]
    mid = lo+(hi-lo)*.5
    g, _, a = _gradient(mid,expr,lower,upper,coeff,widths,weights)
    g += penalty if mid >= kink else -penalty
    if a > 0.:
        return min(max(mid-g/(2.*a),lo),hi),lo,hi
    return (lo if g >= 0. else hi),lo,hi


@njit(cache=True, nogil=True, fastmath=False)
def sweep_local_delta_detail(expr, lower, upper, coefficients, widths, weights,
                             current, original, scale, movement_weight,
                             delta_lower, delta_upper):
    kink, penalty = original-current, movement_weight/scale
    count = expr.size
    events = np.empty(2*count+2)
    jumps = np.empty(2*count+2)
    kinds = np.zeros(2*count+2,dtype=np.int64)
    used = 0
    a, ac = 0.,0.
    g, _, _ = _gradient(delta_lower,expr,lower,upper,coefficients,widths,weights)
    g += penalty if delta_lower >= kink else -penalty
    for j in range(count):
        if coefficients[j] == 0.:
            continue
        first = (lower[j]-expr[j])/coefficients[j]
        second = (upper[j]-expr[j])/coefficients[j]
        lo, hi = min(first,second),max(first,second)
        curvature = weights[j]*(coefficients[j]/widths[j])**2
        if delta_lower < lo or delta_lower >= hi:
            a, ac = _add(a,ac,curvature)
        if delta_lower < lo < delta_upper:
            events[used],jumps[used] = lo,-curvature
            used += 1
        if delta_lower < hi < delta_upper:
            events[used],jumps[used] = hi,curvature
            used += 1
    if delta_lower < kink < delta_upper:
        events[used],jumps[used],kinds[used] = kink,2.*penalty,1
        used += 1
    events[used],jumps[used] = delta_upper,0.
    used += 1
    order = np.argsort(events[:used])
    x, candidate, gc = delta_lower,delta_upper,0.
    left_edge,right_edge=delta_lower,delta_lower
    index = 0
    if g >= 0.:
        candidate = delta_lower
    else:
        while index < used:
            y = events[order[index]]
            left_edge,right_edge=x,y
            curvature = max(a+ac,0.)
            derivative = g+gc
            if derivative >= 0.:
                candidate = x
                break
            distance = y-x
            if curvature > 0.:
                root = x-derivative/(2.*curvature)
                if x <= root <= y:
                    candidate = root
                    break
            g, gc = _add(g,gc,2.*curvature*distance)
            while index < used and events[order[index]] == y:
                event = order[index]
                if kinds[event] == 1:
                    g,gc = _add(g,gc,jumps[event])
                else:
                    a,ac = _add(a,ac,jumps[event])
                index += 1
            x = y
    # A large accumulated error near zero curvature must not silently choose
    # the wrong support/direction. Verify in the original unexpanded formula.
    smooth, absolute, _ = _gradient(candidate,expr,lower,upper,coefficients,widths,weights)
    left_g = smooth + (penalty if candidate > kink else -penalty)
    right_g = smooth + (penalty if candidate >= kink else -penalty)
    margin = (64.+16.*count)*np.finfo(np.float64).eps*(absolute+penalty+1.)
    valid = ((candidate == delta_lower or left_g <= margin)
             and (candidate == delta_upper or right_g >= -margin))
    used_binary = not valid
    if used_binary:
        points = np.unique(np.concatenate((np.array([delta_lower,delta_upper]),
                     np.clip(events[:used],delta_lower,delta_upper))))
        candidate,left_edge,right_edge = _binary_candidate(points,expr,lower,upper,coefficients,widths,weights,kink,penalty)
    # Re-evaluate the objective directly only O(1) times. Do not maintain a
    # large expanded constant d whose subtraction can destroy small energies.
    baseline = _objective(0.,expr,lower,upper,coefficients,widths,weights,current,original,penalty)
    # Recompute just the located interval's vertex with the reference kernel's
    # arithmetic. Still O(k), not a repeated pass over all intervals. Include
    # its exact endpoints to preserve leftmost flat-interval tie handling.
    vertex=candidate
    if right_edge-left_edge>1e-14:
        midpoint=.5*(left_edge+right_edge)
        test=expr+midpoint*coefficients
        intercept=np.where(test<lower,(lower-expr)/widths,
                          np.where(test>upper,(expr-upper)/widths,0.))
        slope=np.where(test<lower,-coefficients/widths,
                      np.where(test>upper,coefficients/widths,0.))
        quadratic=(weights*slope**2).sum()
        linear=(2.*weights*intercept*slope).sum()
        if quadratic>1e-18:
            root=-(linear+penalty*np.sign(current+midpoint-original))/(2.*quadratic)
            if left_edge<=root<=right_edge:
                vertex=root
    candidates=np.array([candidate,vertex,left_edge,right_edge,0.])
    best=np.inf
    for trial in candidates:
        value=_objective(trial,expr,lower,upper,coefficients,widths,weights,current,original,penalty)
        if value<best or (value==best and trial<candidate):
            candidate,best=trial,value
    return candidate,baseline-best,used_binary


@njit(cache=True,nogil=True,fastmath=False)
def sweep_local_delta(expr, lower, upper, coefficients, widths, weights,
                      current, original, scale, movement_weight, delta_lower, delta_upper):
    delta,gain,_ = sweep_local_delta_detail(expr,lower,upper,coefficients,widths,weights,
        current,original,scale,movement_weight,delta_lower,delta_upper)
    return delta,gain
