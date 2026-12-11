"""Windowed Kalman trend diagnostics; never override conventional screening."""
import csv
from math import isfinite

TARGETS = {'temperature_com_K': (300., 5.),
           'temperature_internal_K': (300., 5.), 'pressure_atm': (1., .5)}


def classify(times, levels, rates, target, tolerance, *, window_ps=5.):
    """Use time-weighted means over a complete trailing window.

    The tolerance defines both the near-target band and the minimum
    appreciable net drift over the window. This is a heuristic, not a test
    of statistical significance. No future samples are used.
    """
    if not all(isfinite(x) for x in (target, tolerance, window_ps)) or min(tolerance, window_ps) <= 0:
        raise ValueError('Invalid trend settings')
    if not len(times) == len(levels) == len(rates) or any(not isfinite(x) for seq in (times, levels, rates) for x in seq):
        raise ValueError('Invalid trend samples')
    if any(b <= a for a,b in zip(times, times[1:])):
        raise ValueError('Times must increase')
    if len(times) < 2 or times[-1]-times[0] < window_ps-1e-9:
        return {'classification': 'insufficient_history'}
    start = times[-1]-window_ps
    level_integral = rate_integral = 0.
    for a,b,y,z,r,s in zip(times,times[1:],levels,levels[1:],rates,rates[1:]):
        if b <= start: continue
        left = max(a,start)
        f = (left-a)/(b-a)
        level_integral += (b-left)*(y+f*(z-y)+z)/2
        rate_integral += (b-left)*(r+f*(s-r)+s)/2
    level = level_integral/window_ps
    rate = rate_integral/window_ps
    error = level-target
    drift = rate*window_ps
    if abs(error) <= tolerance:
        label = 'near_target'
    elif abs(drift) <= tolerance:
        label = 'stagnating'
    elif error*rate < 0:
        label = 'approaching'
    else:
        label = 'departing'
    return dict(classification=label, mean_level=level, mean_rate_per_ps=rate,
                estimated_drift=drift, mean_error=error, window_ps=window_ps)


def assess_rows(rows, *, targets=TARGETS, window_ps=5.):
    return {name: classify([float(r['time_ps']) for r in rows],
                           [float(r['estimated_'+name]) for r in rows],
                           [float(r['rate_per_ps_'+name]) for r in rows],
                           target,tol,window_ps=window_ps)
            for name,(target,tol) in targets.items()}


def assess_csv(path, stage, boundary_ps, *, targets=TARGETS, window_ps=5.):
    """Legacy single-segment diagnostic (retained for comparisons)."""
    with open(path,newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['stage']==stage
                and float(r['available_ps']) <= boundary_ps+1e-9 and int(r['partial'])==0]
    return assess_rows(rows, targets=targets, window_ps=window_ps)


class TrendHistory:
    """Bounded history of complete, already available Kalman estimates.

    Retain one centroid at or before the trailing window's left edge for
    interpolation. The window ends at the latest complete block centroid,
    exactly as in classify(), not at the later availability timestamp.
    """
    def __init__(self, *, targets=TARGETS, window_ps=5.):
        if not isfinite(window_ps) or window_ps <= 0:
            raise ValueError('Invalid trend window')
        self.targets = dict(targets)
        self.window_ps = window_ps
        self.rows = []
        self.boundary = None

    def append_csv(self, path, boundary_ps, *, stage=None):
        if not isfinite(boundary_ps) or (self.boundary is not None and boundary_ps <= self.boundary):
            raise ValueError('Non-increasing decision boundary')
        with open(path,newline='') as f:
            rows = [r for r in csv.DictReader(f) if stage is None or r['stage']==stage]
        if not rows:
            raise ValueError(f'{path}: no matching Kalman rows')
        previous = self.rows[-1] if self.rows else None
        new = []
        for r in rows:
            t,a = float(r['time_ps']),float(r['available_ps'])
            partial = int(r['partial'])
            if not all(isfinite(v) for v in (t,a)) or a<t-1e-9 or a>boundary_ps+1e-9 or partial not in (0,1):
                raise ValueError(f'{path}: invalid or unavailable Kalman block')
            if previous is not None and (t<=float(previous['time_ps']) or a<=float(previous['available_ps'])):
                raise ValueError(f'{path}: overlapping or unordered Kalman blocks')
            previous = r
            if not partial:
                new.append(r)
        combined = self.rows + new
        if combined:
            start = float(combined[-1]['time_ps'])-self.window_ps
            i = 0
            while i+1<len(combined) and float(combined[i+1]['time_ps'])<=start:
                i+=1
            combined=combined[i:]
        result=assess_rows(combined, targets=self.targets, window_ps=self.window_ps)
        self.rows=combined
        self.boundary=boundary_ps
        return result
