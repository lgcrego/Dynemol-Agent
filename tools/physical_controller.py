"""Advisory thermal imbalance detection and legacy explicit branch planning (300 K)."""
from math import isfinite, isclose

TARGET_K = 300.
TOLERANCE_K = 5.
# Require a meaningful reduction of error over the persistence interval.
MIN_PROGRESS_K = 2.5


def _side(record):
    a = record.get('assessment', {})
    mean = a.get('statistics', {}).get('temperature_internal_K', {}).get('mean')
    level = record.get('trends', {}).get('temperature_internal_K', {}).get('mean_level')
    if not all(isinstance(x, (int, float)) and isfinite(x) for x in (mean, level)):
        return 0
    if mean > TARGET_K + TOLERANCE_K and level > TARGET_K + TOLERANCE_K:
        return 1
    if mean < TARGET_K - TOLERANCE_K and level < TARGET_K - TOLERANCE_K:
        return -1
    return 0


def qualifies(record, *, diagnostic=False):
    a = record.get('assessment', {})
    c = a.get('checks', {})
    t = record.get('trends', {}).get('temperature_internal_K', {})
    label = t.get('classification')
    if diagnostic and 'relaxation_analysis' in record:
        label = record['relaxation_analysis'].get('classification')
        if label != 'stagnating':
            return False
    return (record.get('status') == 'completed'
            and record.get('simulation_validated') is True
            and record.get('dt_fs') == .2
            and record.get('decision', {}).get('action') in (('continue', 'stop_budget') if diagnostic else ('continue',))
            and a.get('status') == 'continue_relaxation'
            and all(c.get(k) is True for k in ('numerical', 'thermal_description',
                'adequate_duration', 'temperature', 'density', 'pressure', 'potential_energy'))
            and {k for k,v in c.items() if v is False} == {'internal_temperature'}
            and a.get('window', {}).get('available_ps', 0) >= 20
            and _side(record) != 0
            and label in ('stagnating', 'departing'))


def _errors(r):
    return (abs(r['assessment']['statistics']['temperature_internal_K']['mean']-TARGET_K),
            abs(r['trends']['temperature_internal_K']['mean_level']-TARGET_K))


def _detect(history, *, diagnostic=False):
    """Use the shortest recent qualifying suffix spanning >=20 ps and >=3 boundaries.

    A diagnosis is withheld if either error decreased by more than MIN_PROGRESS_K
    over that interval. The threshold is a provisional policy parameter, not a
    statistical significance test. History excludes the initial 20 ps pilot.
    """
    if not history or not qualifies(history[-1], diagnostic=diagnostic):
        return None
    end = history[-1]['cumulative_time_ps']
    side = _side(history[-1])
    streak = []
    for r in reversed(history):
        if not qualifies(r, diagnostic=diagnostic) or _side(r) != side:
            break
        if streak and not isclose(r['cumulative_time_ps'], streak[-1]['start_time_ps'], abs_tol=1e-8, rel_tol=0):
            break
        streak.append(r)
        if len(streak) >= 3 and end-r['cumulative_time_ps'] >= 20-1e-8:
            break
    span = end-streak[-1]['cumulative_time_ps']
    if len(streak) < 3 or span < 20-1e-8:
        return None
    progress_mean, progress_kalman = (a-b for a,b in zip(_errors(streak[-1]), _errors(streak[0])))
    if max(progress_mean, progress_kalman) > MIN_PROGRESS_K:
        return None
    kind = 'overheating' if side > 0 else 'underheating'
    return dict(reason=f'Persistent internal {kind} without sufficient relaxation progress',
                imbalance=kind, boundary_time_ps=end, qualifying_boundaries=len(streak), persistence_ps=span,
                mean_error_reduction_K=progress_mean, kalman_error_reduction_K=progress_kalman,
                progress_threshold_K=MIN_PROGRESS_K)


def diagnose(history):
    """Advisory only; independent of remaining budget. Never changes a decision."""
    # For new records, qualifies() requires resolved long-term stagnation.
    # Legacy histories retain the old audit behaviour.
    return _detect(history, diagnostic=True)


def propose(history, *, maximum_steps=600000):
    """Legacy explicit branch planner; not used by autonomous execution."""
    report = _detect(history)
    if report is None:
        return None
    used = 100000 + sum(r['steps'] for r in history)
    remaining = maximum_steps-used
    fine_budget = (remaining//25000)*2.5
    if fine_budget < 20:
        return None
    report['switch_time_ps'] = report.pop('boundary_time_ps')
    return dict(report, standard_steps=used, remaining_steps=remaining,
                fine_budget_ps=fine_budget, dt_fs=.1, thermostat_ps=.1, barostat_ps=.1)


def replay(history, *, maximum_steps=600000):
    for i in range(len(history)):
        p = propose(history[:i+1], maximum_steps=maximum_steps)
        if p is not None:
            return p
    return None
