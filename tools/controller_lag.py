"""Adaptive segment duration; conventional screening retains authority."""
from dataclasses import dataclass, replace
from math import isfinite
from tools.controller import Policy, decide


@dataclass(frozen=True)
class LagPolicy:
    short_ps: float = 5.0
    normal_ps: float = 10.0
    long_ps: float = 20.0
    far_temperature_K: float = 20.0
    far_pressure_atm: float = 2.0

    def __post_init__(self):
        vals = (self.short_ps, self.normal_ps, self.long_ps,
                self.far_temperature_K, self.far_pressure_atm)
        if not all(isfinite(v) and v > 0 for v in vals) or not (
                self.short_ps <= self.normal_ps <= self.long_ps):
            raise ValueError('Invalid lag policy')


# Only failed conventional criteria can influence the lag.
TREND_KEYS = {'temperature': 'temperature_com_K',
              'internal_temperature': 'temperature_internal_K',
              'pressure': 'pressure_atm'}


def recommend_lag(status, failed_checks, trends, *, lag_policy=LagPolicy()):
    """Return (duration, explanation) for a continuation decision."""
    p = lag_policy
    if status == 'insufficient_duration' or 'adequate_duration' in failed_checks:
        return p.normal_ps, 'Collect a segment long enough for conventional screening'
    proposals = []
    for check in failed_checks:
        trend = trends.get(TREND_KEYS.get(check), {})
        label = ('no_target_defined' if check in ('density', 'potential_energy')
                 else trend.get('classification', 'insufficient_history'))
        if label == 'departing':
            lag = p.short_ps
        elif label in ('approaching', 'slowly_approaching'):
            error = trend.get('mean_error')
            if error is None or not isfinite(error):
                raise ValueError(f'Invalid mean error for {check}')
            far = p.far_pressure_atm if check == 'pressure' else p.far_temperature_K
            lag = p.long_ps if abs(error) > far else (p.normal_ps if label == 'slowly_approaching' else p.short_ps)
        else:
            lag = p.normal_ps  # stagnation, near target, missing history, untargeted check
        proposals.append((lag, f'{check}: {label}'))
    if not proposals:
        return p.normal_ps, 'No specific outstanding trend'
    lag = min(v for v, _ in proposals)
    return lag, '; '.join(f'{name} -> {v:g} ps' for v, name in proposals)


def decide_adaptive(assessment, *, simulation_validated, elapsed_ps, density_range,
                    trends, policy=Policy(), lag_policy=LagPolicy()):
    """Preserve existing validation/screening and full-segment budget checks."""
    args = dict(simulation_validated=simulation_validated, elapsed_ps=elapsed_ps,
                density_range=density_range)
    baseline = decide(assessment, policy=policy, **args)
    if baseline.action not in ('continue', 'stop_budget'):
        return baseline
    window = assessment.get('window', {})
    if assessment['status'] == 'insufficient_duration' and window:
        required = float(window['requested_ps'])
        available = float(window['available_ps'])
        if not (isfinite(required) and isfinite(available) and 0 <= available < required):
            raise ValueError('Invalid incomplete statistical window')
        # Round only floating-point noise from the sampling grid.
        lag = round(required - available, 9)
        if lag <= 0:
            raise ValueError('Invalid missing statistical duration')
        why = f'Collect missing statistical history ({available:g}/{required:g} ps)'
    else:
        lag, why = recommend_lag(assessment['status'], baseline.failed_checks,
                             trends, lag_policy=lag_policy)
    # Policy requires the requested full segment to fit within the total budget.
    if lag > policy.maximum_time_ps:
        return replace(baseline, action='stop_budget', next_duration_ps=0.,
                       reason='Requested segment exceeds total budget; ' + why)
    result = decide(assessment, policy=replace(policy, continuation_ps=lag), **args)
    return replace(result, reason=result.reason + '; lag: ' + why)
