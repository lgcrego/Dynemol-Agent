"""Pure boundary decisions for fully flexible NPT thermalization.

No MD execution, parameter tuning, or Kalman calculations. Conventional
screening is authoritative; Kalman endpoint estimates are optional diagnostics.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Policy:
    continuation_ps: float = 10.0
    maximum_time_ps: float = 200.0
    density_bounds: tuple = (0.3, 1.5)

    def __post_init__(self):
        lo, hi = self.density_bounds
        if not all(isfinite(v) for v in (lo, hi, self.continuation_ps, self.maximum_time_ps)) or not (
                0 < lo < hi and 0 < self.continuation_ps <= self.maximum_time_ps):
            raise ValueError('Invalid controller policy')


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    next_duration_ps: float = 0.0
    failed_checks: tuple = ()


def decide(assessment, *, simulation_validated, elapsed_ps, density_range,
           policy=Policy()):
    """Return continue, passes_screening, stop_validation, or stop_budget.

    density_range is the min/max of the *recorded raw* densities in the
    completed segment, not Kalman estimates. elapsed_ps is cumulative time.
    A continuation retains all MD parameters except segment duration.
    No unverified or legacy thermal description can authorize completion.
    """
    if not isfinite(elapsed_ps) or elapsed_ps < 0:
        raise ValueError('Invalid cumulative simulation time')
    if simulation_validated is not True:
        return Decision('stop_validation', 'MD segment not numerically validated')
    lo, hi = density_range
    a, b = policy.density_bounds
    if not (isfinite(lo) and isfinite(hi) and a <= lo <= hi <= b):
        return Decision('stop_validation', 'Recorded density outside configured bounds or invalid')
    status = assessment['status']
    checks = assessment['checks']
    failed = tuple(k for k, v in checks.items() if v is False)
    if any(type(v) is not bool for v in checks.values()):
        raise ValueError('Assessment checks must be boolean')
    if status == 'failed_validation' or any(checks.get(k) is False for k in
                                             ('numerical', 'atomic_temperature_consistency')):
        return Decision('stop_validation', 'Physical/numerical validation failed', failed_checks=failed)
    if (status in ('thermal_description_unavailable', 'passes_legacy_screening') or
            checks.get('thermal_description') is False):
        return Decision('stop_validation', 'Thermal description not verified', failed_checks=failed)
    if status == 'passes_screening':
        required = {'numerical', 'thermal_description', 'adequate_duration',
                    'temperature', 'density', 'pressure', 'potential_energy'}
        thermal = assessment.get('thermal', {})
        meta = thermal.get('metadata') or {}
        kind = meta.get('thermostat_type')
        if kind == 'molecular':
            if meta['atomic_dof'] > meta['temperature_dof']:
                required.add('internal_temperature')
        elif kind == 'atomic':
            required.add('atomic_temperature_consistency')
        else:
            return Decision('stop_validation', 'Unsupported thermostat description')
        if thermal.get('status') != 'available' or not required <= checks.keys() or failed:
            return Decision('stop_validation', 'Inconsistent screening result', failed_checks=failed)
        return Decision('passes_screening', 'All conventional screening criteria satisfied')
    if status not in ('continue_relaxation', 'insufficient_duration'):
        return Decision('stop_validation', f'Unknown assessment status: {status}')
    if elapsed_ps + policy.continuation_ps > policy.maximum_time_ps + 1e-9:
        return Decision('stop_budget', 'Remaining time budget smaller than next full segment', failed_checks=failed)
    reason = ('Insufficient statistical duration' if status == 'insufficient_duration'
              else 'Outstanding criteria: ' + ', '.join(failed or ('unspecified',)))
    return Decision('continue', reason, policy.continuation_ps, failed)
