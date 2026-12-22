"""Conservative NPT relaxation screening, including kinetic thermalization."""
from pathlib import Path
from dataclasses import dataclass, replace
import json

import numpy as np
from .analysis import analyze_files, read_series, THERMO, NUCLEAR, stage_thermal_series
from .thermal import thermal_groups


@dataclass(frozen=True)
class Criteria:
    temperature_error_K: float = 5.0
    temperature_drift_K: float = 5.0
    pressure_error_atm: float = 0.5
    density_relative_drift: float = 0.005
    potential_drift_eV_per_molecule: float = 0.02
    min_block_ps: float = 1.0
    blocks: int = 5
    tail_fraction: float = 0.5
    internal_temperature_error_K: float = 5.0
    internal_temperature_drift_K: float = 5.0
    atomic_consistency_K: float = 0.1
    # Noise-aware drift test (0 = off). A drift beyond its limit is accepted when it is
    # within drift_significance standard errors of the drift estimate (noise) and below
    # drift_cap_factor times the limit. Default 2 (about 88% confidence with five blocks).
    drift_significance: float = 2.0
    drift_cap_factor: float = 3.0
    # Internal temperature (molecular thermostat mode) is a consistency check: its mean
    # must lie within max(internal_temperature_error_K, 2 x its standard error), the
    # widened tolerance capped at this value; it has no drift test.
    internal_temperature_tolerance_cap_K: float = 10.0


def autocorrelation_se(values):
    """Standard error of the mean from the integrated autocorrelation time.

    The autocorrelation of the mean-subtracted series is summed up to its first
    negative value; the result is never below the uncorrelated standard error.
    """
    y = np.asarray(values, float) - np.mean(values)
    n = len(y)
    var = float(y.var())
    if n < 4 or var == 0.:
        return 0.
    f = np.fft.rfft(y, 2*n)
    acf = np.fft.irfft(f*np.conj(f))[:n] / (var*np.arange(n, 0, -1))
    negative = np.nonzero(acf[1:] < 0)[0]
    stop = negative[0] + 1 if len(negative) else n
    g = max(1., 1. + 2.*float(acf[1:stop].sum()))       # statistical inefficiency
    return float(np.sqrt(var*g/n))


def block_statistics(time, values, criteria):
    """Equal-size nonoverlapping tail blocks; uncertainty is provisional."""
    t, y = np.asarray(time), np.asarray(values)
    if (t.ndim != 1 or t.shape != y.shape or len(t) < 2 or
            not np.isfinite(t).all() or not np.isfinite(y).all() or
            np.any(np.diff(t) <= 0) or not np.allclose(np.diff(t), np.diff(t)[0])):
        raise ValueError('Invalid or irregular time series')
    start = int(len(t) * (1 - criteria.tail_fraction))
    t, y = t[start:], y[start:]
    n = len(t) // criteria.blocks
    if n < 2:
        raise ValueError('Too few observations per block')
    t, y = t[-n * criteria.blocks:], y[-n * criteria.blocks:]
    x = t.reshape(criteria.blocks, n).mean(axis=1)
    means = y.reshape(criteria.blocks, n).mean(axis=1)
    slope, intercept = np.polyfit(x - x.mean(), means, 1)
    sxx = float(((x - x.mean())**2).sum())
    # Standard error of the drift (slope x span) from the scatter of the block means
    # about the fitted line (residuals, n-2 degrees of freedom), blocks treated as
    # independent. Residuals exclude the trend itself, so a steady drift is not
    # mistaken for noise.
    residuals = means - (slope*(x - x.mean()) + intercept)
    s_res = float(np.sqrt((residuals**2).sum() / (len(means) - 2)))
    drift_sigma = float(s_res * (x[-1] - x[0]) / np.sqrt(sxx))
    return dict(mean=float(means.mean()),
                block_se=float(means.std(ddof=1) / np.sqrt(len(means))),
                drift=float(slope * (x[-1] - x[0])),
                drift_sigma=drift_sigma,
                acf_se=autocorrelation_se(y),
                block_ps=float(n * (t[1] - t[0])),
                block_means=means.tolist())


def criterion_details(data, c, n_molecules, target_temperature, target_pressure, thermal):
    """Per-criterion sub-tests in display units: {check: {test: dict(value, limit, ok, ...)}}.

    Tests: 'mean' (|mean - target| <= limit), 'precision' (2 SE <= limit) and 'drift'
    (|drift| <= limit, or within drift_significance x sigma and below the cap). Density
    is relative (fraction of the mean), potential energy per molecule.
    """
    def drift(value, sigma, limit):
        within = abs(value) <= limit
        by_noise = (not within and c.drift_significance > 0 and abs(value) <= c.drift_significance*sigma
                    and abs(value) <= c.drift_cap_factor*limit)
        return dict(value=value, sigma=sigma, limit=limit, cap=c.drift_cap_factor*limit,
                    k=c.drift_significance, ok=within or by_noise, by_noise=by_noise)

    def temperature(stats, error, drift_limit):
        return dict(mean=dict(value=stats['mean'], target=target_temperature, limit=error,
                              ok=abs(stats['mean']-target_temperature) <= error),
                    precision=dict(value=2*stats['block_se'], limit=error, ok=2*stats['block_se'] <= error),
                    drift=drift(stats['drift'], stats['drift_sigma'], drift_limit))

    T, P, rho, E = (data[k] for k in ('temperature_K', 'pressure_atm', 'density_g_cm3', 'potential_eV'))
    out = {
        'temperature': temperature(T, c.temperature_error_K, c.temperature_drift_K),
        'density': dict(
            precision=dict(value=2*rho['block_se']/rho['mean'], limit=c.density_relative_drift,
                           ok=2*rho['block_se']/rho['mean'] <= c.density_relative_drift),
            drift=drift(rho['drift']/rho['mean'], rho['drift_sigma']/rho['mean'], c.density_relative_drift)),
        'pressure': dict(
            mean=dict(value=P['mean'], target=target_pressure, limit=c.pressure_error_atm,
                      ok=abs(P['mean']-target_pressure) <= c.pressure_error_atm),
            precision=dict(value=2*P['block_se'], limit=c.pressure_error_atm,
                           ok=2*P['block_se'] <= c.pressure_error_atm)),
        'potential_energy': dict(
            precision=dict(value=2*E['block_se']/n_molecules, limit=c.potential_drift_eV_per_molecule,
                           ok=2*E['block_se']/n_molecules <= c.potential_drift_eV_per_molecule),
            drift=drift(E['drift']/n_molecules, E['drift_sigma']/n_molecules,
                        c.potential_drift_eV_per_molecule)),
    }
    if thermal['status'] == 'available' and thermal['metadata']['thermostat_type'] == 'molecular':
        md = thermal['metadata']
        if md['atomic_dof'] - md['temperature_dof'] > 0:
            s = data['temperature_internal_K']
            se = max(s['block_se'], s.get('acf_se', 0.))
            tolerance = max(c.internal_temperature_error_K,
                            min(2*se, c.internal_temperature_tolerance_cap_K))
            out['internal_temperature'] = dict(mean=dict(
                value=s['mean'], target=target_temperature, limit=tolerance,
                base_limit=c.internal_temperature_error_K, two_se=2*se,
                ok=abs(s['mean']-target_temperature) <= tolerance))
    return out


def _physical_checks(data, c, n_molecules, target_temperature, target_pressure, thermal):
    """Shared screening expressions for stage and rolling assessments."""
    adequate = all(v['block_ps'] >= c.min_block_ps - 1e-10 for v in data.values())
    details = criterion_details(data, c, n_molecules, target_temperature, target_pressure, thermal)
    checks = {'adequate_duration': adequate}
    checks.update({k: all(t['ok'] for t in v.values()) for k, v in details.items()})
    return checks


def assess_files(thermo_path, nuclear_path, log_path, dt_fs, expected_steps,
                 n_molecules, target_temperature=300., target_pressure=1.,
                 criteria=Criteria(), *, workdir=None, allow_legacy=False):
    """Screen a completed NPT stage; passing is not proof of equilibrium.

    Missing/unverified thermal metadata prevents a full pass. Explicit legacy
    mode permits only a distinct passes_legacy_screening result.
    """
    c = criteria
    if (n_molecules <= 0 or not isinstance(c.blocks, (int, np.integer)) or
            c.blocks < 3 or not 0 < c.tail_fraction <= 1):
        raise ValueError('Invalid molecule count or block settings')
    limits = [c.temperature_error_K, c.temperature_drift_K,
              c.pressure_error_atm, c.density_relative_drift,
              c.potential_drift_eV_per_molecule, c.min_block_ps,
              c.internal_temperature_error_K, c.internal_temperature_drift_K,
              c.atomic_consistency_K]
    if not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError('Criteria must be positive and finite')
    if not np.isfinite([target_temperature, target_pressure]).all() or target_temperature < 0:
        raise ValueError('Invalid target temperature or pressure')
    t = read_series(thermo_path, THERMO, dt_fs)
    n = read_series(nuclear_path, NUCLEAR, dt_fs)
    if (np.any(t['density_g_cm3'] <= 0) or np.any(t['temperature_K'] < 0) or
            np.any(n['kinetic_eV'] < 0)):
        raise ValueError('Nonphysical density, temperature or kinetic energy')
    if not np.array_equal(t['step'], n['step']) or not np.array_equal(t['temperature_K'], n['temperature_K']):
        raise ValueError('Ancillary step grids or temperatures disagree')
    tail_samples = len(t['step']) - int(len(t['step']) * (1 - c.tail_fraction))
    if tail_samples < 2:
        # The original analyze_files cannot validate a statistical window of this size.
        return {'status': 'insufficient_duration', 'checks': {'adequate_duration': False},
                'statistics': {}, 'thermal': {'status': 'not_assessed'},
                'warnings': ['Too few tail samples for numerical/statistical assessment']}
    validation = analyze_files(thermo_path, nuclear_path, log_path, dt_fs,
                               expected_steps, tail_fraction=c.tail_fraction)
    numerical = validation['reached_final_output'] and validation['energy_consistent']
    thermal = {'status': 'unavailable', 'metadata': None, 'reason': 'No stage directory supplied'}
    derived = {}
    if workdir is not None:
        thermal, derived = stage_thermal_series(workdir, n)
    available = thermal['status'] == 'available'
    warnings = [] if available else [thermal['reason']]
    checks = {'numerical': bool(numerical), 'thermal_description': available}
    if available and thermal['metadata']['thermostat_type'] == 'atomic':
        checks['atomic_temperature_consistency'] = (
            thermal['max_temperature_difference_K'] <= c.atomic_consistency_K)
    if tail_samples < 2 * c.blocks:
        checks['adequate_duration'] = False
        return {'status': 'failed_validation' if not numerical or not checks.get('atomic_temperature_consistency', True)
                else 'insufficient_duration', 'checks': checks, 'statistics': {},
                'thermal': thermal, 'warnings': warnings + ['Too few observations per block']}
    data = {k: block_statistics(t['time_ps'], t[k], c) for k in THERMO[:3]}
    data['potential_eV'] = block_statistics(n['time_ps'], n['potential_eV'], c)
    for key in ('temperature_atomic_K', 'temperature_internal_K', 'temperature_com_K'):
        if key in derived:
            data[key] = block_statistics(n['time_ps'], derived[key], c)
    checks.update(_physical_checks(data, c, n_molecules, target_temperature,
                                   target_pressure, thermal))
    adequate = checks['adequate_duration']
    checks = {k: bool(v) for k, v in checks.items()}
    if not numerical or not checks.get('atomic_temperature_consistency', True):
        status = 'failed_validation'
    elif not adequate:
        status = 'insufficient_duration'
    elif not available:
        # Never waive a known unsupported/partially frozen thermal description.
        if allow_legacy and thermal.get('metadata') is None:
            status = ('passes_legacy_screening' if all(v for k,v in checks.items()
                       if k != 'thermal_description') else 'continue_relaxation')
        else:
            status = 'thermal_description_unavailable'
    else:
        status = 'passes_screening' if all(checks.values()) else 'continue_relaxation'
    return {'status': status, 'checks': checks, 'statistics': data,
            'thermal': thermal, 'warnings': warnings}


def assess_run(workdir, dt_fs, expected_steps, n_molecules, **kwargs):
    root = Path(workdir)
    return assess_files(root/'ancillary.trunk/thermodynamics.dat',
                        root/'ancillary.trunk/nuclear_dyn.dat',
                        root/'log.trunk/MM_log.out', dt_fs, expected_steps,
                        n_molecules, workdir=root, **kwargs)


class RollingAssessment:
    """Trailing raw observations for a fixed, compatible molecular NPT protocol.

    Caller must validate each segment and ensure identical physical settings,
    force field, composition, and sampling interval. Observations are the five
    columns (T_com, T_int, density, pressure, potential energy per molecule)
    built by dynemol_agent.thermalization.observations.
    """
    def __init__(self, window_ps=20., *, criteria=Criteria(),
                 target_temperature=300., target_pressure=1.):
        if (not np.isfinite(window_ps) or window_ps <= 0 or
                not isinstance(criteria.blocks, (int, np.integer)) or criteria.blocks < 3 or
                not np.isfinite([criteria.min_block_ps, target_temperature, target_pressure]).all() or
                criteria.min_block_ps <= 0 or window_ps < criteria.blocks*criteria.min_block_ps):
            raise ValueError('Invalid rolling assessment window or criteria')
        self.window_ps = float(window_ps)
        self.criteria = replace(criteria, tail_fraction=1.)
        self.target_temperature = target_temperature
        self.target_pressure = target_pressure
        self.time = np.empty(0)
        self.values = np.empty((0, 5))
        self.metadata = None
        self.spacing = None

    def append(self, time, values, stage_assessment):
        """Validate and append a completed segment; screen the full trailing window."""
        checks = stage_assessment['checks']
        thermal = stage_assessment['thermal']
        if (checks.get('numerical') is not True or
                checks.get('thermal_description') is not True or
                thermal.get('status') != 'available' or
                stage_assessment['status'] not in
                ('insufficient_duration', 'continue_relaxation', 'passes_screening')):
            raise ValueError('Rolling assessment requires a validated stage')
        meta = thermal['metadata']
        molecular = (meta['thermostat_type'] == 'molecular' and
                     meta['temperature_dof'] == 3*thermal_groups(meta) and
                     meta['atomic_dof'] > meta['temperature_dof'])
        # Atomic thermostat (e.g. forced by Dynemol's dissociative water): one temperature,
        # all atomic degrees of freedom thermostatted.
        atomic = (meta['thermostat_type'] == 'atomic' and
                  meta['temperature_dof'] == meta['atomic_dof'])
        if (meta['thermostat_algorithm'].lower() != 'berendsen' or not (molecular or atomic) or
                meta['active_molecules'] <= 0 or
                meta['atomic_dof'] != 3*meta['active_atoms'] or
                thermal.get('total_atoms') != meta['active_atoms'] or
                (self.metadata is not None and meta != self.metadata)):
            raise ValueError('Incompatible or unsupported thermal metadata: '
                             + ', '.join(f'{k} {v}' for k, v in meta.items()))
        t, z = np.asarray(time, float), np.asarray(values, float)
        if (t.ndim != 1 or len(t) < 2 or z.shape != (len(t), 5) or
                not np.isfinite(t).all() or not np.isfinite(z).all() or
                np.any(z[:, :2] < 0) or np.any(z[:, 2] <= 0)):
            raise ValueError('Invalid rolling observations')
        dt = float(t[1]-t[0]) if self.spacing is None else self.spacing
        if (dt <= 0 or not np.allclose(np.diff(t), dt, rtol=0, atol=1e-9) or
                (len(self.time) and not np.isclose(t[0]-self.time[-1], dt, rtol=0, atol=1e-9))):
            raise ValueError('Noncontiguous or incompatible rolling sampling grid')
        n = round(self.window_ps/dt)
        if not np.isclose(n*dt, self.window_ps, rtol=0, atol=1e-8) or n % self.criteria.blocks:
            raise ValueError('Assessment window must contain five equal-sized blocks (or configured block count)')
        self.metadata = dict(meta)
        self.spacing = dt
        self.time = np.concatenate((self.time, t))[-n:]
        self.values = np.concatenate((self.values, z), axis=0)[-n:]
        info = dict(requested_ps=self.window_ps, available_ps=len(self.time)*dt,
                    first_sample_ps=float(self.time[0]), last_sample_ps=float(self.time[-1]),
                    samples=len(self.time))
        result = dict(checks={'numerical': True, 'thermal_description': True,
                              'adequate_duration': False}, statistics={}, thermal=thermal,
                      warnings=list(stage_assessment.get('warnings', [])), window=info)
        if len(self.time) < n or n < 2*self.criteria.blocks:
            result['status'] = 'insufficient_duration'
            return result
        z = self.values
        conserved = meta.get('conserved_dof', 0)
        cols = dict(temperature_K=z[:,0], temperature_com_K=z[:,0],
                    temperature_internal_K=z[:,1], density_g_cm3=z[:,2],
                    pressure_atm=z[:,3], potential_eV=z[:,4]*meta['active_molecules'],
                    temperature_atomic_K=(z[:,0]*(meta['temperature_dof']-conserved) +
                        z[:,1]*(meta['atomic_dof']-meta['temperature_dof'])) /
                        (meta['atomic_dof']-conserved))
        result['statistics'] = {k: block_statistics(self.time, v, self.criteria)
                                for k,v in cols.items()}
        result['checks'].update(_physical_checks(result['statistics'], self.criteria,
            meta['active_molecules'], self.target_temperature, self.target_pressure, thermal))
        result['checks'] = {k: bool(v) for k,v in result['checks'].items()}
        result['details'] = json.loads(json.dumps(criterion_details(
            result['statistics'], self.criteria, meta['active_molecules'], self.target_temperature,
            self.target_pressure, thermal), default=lambda x: x.item()))
        result['status'] = ('insufficient_duration' if not result['checks']['adequate_duration']
                            else 'passes_screening' if all(result['checks'].values())
                            else 'continue_relaxation')
        return result
