"""Thermalization: pilot, fixed extensions and a production-coupling check.

All segments are binary continuations of the previous run (Berendsen NPT,
molecular thermostat); only timing and coupling change between phases.

  pilot       20 ps, dt 0.2 fs, tau_T 0.1 ps, tau_P 0.05 ps
  extension   10 ps each, same settings, until the trailing 20 ps window passes
              screening or the budget (120 ps including the pilot) is used
  check       10 ps at production settings (dt 0.1 fs, tau_T 0.1 ps, tau_P 0.1 ps),
              screened on its own 10 ps window and compared with the last
              thermalization window; reported, never acted on automatically

Screening uses tools.equilibration (five equal blocks: mean error, drift and
2 x block standard error for COM and internal temperature, pressure, density
and potential-energy drift). Targets come from the card. Passing is an
operational screen, not a proof of equilibrium.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from time import perf_counter
import json
import math

import numpy as np

from .analysis import read_series, stage_thermal_series, summarize_stage, THERMO, NUCLEAR
from .continuation import _read_card, _real, prepare_continuation
from .dynemol import COORDS_OUTPUT, requires_coordinate_restart, run
from . import report
from .report import out
from .equilibration import Criteria, RollingAssessment, assess_run
from .run_validation import check_run
from .workflow_history import save_history, update_stage, timestamp

LABELS = dict(temperature='COM temperature', internal_temperature='internal temperature',
              pressure='pressure', density='density', potential_energy='potential energy')
UNITS = dict(temperature_com_K='K', temperature_internal_K='K', pressure_atm='atm',
             density_g_cm3='g/cm^3', potential_eV='eV')


@dataclass(frozen=True)
class Regime:
    duration_ps: float
    dt_fs: float
    thermostat_ps: float
    barostat_ps: float
    log_step: int = 100
    frame_step: int = 1000

    def steps(self, duration_ps=None):
        duration = self.duration_ps if duration_ps is None else duration_ps
        exact = 1000*duration/self.dt_fs
        n = round(exact)
        if n <= 0 or not math.isclose(n, exact, rel_tol=0, abs_tol=1e-7) or n % self.log_step or n % self.frame_step:
            raise ValueError(f'{duration} ps at {self.dt_fs} fs is not a whole number of output strides')
        return n

    def updates(self):
        return dict(thermal_relaxation_time=self.thermostat_ps,
                    pressure_relaxation_time=self.barostat_ps,
                    mm_log_step=self.log_step, mm_frame_step=self.frame_step)


@dataclass(frozen=True)
class Settings:
    pilot: Regime = Regime(20., .2, .1, .05)
    extension: Regime = Regime(10., .2, .1, .05)
    check: Regime = Regime(10., .2, .1, .1)     # production coupling
    maximum_ps: float = 120.                     # pilot + extensions
    window_ps: float = 20.
    run_check: bool = True
    criteria: Criteria = Criteria()


def _dump(path, value):
    temp = Path(str(path)+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def observations(path, dt_fs, offset_ps, n_molecules):
    """Five columns used by RollingAssessment: T_com, T_int, density, pressure, E_pot/molecule."""
    path = Path(path)
    t = read_series(path/'ancillary.trunk/thermodynamics.dat', THERMO, dt_fs)
    n = read_series(path/'ancillary.trunk/nuclear_dyn.dat', NUCLEAR, dt_fs)
    if not np.array_equal(t['step'], n['step']):
        raise ValueError(f'{path}: ancillary step grids disagree')
    thermal, derived = stage_thermal_series(path, n)
    if thermal['status'] != 'available':
        raise ValueError(f'{path}: {thermal.get("reason")}')
    # Atomic thermostat: no separate internal temperature; column 1 carries the atomic
    # temperature and is not screened (criterion_details adds it only in molecular mode).
    internal = derived.get('temperature_internal_K', derived['temperature_atomic_K'])
    z = np.column_stack((t['temperature_K'], internal, t['density_g_cm3'],
                         t['pressure_atm'], n['potential_eV']/n_molecules))
    return offset_ps + t['time_ps'], z


def _targets(card):
    if card.get('thermostat') != 'Berendsen' or card.get('driver') != 'MM_Dynamics':
        raise ValueError('Thermalization supports classical Berendsen MM_Dynamics only')
    return _real(card['temperature']), _real(card['pressure'])


def _failures(assessment):
    return [k for k, v in assessment['checks'].items() if not v]


def _summary(assessment):
    out = {}
    for key, unit in UNITS.items():
        s = assessment['statistics'].get(key)
        if s:
            out[key] = dict(mean=s['mean'], drift=s['drift'], two_se=2*s['block_se'], unit=unit)
    return out


def forecast(assessment, target_temperature, window_ps):
    """Time for each failing temperature to reach the target at its current linear rate."""
    notes = {}
    for check, key in (('temperature', 'temperature_com_K'), ('internal_temperature', 'temperature_internal_K')):
        s = assessment['statistics'].get(key)
        if s is None or assessment['checks'].get(check, True):
            continue
        error, rate = s['mean']-target_temperature, s['drift']*5/(4*window_ps)   # drift spans 4/5 of the window
        notes[check] = (round(abs(error)/abs(rate), 1) if rate and error*rate < 0 else None)
    return notes


class _Runner:
    """Runs validated continuation segments into one thermalization directory."""

    def __init__(self, output, history, previous, names, n_molecules, T, P, launcher):
        self.output, self.history, self.previous = output, history, previous
        self.names, self.n_molecules, self.T, self.P, self.launcher = names, n_molecules, T, P, launcher

    def prepare(self, previous, path, regime, extra_updates=None):
        updates = dict(regime.updates(), **(extra_updates or {}))
        prep = prepare_continuation(previous, path, [previous/n for n in self.names],
                                    duration_ps=regime.duration_ps, steps=regime.steps(),
                                    updates=updates, system_kind='periodic')
        if not prep.ok:
            raise RuntimeError('; '.join(prep.errors))
        return prep

    def segment(self, name, regime, offset, rolling, extra_updates=None):
        output, history = self.output, self.history
        path = output/name
        record = dict(stage=name, relative_directory=name, directory=str(path), status='preparing',
                      start_time_ps=offset, duration_ps=regime.duration_ps, steps=regime.steps(),
                      dt_fs=regime.dt_fs, thermostat_ps=regime.thermostat_ps, barostat_ps=regime.barostat_ps,
                      card_updates=dict(extra_updates or {}),
                      previous_directory=str(self.previous), started_at=timestamp())
        history.append(record)
        save_history(output, history)
        reuse = path.exists()
        if reuse:
            # Resuming: a segment whose MD finished and validates is assessed again, never rerun.
            checked = check_run(path)
            if not checked.ok:
                from .errors import AgentError
                history.pop(); save_history(output, history)
                raise AgentError(f'{name} exists but its MD did not finish or does not validate.',
                                 stage='thermalize', where=path,
                                 details=list(checked.errors)[:5],
                                 fix=f'remove it (rm -rf {path}) and rerun; finished segments are kept.')
            record['reused'] = True
            print(f'  {name}: reusing the finished MD in {report.short(path)}', flush=True)
        try:
            if not reuse:
                prep = self.prepare(self.previous, path, regime, extra_updates)
                record['preparation_warnings'] = list(prep.warnings)
                record['effective_card'] = (path/'card.inpt').read_text()
                update_stage(output, history, record, status='running')
                start = perf_counter()
                run(path, launcher=self.launcher)
                record['md_launcher_elapsed_s'] = perf_counter()-start
            update_stage(output, history, record, status='validating')
            checked = check_run(path)
            record['execution_warnings'], record['execution_errors'] = list(checked.warnings), list(checked.errors)
            if not checked.ok:
                raise RuntimeError('; '.join(checked.errors))
            stage = assess_run(path, regime.dt_fs, regime.steps(), self.n_molecules,
                               target_temperature=self.T, target_pressure=self.P)
            if stage['checks'].get('numerical') is not True or stage['checks'].get('thermal_description') is not True:
                raise RuntimeError(f'{name}: numerical or thermal validation failed ({stage["status"]})')
            times, values = observations(path, regime.dt_fs, offset, self.n_molecules)
            assessment = rolling.append(times, values, stage)
            update_stage(output, history, record, status='completed', simulation_validated=True,
                         cumulative_time_ps=offset+regime.duration_ps,
                         analysis=summarize_stage(path, regime.dt_fs, system_kind='periodic'),
                         assessment=assessment, completed_at=timestamp())
            self.previous = path
            return assessment
        except (Exception, KeyboardInterrupt) as exc:
            update_stage(output, history, record,
                         status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         failed_phase=record['status'], error=str(exc), ended_at=timestamp())
            _dump(output/'failure.json', dict(stage=name, error=str(exc), ended_at=timestamp()))
            raise


def _internal_temperature_rule(check, thermalized, check_ps, criteria, target):
    """Production-check rule for the internal temperature (molecular thermostat).

    Internal motion is not thermostatted and its temperature swings slowly (tens of ps), so
    a 10 ps mean alone is not representative. The check therefore tests
      mean   the time-weighted mean of the thermalization window and the check
             (e.g. 20 + 10 ps) within max(error, 2 SE of that mean), capped, and the
             check's own mean within the cap (a guard against a real jump);
      drift  the drift within the check, against the internal-temperature drift limit,
             passing if within drift_significance x its noise (as for the other drifts).
    Updates check['details'], check['checks'] and check['status'] in place.
    """
    d = check.get('details', {})
    key = 'temperature_internal_K'
    if 'internal_temperature' not in d or key not in thermalized.get('statistics', {}):
        return
    c = criteria
    sc, sw = check['statistics'][key], thermalized['statistics'][key]
    wc = check_ps
    ww = thermalized.get('window', {}).get('available_ps') or thermalized.get('window', {}).get('requested_ps', 20.)
    se = lambda s: max(s['block_se'], s.get('acf_se', 0.))
    mean = (ww*sw['mean'] + wc*sc['mean'])/(ww + wc)
    two_se = 2*math.hypot(ww*se(sw), wc*se(sc))/(ww + wc)
    tolerance = max(c.internal_temperature_error_K, min(two_se, c.internal_temperature_tolerance_cap_K))
    value, sigma, limit = sc['drift'], sc['drift_sigma'], c.internal_temperature_drift_K
    within = abs(value) <= limit
    by_noise = (not within and c.drift_significance > 0 and abs(value) <= c.drift_significance*sigma
                and abs(value) <= c.drift_cap_factor*limit)
    d['internal_temperature'] = dict(
        mean=dict(value=mean, target=target, limit=tolerance, base_limit=c.internal_temperature_error_K,
                  two_se=two_se, span_ps=ww+wc, window_mean=sw['mean'], check_mean=sc['mean'],
                  check_limit=c.internal_temperature_tolerance_cap_K,
                  ok=(abs(mean-target) <= tolerance and
                      abs(sc['mean']-target) <= c.internal_temperature_tolerance_cap_K)),
        drift=dict(value=value, sigma=sigma, limit=limit, cap=c.drift_cap_factor*limit,
                   k=c.drift_significance, ok=within or by_noise, by_noise=by_noise))
    check['checks']['internal_temperature'] = all(t['ok'] for t in d['internal_temperature'].values())
    if check['checks'].get('adequate_duration'):
        check['status'] = 'passes_screening' if all(check['checks'].values()) else 'continue_relaxation'


def _production_check(runner, name, regime, offset, thermalized, extra_updates=None, criteria=Criteria()):
    """Run the check segment, compare it with the thermalization window, draw the figure."""
    from .check_plot import plot_check
    out()
    report.regime('Check', regime, ''.join(f'   {k} {v:g}' for k, v in (extra_updates or {}).items()))
    window = RollingAssessment(regime.duration_ps, criteria=criteria,
                               target_temperature=runner.T, target_pressure=runner.P)
    check = runner.segment(name, regime, offset, window, extra_updates)
    _internal_temperature_rule(check, thermalized, regime.duration_ps, criteria, runner.T)
    end = offset + regime.duration_ps
    report.window(name, f'{offset:g}-{end:g} ps', f'{offset:g}-{end:g} ps', check, runner.n_molecules)
    shifts = {}
    for key, v in _summary(check).items():
        ref = thermalized['statistics'][key]
        delta = v['mean']-ref['mean']
        shifts[key] = dict(delta=delta, combined_two_se=math.hypot(v['two_se'], 2*ref['block_se']))
    report.shifts(shifts, runner.n_molecules, atomic='internal_temperature' not in check.get('details', {}))
    figure = None
    try:
        figure = plot_check(runner.previous/'production_check.png', window.time, window.values, check,
                            reference=thermalized, n_molecules=runner.n_molecules,
                            target_temperature=runner.T, target_pressure=runner.P,
                            criteria=replace(criteria, tail_fraction=1.),
                            title=f'{runner.previous.parent.parent.name}/{name}: {check["status"]}'
                                  + ''.join(f'  ({k} {v:g})' for k, v in (extra_updates or {}).items()))
        out(f'    figure: {report.short(figure)}')
    except Exception as exc:          # the figure is a report, never a reason to fail the check
        out(f'    figure not written: {exc}')
    result = dict(status=check['status'], failing=_failures(check), directory=str(runner.previous),
                  card_updates=dict(extra_updates or {}), assessment=check, shifts=shifts,
                  figure=None if figure is None else str(figure), completed_at=timestamp())
    return result


def _setup(source, forcefield_names):
    card = _read_card(source/'card.inpt')
    T, P = _targets(card)
    n_molecules = sum(int(v) for k, v in card.items() if k.endswith('%n_of_molecules'))
    names = tuple(forcefield_names)
    for name in names:
        if Path(name).name != name or not (source/name).is_file():
            raise FileNotFoundError(source/name)
    return T, P, n_molecules, names


def run_thermalization(source, output, forcefield_names, *, launcher='~/bin/run-SN.sh',
                       settings=Settings(), dry_run=False):
    """Thermalize from a completed binary endpoint into `output` (must not exist)."""
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if source in output.parents:
        raise ValueError('Choose a thermalization directory outside the source run')
    resume = output.exists()
    if resume and ((output/'final_decision.json').exists() or not (output/'config.json').is_file()):
        raise ValueError(f'{output} exists' + (' and is finished' if (output/'final_decision.json').exists()
                         else ' without config.json') + '; choose a new thermalization directory')
    checked = check_run(source)
    if not checked.ok:
        raise RuntimeError('Source validation: ' + '; '.join(checked.errors))
    if not requires_coordinate_restart(source) or not (source/COORDS_OUTPUT).is_file():
        raise ValueError('Thermalization requires a binary endpoint (sandbox.trunk/coords.out)')
    T, P, n_molecules, names = _setup(source, forcefield_names)
    s = settings
    pilot_steps, ext_steps = s.pilot.steps(), s.extension.steps()
    if s.run_check:
        s.check.steps()
    if not s.pilot.duration_ps <= s.maximum_ps or s.window_ps > s.pilot.duration_ps:
        raise ValueError('Pilot must cover the assessment window within the budget')
    config = dict(source=str(source), settings=asdict(s), target_temperature_K=T, target_pressure_atm=P,
                  molecules=n_molecules, forcefield_names=list(names))

    if dry_run:
        from tempfile import TemporaryDirectory
        probe = _Runner(None, None, source, names, n_molecules, T, P, launcher)
        with TemporaryDirectory(prefix='dynemol-thermalization-preflight-') as tmp:
            probe.prepare(source, Path(tmp)/'stage_00_pilot', s.pilot)
        print(f'Thermalization preparation: PASS (no MD). Pilot {s.pilot.duration_ps:g} ps '
              f'({pilot_steps:,} steps at {s.pilot.dt_fs:g} fs), extensions {s.extension.duration_ps:g} ps, '
              f'budget {s.maximum_ps:g} ps; production check '
              + (f'{s.check.duration_ps:g} ps at {s.check.dt_fs:g} fs, tau_T {s.check.thermostat_ps:g} ps, '
                 f'tau_P {s.check.barostat_ps:g} ps.' if s.run_check else 'disabled.'), flush=True)
        return dict(config, status='dry_run')

    if resume:
        # Same source and settings, or the finished segments would not belong to this run.
        saved = json.loads((output/'config.json').read_text())
        if json.loads(json.dumps(config)) != saved:
            from .errors import AgentError
            raise AgentError('The unfinished thermalization was started with other settings or source.',
                             stage='thermalize', where=output/'config.json',
                             fix='rerun with the same options, or move the directory aside.')
        from .workflow_history import load_history
        history = load_history(output)
        (output/'failure.json').unlink(missing_ok=True)
        print(f'Resuming {report.short(output)}: finished segments are assessed again, not rerun.', flush=True)
    else:
        output.mkdir(parents=True)
        _dump(output/'config.json', config)
        history = []
        save_history(output, history)
    runner = _Runner(output, history, source, names, n_molecules, T, P, launcher)
    rolling = RollingAssessment(s.window_ps, criteria=s.criteria, target_temperature=T, target_pressure=P)
    index = 0

    report.regime('Pilot', s.pilot)
    report.regime('Extensions', s.extension, f'   budget {s.maximum_ps:g} ps')
    c = s.criteria
    out(f'{"Screening":<12}window {s.window_ps:g} ps in {c.blocks} blocks; targets {T:g} K, {P:g} atm'
        + (f'; a drift over its limit passes if within {c.drift_significance:g} sigma of its noise'
           if c.drift_significance else ''))

    def show(name, assessment, elapsed):
        start = max(0., elapsed - s.window_ps)
        estimate = forecast(assessment, T, s.window_ps) if assessment['status'] != 'passes_screening' else {}
        note = '; '.join(f'{LABELS[k]}: reaches {T:g} K in ~{v:g} ps at the current rate' if v else
                         f'{LABELS[k]}: not approaching {T:g} K' for k, v in estimate.items())
        report.window(name, f'ends at {elapsed:g} ps', f'{start:g}-{elapsed:g} ps', assessment,
                      n_molecules, note or None)

    assessment = runner.segment('stage_00_pilot', s.pilot, 0., rolling)
    elapsed = s.pilot.duration_ps
    show('stage_00_pilot', assessment, elapsed)
    while assessment['status'] != 'passes_screening' and elapsed + s.extension.duration_ps <= s.maximum_ps + 1e-9:
        index += 1
        name = f'stage_{index:02d}_extension'
        assessment = runner.segment(name, s.extension, elapsed, rolling)
        elapsed += s.extension.duration_ps
        show(name, assessment, elapsed)
    passed = assessment['status'] == 'passes_screening'
    thermalized_dir, thermalized = runner.previous, assessment
    result = dict(config, final_time_ps=elapsed, total_steps=pilot_steps + index*ext_steps,
                  decision=dict(action='passes_screening' if passed else 'stop_budget',
                                reason='All conventional screening criteria satisfied' if passed else
                                f'Budget of {s.maximum_ps:g} ps used; failing: {", ".join(_failures(assessment))}'),
                  thermalized_directory=str(thermalized_dir), last_directory=str(thermalized_dir),
                  assessment=thermalized)

    if passed and s.run_check:
        check = _production_check(runner, 'production_check', s.check, elapsed, thermalized,
                                  criteria=s.criteria)
        result['production_check'] = check
        if check['status'] == 'passes_screening':
            result['last_directory'] = check['directory']
    result['completed_at'] = timestamp()
    _dump(output/'final_decision.json', result)
    rows = [('thermalization', f'PASS after {elapsed:g} ps' if passed else
             f'STOPPED at the {s.maximum_ps:g} ps budget ({"; ".join(report._failed_tests(assessment.get("details", {})))})')]
    if 'production_check' in result:
        rows.append(('production check', _check_summary(result['production_check'])))
    elif passed:
        rows.append(('production check', 'not run (--no-production-check)'))
    rows.append(('continue from', report.short(result['last_directory'])))
    report.result_block(rows)
    return result


def _check_summary(check):
    if check['status'] == 'passes_screening':
        return 'PASS'
    failing = report._failed_tests(check.get('assessment', {}).get('details', {})) or check.get('failing', [])
    return 'FAIL (' + '; '.join(failing) + ')' if failing else f"FAIL ({check['status']})"


def _seed_window(rolling, history, n_molecules, T, P):
    """Load the finished thermalization segments (pilot and extensions) into a rolling window."""
    for record in history:
        if not (record.get('stage', '').startswith('stage_') and record.get('status') == 'completed'):
            continue
        path, dt = Path(record['directory']), record['dt_fs']
        stage = assess_run(path, dt, record['steps'], n_molecules, target_temperature=T, target_pressure=P)
        times, values = observations(path, dt, record['start_time_ps'], n_molecules)
        rolling.append(times, values, stage)


def run_production_check(thermalization_dir, *, launcher='~/bin/run-SN.sh', regime=Settings().check,
                         updates=None, extend_ps=0.):
    """Repeat the production check from the thermalized state, as production_check_NN.

    `updates` may change cutoff_radius and damping_Wolf for the check (and so for the
    production input written from it). The previous check is kept in
    final_decision.json under `earlier_production_checks`.

    `extend_ps` first continues the thermalization by that many ps in extension segments
    (stage_NN_extension, extension settings); the trailing window is screened again and,
    if it passes, the check starts from the new end. Otherwise no check is run.
    """
    from .continuation import read_final_frame
    from .errors import AgentError
    from .workflow_history import load_history
    output = Path(thermalization_dir).expanduser().resolve()
    decision_path = output/'final_decision.json'
    if not decision_path.is_file():
        raise AgentError('Thermalization has not finished (no final_decision.json).',
                         stage='production_check', where=output, fix='run thermalize first.')
    result = json.loads(decision_path.read_text())
    if result['decision']['action'] != 'passes_screening':
        raise AgentError('Thermalization did not pass screening; a production check needs a thermalized state.',
                         stage='production_check', where=decision_path)
    updates = {k: float(v) for k, v in (updates or {}).items() if v is not None}
    unknown = set(updates) - {'cutoff_radius', 'damping_Wolf'}
    if unknown:
        raise AgentError(f'Unsupported check update(s): {sorted(unknown)}.', stage='production_check')
    source = Path(result['thermalized_directory'])
    T, P, n_molecules, names = _setup(source, result['forcefield_names'])
    if 'cutoff_radius' in updates:
        box = [float(x) for x in read_final_frame(source/'frames.pdb').cell[6:33].split()]
        if not updates['cutoff_radius']*2 < min(box):
            raise AgentError(f'--cutoff {updates["cutoff_radius"]:g} A is not below half the current box '
                             f'({min(box):.3f} A).', stage='production_check', where=source)
    if updates.get('damping_Wolf', 0) < 0 or updates.get('cutoff_radius', 1) <= 0:
        raise AgentError('Cutoff must be positive and damping nonnegative.', stage='production_check')
    n = 2
    while (output/f'production_check_{n:02d}').exists():
        n += 1
    name = f'production_check_{n:02d}'
    history = load_history(output)
    runner = _Runner(output, history, source, names, n_molecules, T, P, launcher)
    saved = result.get('settings', {}).get('criteria')
    criteria = Criteria(**saved) if saved else Criteria()
    if extend_ps:
        extension = Regime(**result['settings']['extension']) if 'extension' in result.get('settings', {}) \
            else Settings().extension
        count = extend_ps/extension.duration_ps
        if extend_ps < 0 or abs(count-round(count)) > 1e-9:
            raise AgentError(f'--extend {extend_ps:g} ps is not a whole number of '
                             f'{extension.duration_ps:g} ps extensions.', stage='production_check')
        window_ps = result.get('settings', {}).get('window_ps', Settings().window_ps)
        rolling = RollingAssessment(window_ps, criteria=criteria, target_temperature=T, target_pressure=P)
        _seed_window(rolling, history, n_molecules, T, P)
        index = max(int(r['stage'][6:8]) for r in history
                    if r.get('stage', '').startswith('stage_') and r.get('status') == 'completed')
        elapsed = result['final_time_ps']
        out()
        report.regime('Extensions', extension, f'   {extend_ps:g} ps before the check')
        for _ in range(round(count)):
            index += 1
            stage = f'stage_{index:02d}_extension'
            assessment = runner.segment(stage, extension, elapsed, rolling)
            elapsed += extension.duration_ps
            report.window(stage, f'ends at {elapsed:g} ps', f'{max(0., elapsed-window_ps):g}-{elapsed:g} ps',
                          assessment, n_molecules)
        result.setdefault('extensions_after_thermalization', []).append(
            dict(extend_ps=extend_ps, from_directory=str(source), to_directory=str(runner.previous),
                 status=assessment['status'], completed_at=timestamp()))
        result.update(final_time_ps=elapsed, thermalized_directory=str(runner.previous),
                      last_directory=str(runner.previous), assessment=assessment)
        if 'total_steps' in result:
            result['total_steps'] += round(count)*extension.steps()
        if assessment['status'] != 'passes_screening':
            result['decision'] = dict(action=assessment['status'],
                                      reason=f'Extended window failing: {", ".join(_failures(assessment))}')
            result['updated_at'] = timestamp()
            _dump(decision_path, result)
            report.result_block([('extension', f'{extend_ps:g} ps: the window no longer passes '
                                  f'({"; ".join(report._failed_tests(assessment.get("details", {})))}); '
                                  'no check run'),
                                 ('continue from', report.short(result['last_directory']))])
            return result
        source = runner.previous
    check = _production_check(runner, name, regime, result['final_time_ps'], result['assessment'], updates,
                              criteria=criteria)
    if 'production_check' in result:
        result.setdefault('earlier_production_checks', []).append(result['production_check'])
    result['production_check'] = check
    result['last_directory'] = (check['directory'] if check['status'] == 'passes_screening'
                                else result['thermalized_directory'])
    result['updated_at'] = timestamp()
    _dump(decision_path, result)
    report.result_block([('production check', f'{name}: {_check_summary(check)}'),
                         ('continue from', report.short(result['last_directory']))])
    return result
