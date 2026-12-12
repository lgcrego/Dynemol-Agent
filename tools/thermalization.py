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
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import json
import math

import numpy as np

from .analysis import read_series, stage_thermal_series, summarize_stage, THERMO, NUCLEAR
from .continuation import _read_card, _real, prepare_continuation
from .dynemol import COORDS_OUTPUT, requires_coordinate_restart, run
from .equilibration import RollingAssessment, assess_run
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
    check: Regime = Regime(10., .1, .1, .1)     # production coupling
    maximum_ps: float = 120.                     # pilot + extensions
    window_ps: float = 20.
    run_check: bool = True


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
    z = np.column_stack((t['temperature_K'], derived['temperature_internal_K'], t['density_g_cm3'],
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


def _line(name, assessment):
    stats = _summary(assessment)
    parts = [f"{k.split('_')[1] if k.startswith('temperature') else k.split('_')[0]} "
             f"{v['mean']:.4g} (drift {v['drift']:+.3g}, 2SE {v['two_se']:.2g})" for k, v in stats.items()]
    print(f"{name}: {assessment['status']}  |  " + '; '.join(parts), flush=True)


def run_thermalization(source, output, forcefield_names, *, launcher='~/bin/run-SN.sh',
                       settings=Settings(), dry_run=False):
    """Thermalize from a completed binary endpoint into `output` (must not exist)."""
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if output.exists() or source in output.parents:
        raise ValueError('Choose a new thermalization directory outside the source run')
    checked = check_run(source)
    if not checked.ok:
        raise RuntimeError('Source validation: ' + '; '.join(checked.errors))
    if not requires_coordinate_restart(source) or not (source/COORDS_OUTPUT).is_file():
        raise ValueError('Thermalization requires a binary endpoint (sandbox.trunk/coords.out)')
    names = tuple(forcefield_names)
    for name in names:
        if Path(name).name != name or not (source/name).is_file():
            raise FileNotFoundError(source/name)
    card = _read_card(source/'card.inpt')
    T, P = _targets(card)
    n_molecules = sum(int(v) for k, v in card.items() if k.endswith('%n_of_molecules'))
    s = settings
    pilot_steps, ext_steps = s.pilot.steps(), s.extension.steps()
    check_steps = s.check.steps() if s.run_check else 0
    if not s.pilot.duration_ps <= s.maximum_ps or s.window_ps > s.pilot.duration_ps:
        raise ValueError('Pilot must cover the assessment window within the budget')
    config = dict(source=str(source), settings=asdict(s), target_temperature_K=T, target_pressure_atm=P,
                  molecules=n_molecules, forcefield_names=list(names))

    def prepare(previous, path, regime, ff):
        prep = prepare_continuation(previous, path, ff, duration_ps=regime.duration_ps,
                                    steps=regime.steps(), updates=regime.updates(), system_kind='periodic')
        if not prep.ok:
            raise RuntimeError('; '.join(prep.errors))
        return prep

    if dry_run:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix='dynemol-thermalization-preflight-') as tmp:
            prepare(source, Path(tmp)/'stage_00_pilot', s.pilot, [source/n for n in names])
        print(f'Thermalization preparation: PASS (no MD). Pilot {s.pilot.duration_ps:g} ps '
              f'({pilot_steps:,} steps at {s.pilot.dt_fs:g} fs), extensions {s.extension.duration_ps:g} ps, '
              f'budget {s.maximum_ps:g} ps; production check '
              + (f'{s.check.duration_ps:g} ps at {s.check.dt_fs:g} fs, tau_T {s.check.thermostat_ps:g} ps, '
                 f'tau_P {s.check.barostat_ps:g} ps.' if s.run_check else 'disabled.'), flush=True)
        return dict(config, status='dry_run')

    output.mkdir(parents=True)
    _dump(output/'config.json', config)
    history = []
    save_history(output, history)
    rolling = RollingAssessment(s.window_ps, target_temperature=T, target_pressure=P)
    previous, elapsed, index = source, 0., 0

    def segment(name, regime, offset, rolling_window):
        nonlocal previous
        path = output/name
        record = dict(stage=name, relative_directory=name, directory=str(path), status='preparing',
                      start_time_ps=offset, duration_ps=regime.duration_ps, steps=regime.steps(),
                      dt_fs=regime.dt_fs, thermostat_ps=regime.thermostat_ps, barostat_ps=regime.barostat_ps,
                      previous_directory=str(previous), started_at=timestamp())
        history.append(record)
        save_history(output, history)
        try:
            prep = prepare(previous, path, regime, [previous/n for n in names])
            record['preparation_warnings'] = list(prep.warnings)
            record['effective_card'] = (path/'card.inpt').read_text()
            update_stage(output, history, record, status='running')
            start = perf_counter()
            run(path, launcher=launcher)
            record['md_launcher_elapsed_s'] = perf_counter()-start
            update_stage(output, history, record, status='validating')
            checked = check_run(path)
            record['execution_warnings'], record['execution_errors'] = list(checked.warnings), list(checked.errors)
            if not checked.ok:
                raise RuntimeError('; '.join(checked.errors))
            stage = assess_run(path, regime.dt_fs, regime.steps(), n_molecules,
                               target_temperature=T, target_pressure=P)
            if stage['checks'].get('numerical') is not True or stage['checks'].get('thermal_description') is not True:
                raise RuntimeError(f'{name}: numerical or thermal validation failed ({stage["status"]})')
            times, values = observations(path, regime.dt_fs, offset, n_molecules)
            assessment = rolling_window.append(times, values, stage)
            update_stage(output, history, record, status='completed', simulation_validated=True,
                         cumulative_time_ps=offset+regime.duration_ps,
                         analysis=summarize_stage(path, regime.dt_fs, system_kind='periodic'),
                         assessment=assessment, completed_at=timestamp())
            previous = path
            return assessment
        except (Exception, KeyboardInterrupt) as exc:
            update_stage(output, history, record,
                         status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         failed_phase=record['status'], error=str(exc), ended_at=timestamp())
            _dump(output/'failure.json', dict(stage=name, error=str(exc), ended_at=timestamp()))
            raise

    print(f'Pilot: {s.pilot.duration_ps:g} ps ({pilot_steps:,} steps, dt {s.pilot.dt_fs:g} fs, '
          f'tau_T {s.pilot.thermostat_ps:g} ps, tau_P {s.pilot.barostat_ps:g} ps)', flush=True)
    assessment = segment('stage_00_pilot', s.pilot, 0., rolling)
    elapsed = s.pilot.duration_ps
    _line(f'stage_00_pilot ({elapsed:g} ps)', assessment)
    while assessment['status'] != 'passes_screening' and elapsed + s.extension.duration_ps <= s.maximum_ps + 1e-9:
        estimate = forecast(assessment, T, s.window_ps)
        print(f'  failing: {", ".join(_failures(assessment))}'
              + ''.join(f'; {LABELS[k]} reaches target in ~{v:g} ps at current rate' if v else
                        f'; {LABELS[k]} not approaching target' for k, v in estimate.items()), flush=True)
        index += 1
        name = f'stage_{index:02d}_extension'
        assessment = segment(name, s.extension, elapsed, rolling)
        elapsed += s.extension.duration_ps
        _line(f'{name} ({elapsed:g} ps)', assessment)
    passed = assessment['status'] == 'passes_screening'
    thermalized_dir, thermalized = previous, assessment
    result = dict(config, final_time_ps=elapsed, total_steps=pilot_steps + index*ext_steps,
                  decision=dict(action='passes_screening' if passed else 'stop_budget',
                                reason='All conventional screening criteria satisfied' if passed else
                                f'Budget of {s.maximum_ps:g} ps used; failing: {", ".join(_failures(assessment))}'),
                  thermalized_directory=str(thermalized_dir), last_directory=str(thermalized_dir),
                  assessment=thermalized)

    if passed and s.run_check:
        print(f'Production check: {s.check.duration_ps:g} ps ({check_steps:,} steps, dt {s.check.dt_fs:g} fs, '
              f'tau_T {s.check.thermostat_ps:g} ps, tau_P {s.check.barostat_ps:g} ps)', flush=True)
        window = RollingAssessment(s.check.duration_ps, target_temperature=T, target_pressure=P)
        check = segment('production_check', s.check, elapsed, window)
        _line('production_check', check)
        shifts = {}
        for key, v in _summary(check).items():
            ref = thermalized['statistics'][key]
            delta = v['mean']-ref['mean']
            shifts[key] = dict(delta=delta, combined_two_se=math.hypot(v['two_se'], 2*ref['block_se']))
        print('  shift vs thermalization window: ' + '; '.join(
            f"{k} {d['delta']:+.3g} (±{d['combined_two_se']:.2g})" for k, d in shifts.items()), flush=True)
        result['production_check'] = dict(status=check['status'], failing=_failures(check),
                                          directory=str(previous), assessment=check, shifts=shifts)
        if check['status'] == 'passes_screening':
            result['last_directory'] = str(previous)
        else:
            print('  WARNING: production check did not pass screening; '
                  f'failing: {", ".join(_failures(check))}. Review before production.', flush=True)
    result['completed_at'] = timestamp()
    _dump(output/'final_decision.json', result)
    print(f"Thermalization: {result['decision']['action']} after {elapsed:g} ps"
          + (f"; production check: {result['production_check']['status']}" if 'production_check' in result else '')
          + f"\nContinue from: {result['last_directory']}", flush=True)
    return result
